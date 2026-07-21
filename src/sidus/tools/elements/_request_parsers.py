"""Helper classes for selecting elements from SpatialData instances."""

from collections import defaultdict
from collections.abc import Sequence
from enum import IntEnum
from typing import Any, ClassVar

from spatialdata import SpatialData
from spatialdata.models import get_table_keys

from sidus.logging.exceptions import AnnotationTableLookupError
from sidus.logging.exceptions._element_lookup import (
    InvalidTableNameConsistencyError,
    TableRegionKeyMismatchError,
)
from sidus.shared._docs import _docstring
from sidus.shared.utils._tables import get_sidus_keys
from sidus.shared.utils._utils import _get_index_name
from sidus.shared.utils.sdata_utils import lookup_element
from sidus.tools.elements._elements import (
    BaseElement,
    DataElementType,
    ElementRequest,
    ImagesElement,
    LabelsElement,
    PointsElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
)
from sidus.tools.elements._request_set import ElementCandidate


def _validate_table_name_consistency(
    queries: QueryConfigSet | list[QueryConfig],
) -> str | None:
    """Validate that all requested targets point to a single table name.

    Args:
        queries: Mapping of requested column/group names to normalized
            query configs.

    Returns:
        Resolved table name if provided by any target config, else ``None``.

    Raises:
        ValueError: If requested targets reference multiple table names.
    """
    queries = queries.queries if isinstance(queries, QueryConfigSet) else queries
    table_names = sorted({t.table_name for t in queries if t.table_name is not None})
    #
    if len(table_names) > 1:
        raise InvalidTableNameConsistencyError(table_names, [q.field for q in queries])
    #
    return next(iter(table_names), None)


class _ElementSelector:
    """Lookup concrete element keys from resolved selection configs.

    The selector applies the active element-type filter before matching keys.
    Images and labels use Sidus default labels when an explicit element ID is
    omitted. Element types without a default label return all keys only when
    strict matching is disabled.
    """

    _DEFAULTS: ClassVar[dict[DataElementType, str | None]] = {
        DataElementType.IMAGES: "image",
        DataElementType.LABELS: "labels",
        DataElementType.SHAPES: None,
        DataElementType.POINTS: None,
        DataElementType.TABLES: None,
    }

    def __init__(
        self,
        sdata: SpatialData,
        element_type: DataElementType | str | Sequence[DataElementType | str] | None,
        *,
        strict: bool = False,
    ) -> None:
        self.sdata = sdata
        self.element_type = DataElementType.parse(element_type)
        self.strict = strict

    def valid_element_keys(self, element_type: DataElementType | str) -> list[str]:
        """Return available element keys for one ``SpatialData`` type.

        Args:
            element_type: Element collection to inspect.

        Returns:
            Concrete keys in the requested collection, or an empty list when
            the collection is empty and the type was not explicitly requested.

        Raises:
            ValueError: If the requested element type is active but no elements
                of that type exist in the data.
        """
        element_type = DataElementType(element_type)
        #
        if not DataElementType.is_type(element_type, self.element_type):
            return []
        #
        possible_elements = getattr(self.sdata, element_type)
        #
        if possible_elements:
            return list(possible_elements)
        #
        if self.element_type is not None and element_type in self.element_type:
            msg = (
                f"Could not find any matching elements for 'label': '{element_type}' "
                f"'sampleid': '{element_type}' in '{type(self.sdata).__name__}'."
            )
            raise ValueError(msg)
        #
        return []

    def safe_lookup_element(
        self,
        request: ElementRequest,
        element_type: DataElementType | None = None,
        *,
        strict: bool | None = None,
    ) -> list[str]:
        """Lookup matching element keys using fallback label rules.

        Args:
            request: Element request to resolve.
            element_type: The type of element to look up.
            strict: Whether to require a match for the request or if
                missing elements can be ignored. This is used when the
                element type is not explicitly set for the request so that
                each element can be searched, the top level strict flag from
                user input is still enforced if no matches are found.


        Returns:
            Matching concrete element keys. For shapes, points, and tables with
            no explicit selector, all keys are returned only when ``strict`` is
            ``False``.
        """
        if request.element_type is None and element_type is None:
            out = []
            for et in DataElementType:
                out.extend(
                    self.safe_lookup_element(request, element_type=et, strict=False)
                )
            if strict and not out:
                msg = (
                    "Could not find any matching elements for 'label': "
                    f"'{request.element_id}', sampleid: '{request.sampleid}' in "
                    "any element types."
                )
                raise ValueError(msg)
            return out
        #
        element_type = element_type or request.element_type
        strict = self.strict if strict is None else strict
        #
        keys = self.valid_element_keys(element_type)
        #
        if not keys:
            return []
        #
        has_eid = request.element_id is not None
        label = request.element_id if has_eid else self._DEFAULTS[element_type]
        sid = request.sampleid
        #
        if sid is not None or label is not None:
            return lookup_element(
                keys, label, sid, exclusive_label=has_eid, expected=strict
            )
        #
        return [] if strict else list(keys)


class _ElementParser:
    """Parse concrete element keys from resolved selections to typed configs."""

    def __init__(
        self, sdata: SpatialData, *, context: SpatialContext | None = None
    ) -> None:
        self.sdata = sdata
        self.context = context or SpatialContext()

    def _merge_configs(
        self, element_type: DataElementType, candidate: ElementCandidate
    ) -> dict[str, Any]:
        """Merge configs with later sample/element precedence.

        Configs follow selection precedence: sample-element,
        sample-base, element-wise, then global. Spatial context is applied
        only to non-table elements.
        """
        if DataElementType.is_type(element_type, DataElementType.TABLES):
            return candidate.merged_config
        return {
            "coordinate_system": self.context.coordinate_system,
            "bbox": self.context.bbox,
            **candidate.merged_config,
        }

    def _get_table_config(
        self,
        element_type: DataElementType,
        element_id: str,
        candidate: ElementCandidate,
        merged: dict[str, Any],
    ) -> BaseElement | None:
        """Return a table config or ``None`` when the table should be dropped.

        Direct table inputs are intentionally exempt from this filtering so
        user-provided in-memory tables are preserved even when lookup-derived
        table filters would otherwise exclude them.
        """
        dtype = merged.get("dtype")
        dtype_key = get_sidus_keys(self.sdata[element_id])[0]
        request = candidate.request
        #
        if dtype is not None and dtype_key != dtype:
            return None
        #
        for name in ("column", "groups"):
            if queries := candidate.get_query_config(name):
                for query in queries:
                    if query and query.is_table_valid(element_id, self.sdata[element_id]):
                        merged[name] = QueryConfigSet.parse(query)
                        break
                if merged.get(name) is None and not request.direct:
                    return None
        #
        return BaseElement.from_inputs(
            element_type, element_id=element_id, request=request, **merged
        )

    def parse_resolved_requests(
        self, element_id: str, candidate: ElementCandidate
    ) -> (
        ImagesElement
        | LabelsElement
        | ShapesElement
        | PointsElement
        | TablesElement
        | None
    ):
        """Parse resolved element requests to typed element configs.

        This is used to convert resolved element requests to typed configs that
        can be used for downstream processing and error messages. Table
        requests return ``None`` when query targets or dtype filters exclude the
        resolved table.
        """
        element_type = DataElementType.from_data(self.sdata[element_id])
        merged = self._merge_configs(element_type, candidate)
        #
        if DataElementType.is_type(element_type, DataElementType.TABLES):
            return self._get_table_config(element_type, element_id, candidate, merged)
        #
        request = candidate.request
        return BaseElement.from_inputs(
            element_type, element_id=element_id, request=request, **merged
        )


def _parse_candidate_request(
    sdata: SpatialData,
    candidate: ElementCandidate,
    context: SpatialContext | None = None,
    element_type: DataElementType | str | Sequence[DataElementType | str] | None = None,
    *,
    strict: bool = False,
) -> list[ImagesElement | LabelsElement | ShapesElement | PointsElement | TablesElement]:
    """Resolve one candidate to concrete element configs.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object.
        candidate: A :class:`~.ElementCandidate` object to resolve.
        element_type: Element type or types to resolve.
        context: Optional spatial context to apply to the resolved element.
        strict: Whether to enforce strict matching of element types and IDs.

    Returns:
        Resolved element configs without annotation parsing.
    """
    candidate_ids = _ElementSelector(
        sdata, element_type, strict=strict
    ).safe_lookup_element(candidate.request)
    #
    parser = _ElementParser(sdata, context=context)
    #
    elements = [
        parser.parse_resolved_requests(candidate_id, candidate)
        for candidate_id in candidate_ids
    ]
    return [e for e in elements if e is not None]


class RegionTableMatchOrder(IntEnum):
    """Region table match types for region and instance keys."""

    REGION = 0
    REGION_DATA_INDEX = 1
    REGION_TABLE_KEYS = 2
    INSTANCE = 3
    INSTANCE_DATA_INDEX = 4
    INSTANCE_TABLE_KEYS = 5


@_docstring.interpd
class _AnnotationParser:
    """Resolve annotated shapes/points selections and table-derived filters.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object containing selected
            elements and candidate annotation tables.

    .. note::

        ``column`` and ``groups`` may be provided globally or inside
        mapping-based ``sampleid`` / element-id specifications. Filters
        follow the selection precedence: sample-element,
        sample-base, element-wise, then global.

        Top-level list inputs for ``column`` or ``groups`` are interpreted as
        separate annotation relationships. Column and group lists do not need
        to be positionally aligned on input; each entry is resolved
        independently to the selected shapes/points directly or through
        compatible annotating tables.
    """

    def __init__(self, sdata: SpatialData) -> None:
        self.sdata = sdata

    def _check_region_table_keys(
        self, element: ShapesElement | PointsElement, table: TablesElement
    ) -> RegionTableMatchOrder | None:
        """Return the table match type, or ``None`` when there is no match.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement`
                to match against the table.
            table: The table element to check for matches.

        Returns:
            The precedence order, determined in the order of region,
            instance keys (should be the index of the data but all
            columns are checked), then the element data index in the
            obs columns. Tables with no valid relationship return ``None``.
        """
        adata = self.sdata[table.element_id]
        regions, _, instance_key = get_table_keys(adata)
        data_index = _get_index_name(self.sdata[element.element_id])
        data_keys = [*data_index, *self.sdata[element.element_id].columns]
        table_keys = [*_get_index_name(adata.obs), *adata.obs.columns]
        #
        if element.element_id in regions:
            if instance_key in data_index:
                return RegionTableMatchOrder.REGION
            if instance_key in data_keys:
                return RegionTableMatchOrder.REGION_DATA_INDEX
            if set(data_index) & set(table_keys):
                return RegionTableMatchOrder.REGION_TABLE_KEYS
            #
            raise TableRegionKeyMismatchError(
                str(element), str(table), instance_key, ", ".join(data_keys)
            )
        #
        if instance_key in data_index:
            return RegionTableMatchOrder.INSTANCE
        #
        if instance_key in data_keys:
            return RegionTableMatchOrder.INSTANCE_DATA_INDEX
        #
        if set(data_index) & set(table_keys):
            return RegionTableMatchOrder.INSTANCE_TABLE_KEYS
        #
        return None

    def _get_annotation_target_from_tables(
        self,
        element: ShapesElement | PointsElement,
        query: QueryConfigSet,
        name: str,
    ) -> str | bool:
        """Resolve table and target element for table-derived filter keys.

        Resolution order:
            1. Find all tables that contain requested column or group config.
            2. For each table, check the candidate elements for those element
               ids that are annotated by the table via region keys.
            3. If no region-key matches are found, check for candidate elements
               that contain the table's instance key.
            4. If no table has a valid annotation relationship, return
               ``False``.
        """
        table_id = _validate_table_name_consistency(query)
        candidate = ElementCandidate.from_inputs(
            DataElementType.TABLES, table_id, element.sampleid, **{name: query}
        )
        tables = _parse_candidate_request(
            self.sdata, candidate, element_type=DataElementType.TABLES
        )
        # check match ranking
        matches = defaultdict(list)
        for table in tables:
            if (match := self._check_region_table_keys(element, table)) is not None:
                matches[match].append(table.element_id)
        # resolve the highest precedence match, or return False if no matches
        table_names = matches[min(matches)] if matches else []
        if len(table_names) > 1:
            raise AnnotationTableLookupError(
                element, ", ".join(table_names), query.as_string()
            )
        return table_names[0] if table_names else False

    def _resolve_direct_element_matches(
        self, element: ShapesElement | PointsElement, query: QueryConfigSet
    ) -> bool:
        """Find selected elements that directly contain all requested keys."""
        key_set = set(query.fields)
        element_data = self.sdata[element.element_id]
        return key_set.issubset(
            set(element_data.columns) | set(_get_index_name(element_data))
        )

    def _parse_queries(
        self,
        element: ShapesElement | PointsElement,
        query_config: QueryConfigNormalizer,
        name: str,
    ) -> ShapesElement | PointsElement:
        """Normalize ``column`` / ``groups`` and dispatch filter assignments."""
        queries: list[QueryConfigSet] = getattr(query_config, name)
        #
        for query in queries:
            #
            if self._resolve_direct_element_matches(element, query):
                setattr(element, name, query)
                return element
            #
            table_name = self._get_annotation_target_from_tables(element, query, name)
            #
            if table_name:
                new_query = query.update_queries("table_name", table_name)
                setattr(element, name, new_query)
                return element
        #
        return element

    def parse_annotations(
        self,
        element: ShapesElement | PointsElement,
        query_configs: QueryConfigNormalizer,
    ) -> ShapesElement | PointsElement:
        """Parse the correct annotation to the appropriate element.

        Search across a list of query configs to find if any of them match the
        element's columns or groups. If a match is found, the corresponding
        config is updated with the matched table names and applied to the
        element. If no match is found, the element is returned unchanged.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement`
                to match against the query configs.
            query_configs: A :class:`~.QueryConfigNormalizer` object with
                queries to match against the element. Precedence order is
                applied in the request set already at this point, so the
                first matching query from the groups and column set are
                applied to the element.
        """
        if not DataElementType.is_type(
            element.element_type,
            (DataElementType.SHAPES, DataElementType.POINTS),
        ):
            return element
        #
        element = self._parse_queries(element, query_configs, "column")
        element = self._parse_queries(element, query_configs, "groups")
        #
        _ = _validate_table_name_consistency(
            [
                *element.column.queries,
                *element.groups.queries,
            ]
        )
        #
        if element.column.queries:
            return element
        #
        return element


def _parse_request_from_candidate(
    sdata: SpatialData,
    candidate: ElementCandidate,
    context: SpatialContext | None = None,
    element_type: DataElementType | str | Sequence[DataElementType | str] | None = None,
    *,
    strict: bool = False,
) -> list[ImagesElement | LabelsElement | ShapesElement | PointsElement | TablesElement]:
    """Resolve one request candidate and apply annotation filters.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object.
        candidate: A :class:`~.ElementCandidate` object to resolve.
        element_type: Element type or types to resolve.
        context: Optional spatial context to apply to the resolved element.
        strict: Whether to enforce strict matching of element types and IDs.
    """
    parser = _AnnotationParser(sdata)
    query_config_normalizer = QueryConfigNormalizer(
        column=candidate.get_query_config("column"),
        groups=candidate.get_query_config("groups"),
    )
    return [
        parser.parse_annotations(element, query_config_normalizer)
        for element in _parse_candidate_request(
            sdata, candidate, context, element_type, strict=strict
        )
    ]
