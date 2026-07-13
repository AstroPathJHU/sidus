"""Helper classes for selecting elements from SpatialData instances."""

from collections import defaultdict
from enum import Enum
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
    queries = (
        queries.queries if isinstance(queries, QueryConfigSet) else queries
    )
    table_names = sorted(
        {t.table_name for t in queries if t.table_name is not None}
    )
    #
    if len(table_names) > 1:
        raise InvalidTableNameConsistencyError(
            table_names, [q.field for q in queries]
        )
    #
    return next(iter(table_names), None)


class _ElementSelector:
    """Lookup concrete element keys from resolved selection configs.

    The selector applies the active element-type filter before matching keys.
    Images and labels use Sidus default labels when an explicit element ID is
    omitted. Element types without a default label return all keys only when
    strict matching is disabled.
    """

    _DEFAULT_SAMPLE_LABELS: ClassVar[dict[DataElementType, str | None]] = {
        DataElementType.IMAGES: "image",
        DataElementType.LABELS: "labels",
        DataElementType.SHAPES: None,
        DataElementType.POINTS: None,
        DataElementType.TABLES: None,
    }

    def __init__(
        self,
        sdata: SpatialData,
        element_type: (
            DataElementType | str | list[DataElementType | str] | None
        ),
        *,
        strict: bool = False,
    ) -> None:
        self.sdata = sdata
        self.element_type = DataElementType.parse(element_type)
        self.strict = strict

    def valid_element_keys(
        self, element_type: DataElementType | str
    ) -> list[str]:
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
        possible_elements = getattr(self.sdata, element_type)
        #
        if possible_elements:
            return list(possible_elements)
        #
        if self.element_type is not None and element_type in self.element_type:
            msg = f"No {element_type} elements found in the data."
            raise ValueError(msg)
        #
        return []

    def safe_lookup_element(self, request: ElementRequest) -> list[str]:
        """Lookup matching element keys using fallback label rules.

        Args:
            request: Element request to resolve.

        Returns:
            Matching concrete element keys. For shapes, points, and tables with
            no explicit selector, all keys are returned only when ``strict`` is
            ``False``.
        """
        if request.element_type is None:
            out = []
            for et in DataElementType:
                request.element_type = et
                out.extend(self.safe_lookup_element(request))
            request.element_type = None
            return out
        #
        if (
            self.element_type is not None
            and request.element_type not in self.element_type
        ):
            return []
        #
        keys = self.valid_element_keys(request.element_type)
        fallback_label = self._DEFAULT_SAMPLE_LABELS[request.element_type]
        #
        if request.element_id is not None:
            return lookup_element(
                keys,
                request.element_id,
                sampleid=request.sampleid,
                exclusive_label=True,
            )
        #
        if request.sampleid is not None:
            return lookup_element(
                keys, fallback_label, sampleid=request.sampleid
            )
        #
        if fallback_label is not None:
            return lookup_element(keys, fallback_label)
        #
        if not self.strict:
            return list(keys)
        #
        return []


class _ElementParser:
    """Parse concrete element keys from resolved selections to typed configs."""

    def __init__(
        self, sdata: SpatialData, *, context: SpatialContext | None = None
    ) -> None:
        self.sdata = sdata
        self.context = context or SpatialContext()

    def merge_configs(
        self, candidate: ElementCandidate, element_type: DataElementType
    ) -> dict[str, Any]:
        """Merge configs with later sample/element precedence.

        Precedence is resolver base config, global element request config,
        sample-base config, then sample request config. Spatial context is
        applied only to non-table elements because table elements do not carry
        spatial selection state.
        """
        if element_type == DataElementType.TABLES:
            return candidate.merged_config
        return {
            "coordinate_system": self.context.coordinate_system,
            "bbox": self.context.bbox,
            **candidate.merged_config,
        }

    def _get_table_config(
        self,
        element_id: str,
        candidate: ElementCandidate,
        merged_config: dict[str, Any],
    ) -> dict[str, Any] | bool:
        """Return a table config or ``False`` when the table should be dropped.

        Direct table inputs are intentionally exempt from this filtering so
        user-provided in-memory tables are preserved even when lookup-derived
        table filters would otherwise exclude them.
        """
        dtype = merged_config.get("dtype")
        data = self.sdata[element_id]
        #
        if dtype is not None and get_sidus_keys(data)[0] != dtype:
            return False
        #
        not_direct = not candidate.request.direct
        #
        if candidate.column:
            merged_config["column"] = candidate.resolve_query_config(
                "column", element_id, data
            )
            if merged_config.get("column") is None and not_direct:
                return False
        #
        if candidate.groups:
            merged_config["groups"] = candidate.resolve_query_config(
                "groups", element_id, data
            )
            if merged_config.get("groups") is None and not_direct:
                return False
        #
        return merged_config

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
        #
        merged_config = self.merge_configs(candidate, element_type)
        #
        if element_type == DataElementType.TABLES:
            merged_config = self._get_table_config(
                element_id, candidate, merged_config
            )
            if merged_config is False:
                return None
        #
        return BaseElement.from_inputs(
            element_type=element_type,
            element_id=element_id,
            sampleid=candidate.request.sampleid,
            name=candidate.request.name,
            **merged_config,
        )


def _parse_candidate_request(
    sdata: SpatialData,
    candidate: ElementCandidate,
    context: SpatialContext | None = None,
    element_type: (
        DataElementType | str | list[DataElementType | str] | None
    ) = None,
    *,
    strict: bool = False,
) -> list[
    ImagesElement
    | LabelsElement
    | ShapesElement
    | PointsElement
    | TablesElement
]:
    """Resolve a single element from a request candidate.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object.
        candidate: A :class:`~.ElementCandidate` object to resolve.
        element_type: The type of element to resolve.
        context: Optional spatial context to apply to the resolved element.
        strict: Whether to enforce strict matching of element types and IDs.

    Returns:
        A list of resolved elements without annotation parsing.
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


def _parse_request_from_input(
    sdata: SpatialData,
    context: SpatialContext | None = None,
    element_type: (
        DataElementType | str | list[DataElementType | str] | None
    ) = None,
    element_id: str | None = None,
    sampleid: str | None = None,
    *,
    strict: bool = False,
    **kwargs,
) -> list[
    ImagesElement
    | LabelsElement
    | ShapesElement
    | PointsElement
    | TablesElement
]:
    """Resolve a single element from a request candidate.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object.
        context: Optional spatial context to apply to the resolved element.
        element_type: The type of element to resolve.
        element_id: The ID of the element to resolve.
        sampleid: The sample ID to resolve.
        strict: Whether to enforce strict matching of element types and IDs.
        **kwargs: Additional keyword arguments for the resolved element.

    Returns:
        A list of resolved elements.
    """
    candidate = ElementCandidate.from_inputs(
        element_type=element_type,
        element_id=element_id,
        sampleid=sampleid,
        **kwargs,
    )
    return _parse_candidate_request(
        sdata, candidate, context, element_type, strict=strict
    )


class RegionTableMatchOrder(Enum):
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
        data: A :class:`~spatialdata.SpatialData` object.
        elements: A list of :class:`~.BaseElement` objects to resolve for
            annotation-aligned filtering.

    .. note::

        ``column`` and ``groups`` may be provided globally or inside
        mapping-based ``sampleid`` / element-id specifications. Mapping-derived
        filters follow the same precedence order as element selection, with
        later sample and element configs overriding earlier configs.

        Top-level list inputs for ``column`` or ``groups`` are interpreted as
        separate annotation relationships. Column and group lists do not need
        to be positionally aligned on input; each entry is resolved
        independently to the selected shapes/points directly or through
        compatible annotating tables.
    """

    def __init__(self, sdata: SpatialData) -> None:
        self.sdata = sdata

    def _check_region_table_keys(
        self, element: ShapesElement | PointsElement, table_name: str
    ) -> RegionTableMatchOrder | None:
        """Return the table match type, or ``None`` when there is no match.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement`
                to match against the table.
            table_name: The name of the table to check for matches.
        """
        table = self.sdata[table_name]
        regions, _, instance_key = get_table_keys(table)
        data_index = _get_index_name(self.sdata[element.element_id])
        data_keys = [*self.sdata[element.element_id].columns, *data_index]
        table_keys = [*table.obs.columns, *_get_index_name(table.obs)]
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
                table_name, element.element_id, instance_key, data_keys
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

    def _get_region_and_instance_key_matches(
        self,
        element: ShapesElement | PointsElement,
        tables: list[TablesElement],
    ) -> list[str]:
        """Get region and instance key matches for the element and tables.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement`
                to match against the tables.
            tables: A list of :class:`~.TablesElement` instances to check
                for region and instance key matches.

        Returns:
            A list of strings containing the table names that match the element
            with precedence for region, instance keys (should be the index of
            the data but all columns are checked), then the element data
            index in the obs columns. Tables with no valid relationship are
            not returned.
        """
        matches = defaultdict(list)
        #
        for table in tables:
            match = self._check_region_table_keys(element, table.element_id)
            matches[match].append(table.element_id)
        #
        for match_type in RegionTableMatchOrder:
            if match_type in matches:
                return matches[match_type]
        #
        return []

    def _get_annotation_target_from_tables(
        self, element: ShapesElement | PointsElement, query: QueryConfigSet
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
        table_name = _validate_table_name_consistency(query)
        #
        tables = _parse_request_from_input(
            self.sdata,
            element_type=DataElementType.TABLES,
            element_id=table_name,
            sampleid=element.sampleid,
            column=query,
        )
        #
        table_names = self._get_region_and_instance_key_matches(element, tables)
        #
        if len(table_names) > 1:
            raise AnnotationTableLookupError(
                element.element_id, table_names, query.fields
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

    def _find_query_target(
        self, element: ShapesElement | PointsElement, query: QueryConfigSet
    ) -> str | bool:
        """Find the targets for a column or group filter specification."""
        if self._resolve_direct_element_matches(element, query):
            return True
        return self._get_annotation_target_from_tables(element, query)

    def _set_targets(
        self,
        element: ShapesElement | PointsElement,
        query: QueryConfigSet,
        field_name: str,
        table_name: str,
    ) -> ShapesElement | PointsElement:
        """Set filter config on matching target elements.

        Base/global filters apply to every selected config with the matching
        element ID that does not already have the target field populated.
        Pre-labeled element filters apply only to the alias/config that carried
        the original filter request.
        """
        if isinstance(table_name, str):
            query = query.update_queries("table_name", table_name)
        setattr(element, field_name, query)
        return element

    def _parse_queries(
        self,
        element: ShapesElement | PointsElement,
        query_config: QueryConfigNormalizer,
        field_name: str,
    ) -> ShapesElement | PointsElement:
        """Normalize ``column`` / ``groups`` and dispatch filter assignments."""
        for query in getattr(query_config, field_name):
            table_name = self._find_query_target(element, query)
            if table_name:
                return self._set_targets(element, query, field_name, table_name)
        return element

    def _set_default_column(
        self, element: ShapesElement | PointsElement
    ) -> ShapesElement | PointsElement:
        """Set default column config when no column filters are provided."""
        if element.column.queries:
            return element
        #
        index_names = _get_index_name(self.sdata[element.element_id])
        index_name = "index" if not index_names else index_names[0]
        element.column = QueryConfigSet.parse(index_name)
        #
        return element

    def parse_annotations(
        self,
        element: ShapesElement | PointsElement,
        query_configs: list[QueryConfigNormalizer],
    ) -> ShapesElement | PointsElement:
        """Parse the correct annotation to the appropriate element.

        Search across a list of query configs to find if any of them match the
        element's columns or groups. If a match is found, the corresponding
        config is updated with the matched table names and applied to the
        element. If no match is found, the element is returned unchanged.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement`
                to match against the query configs.
            query_configs: A  list of :class:`~.QueryConfigNormalizer` objects
                to match against the element. The first matching config is
                applied to the element provided in the order of precedence
                (i.e. sample request, sample-base, element request,
                global configs).
        """
        if not DataElementType.is_type(
            element.element_type,
            (DataElementType.SHAPES, DataElementType.POINTS),
        ):
            return element
        #
        for query_config in query_configs:
            if not element.column.queries:
                element = self._parse_queries(element, query_config, "column")
            if not element.groups.queries:
                element = self._parse_queries(element, query_config, "groups")
            if element.column.queries and element.groups.queries:
                break
        #
        _ = _validate_table_name_consistency(
            [*element.column.queries, *element.groups.queries]
        )
        #
        return self._set_default_column(element)


def _parse_element_annotations(
    sdata: SpatialData,
    element: ShapesElement | PointsElement,
    query_configs: list[QueryConfigNormalizer],
) -> ShapesElement | PointsElement:
    """Parse the correct annotation to the appropriate element.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object.
        element: A :class:`~.ShapesElement` or :class:`~.PointsElement`
            to match against the query configs.
        query_configs: A  list of :class:`~.QueryConfigNormalizer` objects
            to match against the element. The first matching config is
            applied to the element provided in the order of precedence
            (i.e. sample request, sample-base, element request,
            global configs).
    """
    parser = _AnnotationParser(sdata)
    return parser.parse_annotations(element, query_configs)


def _parse_request_from_candidate(
    sdata: SpatialData,
    candidate: ElementCandidate,
    context: SpatialContext | None = None,
    element_type: (
        DataElementType | str | list[DataElementType | str] | None
    ) = None,
    *,
    strict: bool = False,
) -> list[
    ImagesElement
    | LabelsElement
    | ShapesElement
    | PointsElement
    | TablesElement
]:
    """Resolve a single element from a request candidate.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object.
        candidate: A :class:`~.ElementCandidate` object to resolve.
        element_type: The type of element to resolve.
        context: Optional spatial context to apply to the resolved element.
        strict: Whether to enforce strict matching of element types and IDs.
    """
    return [
        _parse_element_annotations(sdata, e, candidate.candidate_configs)
        for e in _parse_candidate_request(
            sdata, candidate, context, element_type, strict=strict
        )
    ]
