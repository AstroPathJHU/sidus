"""Helper classes for selecting elements from SpatialData instances."""

from collections import defaultdict
from collections.abc import Sequence
from enum import IntEnum
from typing import Any, ClassVar

from spatialdata import SpatialData
from spatialdata.models import get_table_keys

from sidus.logging.exceptions import AnnotationTableLookupError
from sidus.logging.exceptions._element_lookup import (
    DirectTableDtypeMismatchError,
    InvalidTableNameConsistencyError,
)
from sidus.shared._constants.dataconst import DCONST
from sidus.shared._constants.pkgconst import SIDUSCONST
from sidus.shared._types import ElementType
from sidus.tools.elements._elements import (
    BaseElement,
    ElementObjectType,
    ElementRequest,
    PointsElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._request_set import ElementCandidate
from sidus.tools.elements._types import DataElementType
from sidus.tools.query._expr import Column
from sidus.tools.query._query import Query
from sidus.utils._tables import get_sidus_keys, is_table_dtype, update_sidus_attrs
from sidus.utils._utils import _get_index_name
from sidus.utils.sdata_utils import lookup_element


def _validate_table_name_consistency(queries: Query) -> str | None:
    """Validate that all requested targets point to a single table name.

    Args:
        queries: The query whose columns may carry a ``table_name``.

    Returns:
        Resolved table name if provided by any target config, else ``None``.

    Raises:
        ValueError: If requested targets reference multiple table names.
    """
    table_names = sorted(
        {
            table.table_name
            for table in queries.walk_query(expr_type=Column)
            if table.table_name is not None
        }
    )
    if len(table_names) > 1:
        raise InvalidTableNameConsistencyError(table_names, queries.as_string())
    return next(iter(table_names), None)


class _ElementSelector:
    """Lookup concrete element keys from resolved selection configs.

    The selector applies the active element-type filter before matching keys.
    Images and labels use Sidus default labels when an explicit element ID is
    omitted. Element types without a default label return all keys only when
    strict matching is disabled.
    """

    _DEFAULTS: ClassVar[dict[DataElementType, str | None]] = {
        DataElementType.IMAGES: SIDUSCONST.IMAGES,
        DataElementType.LABELS: SIDUSCONST.LABELS,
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

    def _valid_element_keys(
        self, element_type: DataElementType | str, *, strict: bool
    ) -> list[str]:
        """Return available element keys for one ``SpatialData`` type.

        Args:
            element_type: Element collection to inspect.
            strict: Whether to enforce strict matching of element types and IDs.

        Returns:
            Element keys in the requested collection, or an empty list when the collection
            is empty if the element type was not specified or strict matching is ``False``.

        Raises:
            ValueError: If the requested element type is active, strict matching
                is enabled, and no elements of that type exist in the data.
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
        if strict and self.element_type is not None and element_type in self.element_type:
            msg = f"Could not find any '{element_type}' elements in the SpatialData input."
            raise ValueError(msg)
        #
        return []

    def _safe_lookup_element(
        self,
        request: ElementRequest,
        element_type: DataElementType | None = None,
        *,
        strict: bool | None = None,
    ) -> list[str]:
        """Private method to safely lookup element keys.

        Additional arguments are used internally to iterate over all elements
        when element type is not explicitly set on the request.

        Args:
            request: Element request to resolve.
            element_type: Optional element type to override the request's type.
            strict: Whether to enforce strict matching of element types and IDs.
        """
        #
        element_type = element_type or request.element_type
        strict = self.strict if strict is None else strict
        #
        keys = self._valid_element_keys(element_type, strict=strict)
        #
        if not keys:
            return []
        #
        has_eid = request.element_id is not None
        label = request.element_id if has_eid else self._DEFAULTS[element_type]
        #
        if request.sampleid is not None or label is not None:
            return lookup_element(
                keys, label, request.sampleid, exclusive_label=has_eid, expected=strict
            )
        #
        return [] if strict else list(keys)

    def safe_lookup_element(self, request: ElementRequest) -> list[str]:
        """Lookup matching element keys using fallback label rules.

        Args:
            request: Element request to resolve.

        Returns:
            Matching concrete element keys. For shapes, points, and tables with
            no explicit selector, all keys are returned only when ``strict`` is
            ``False``.
        """
        if request.element_type is not None:
            return self._safe_lookup_element(request)

        out = []
        for et in DataElementType:
            out.extend(self._safe_lookup_element(request, element_type=et, strict=False))
        #
        if self.strict and not out:
            msg = (
                f"Could not find any matching elements for 'label': '{request.element_id}', "
                f"sampleid: '{request.sampleid}' in any element types."
            )
            raise ValueError(msg)
        #
        return out


class _ElementParser:
    """Parse concrete element keys from resolved selections to typed configs."""

    def __init__(
        self,
        sdata: SpatialData,
        element_type: DataElementType | None = None,
        context: SpatialContext | None = None,
        *,
        strict: bool = False,
    ) -> None:
        self.context = context or SpatialContext()
        self.sdata = sdata
        self._element_selector = _ElementSelector(sdata, element_type, strict=strict)

    def _merge_configs(
        self, element_type: DataElementType, candidate: ElementCandidate
    ) -> dict[str, Any]:
        """Merge configs with later sample/element precedence.

        Configs follow selection precedence: sample-element, sample-base, element-wise,
        then global. Spatial context is applied only to non-table elements.
        """
        if DataElementType.is_type(element_type, DataElementType.TABLES):
            return candidate.merged_config
        return {
            "coordinate_system": self.context.coordinate_system,
            "bbox": self.context.bbox,
            **candidate.merged_config,
        }

    def _is_not_table_dtype(
        self,
        element_id: str,
        candidate: ElementCandidate,
        merged: dict[str, Any],
        element: TablesElement,
    ) -> bool:
        """Return whether the table's datatype matches a requested ``dtype`` filter.

        Used to drop a looked-up table when the request's ``dtype`` filter does not
        match the table's datatype, but raises for a direct table input since silently
        discarding a user-supplied table would hide the mismatch rather than surface it.

        Raises:
            DirectTableDtypeMismatchError: If ``request.direct`` is ``True``, a
                ``dtype`` filter is set, and the table's datatype is missing or
                does not match the filter.
        """
        dtype = merged.get(DCONST.DTYPE)
        datatype = get_sidus_keys(element)[0]
        #
        if not is_table_dtype(element, dtype, strict=True):
            if not candidate.request.direct or (
                candidate.request.direct and datatype is not None
            ):
                raise DirectTableDtypeMismatchError(element_id, dtype, datatype)
            update_sidus_attrs(element, datatype=dtype)
        #
        return not is_table_dtype(element, dtype)

    def parse_resolved_requests(
        self,
        element_id: str,
        candidate: ElementCandidate,
        element_type: DataElementType | None = None,
        element: ElementType | None = None,
    ) -> ElementObjectType | None:
        """Parse resolved element requests to typed element configs.

        This is used to convert resolved element requests to typed configs that
        can be used for downstream processing and error messages. Table
        requests return ``None`` when query targets or dtype filters exclude the
        resolved table.
        """
        merged = self._merge_configs(element_type, candidate)
        #
        if element_type == DataElementType.TABLES:
            if self._is_not_table_dtype(element_id, candidate, merged, element):
                return None
            if resolved := candidate.get_query_config_with_source():
                query, idx = resolved
                if candidate.is_table_valid(query, element_id, element):
                    merged["query"] = query
                    candidate.mark_query_attached(idx, query)
        #
        return BaseElement.from_inputs(
            element_type, element_id=element_id, request=candidate.request, **merged
        )

    def parse_candidate(self, candidate: ElementCandidate) -> list[ElementObjectType]:
        """Parse resolved element requests to typed element configs.

        This is used to convert resolved element requests to typed configs that
        can be used for downstream processing and error messages. Table
        requests return ``None`` when query targets or dtype filters exclude the
        resolved table.
        """
        elements = []
        for candidate_id in self._element_selector.safe_lookup_element(candidate.request):
            element_type = DataElementType.from_data(self.sdata[candidate_id])
            resolved = self.parse_resolved_requests(
                candidate_id, candidate, element_type, self.sdata[candidate_id]
            )
            elements.append(resolved)
        return [e for e in elements if e is not None]


class RegionTableMatchOrder(IntEnum):
    """Region table match types for region and instance keys."""

    REGION = 0
    REGION_DATA_INDEX = 1
    REGION_TABLE_KEYS = 2
    INSTANCE = 3
    INSTANCE_DATA_INDEX = 4
    INSTANCE_TABLE_KEYS = 5


class _AnnotationParser:
    """Resolve annotated shapes/points selections and table-derived filters.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object containing selected
            elements and candidate annotation tables.

    .. note::

        ``column`` and ``where`` may be provided globally or inside
        mapping-based ``sampleid`` / element-id specifications. Filters
        follow the selection precedence: sample-element,
        sample-base, element-wise, then global.

        Top-level list inputs for ``column`` or ``where`` are interpreted as
        separate annotation relationships. Column and group lists do not need
        to be positionally aligned on input; each entry is resolved
        independently to the selected shapes/points directly or through
        compatible annotating tables.
    """

    def __init__(self, sdata: SpatialData) -> None:
        self.sdata = sdata
        self._table_parser = _ElementParser(sdata, DataElementType.TABLES)

    def _check_region_table_keys(
        self, element: ShapesElement | PointsElement, table: TablesElement
    ) -> RegionTableMatchOrder | None:
        """Return the table match type, or ``None`` when there is no match.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement` to match
                against the table.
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
        self, element: ShapesElement | PointsElement, query: Query
    ) -> str | bool:
        """Resolve table and target element for table-derived filter keys.

        Resolution order:
            1. Find all tables that contain requested columns or where config.
            2. For each table, check the candidate elements for those element
               ids that are annotated by the table via region keys.
            3. If no region-key matches are found, check for candidate elements
               that contain the table's instance key.
            4. If no table has a valid annotation relationship, return
               ``False``.
        """
        table_id = _validate_table_name_consistency(query)
        request = ElementRequest(
            element_type=DataElementType.TABLES, element_id=table_id, sampleid=element.sampleid
        )
        table_candidate = ElementCandidate(request=request, sample=request)
        tables = [
            table
            for table in self._table_parser.parse_candidate(table_candidate)
            if table_candidate.is_table_valid(
                query, table.element_id, self.sdata[table.element_id]
            )
        ]
        # check match ranking
        matches = defaultdict(list)
        for table in tables:
            if (match := self._check_region_table_keys(element, table)) is not None:
                matches[match].append(table.element_id)
        # resolve the highest precedence match (min), or return False if no matches
        table_names = matches[min(matches)] if matches else []
        if len(table_names) > 1:
            raise AnnotationTableLookupError(
                element, ", ".join(table_names), query.as_string()
            )
        return table_names[0] if table_names else False

    def _split_direct_element_matches(
        self, element: ShapesElement | PointsElement, query: Query
    ) -> tuple[Column, ...]:
        """Return the query's columns the element does not itself hold.

        Walks every column the query references, not only its projection, so a
        field reached through ``where`` is resolved the same way as one named
        by ``column``.
        """
        element_columns = {
            *_get_index_name(self.sdata[element.element_id]),
            *self.sdata[element.element_id].columns,
        }
        return tuple(
            column
            for column in query.walk_query(expr_type=Column)
            if column.field is not None and column.field not in element_columns
        )

    def _parse_queries(
        self, element: ShapesElement | PointsElement, candidate: ElementCandidate
    ) -> ShapesElement | PointsElement:
        """Bind the effective query to this element, directly or through a table.

        Columns the element holds stay as they are; the rest are bound to the
        table that annotates it. Both live in one plan, since ``table_name`` is
        addressed per column rather than per query.
        """
        resolved = candidate.get_query_config_with_source()
        if resolved is None:
            return element
        query, idx = resolved
        # A query that names no field addresses nothing on a shapes or points
        # element -- there is no column to match and nothing to bind a table to.
        if not any(column.field for column in query.walk_query(expr_type=Column)):
            return element
        #
        not_in_element = self._split_direct_element_matches(element, query)
        #
        if not not_in_element:
            element.query = query
        elif table_name := self._get_annotation_target_from_tables(
            element, Query(column=list(not_in_element))
        ):
            element.query = query.with_columns(not_in_element, table_name=table_name)
        else:
            return element
        #
        candidate.mark_query_attached(idx, element.query)
        return element

    def parse_annotations(
        self, element: ShapesElement | PointsElement, candidate: ElementCandidate
    ) -> ShapesElement | PointsElement:
        """Parse the correct annotation to the appropriate element.

        Search across a list of query configs to find if any of them match the
        element's columns or where. If a match is found, the corresponding
        config is updated with the matched table names and applied to the
        element. If no match is found, the element is returned unchanged.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement`
                to match against the query configs.
            candidate: The candidate with query to match against the
                element. Precedence order is
                applied in the request set already at this point, so the
                first matching query from the where and columns set are
                applied to the element.
        """
        if not DataElementType.is_type(
            element.element_type, (DataElementType.SHAPES, DataElementType.POINTS)
        ):
            return element
        element = self._parse_queries(element, candidate)
        _ = _validate_table_name_consistency(element.query)
        return element
