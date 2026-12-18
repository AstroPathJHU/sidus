"""Helper classes for selecting elements from SpatialData instances."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, ClassVar

from spatialdata import SpatialData

from sidus.logging.exceptions import (
    AnnotationTableLookupError,
    DirectTableDtypeMismatchError,
    InvalidTableNameConsistencyError,
    SidusValueError,
    TableAnalysisSelectionError,
)
from sidus.logging.exceptions._element_lookup import JoinResolutionError
from sidus.shared._constants.dataconst import DCONST, QueryCONST
from sidus.shared._constants.pkgconst import SIDUSCONST
from sidus.shared._types import ElementType
from sidus.tools._query._expr import Column, Expr, Join
from sidus.tools._query._query import Query
from sidus.tools._query._utils import conjuncts, walk_filtered
from sidus.tools.elements._elements import (
    BaseElement,
    ElementObjectType,
    ElementRequest,
    PointsElement,
    ShapesElement,
    TablesElement,
)
from sidus.tools.elements._request_set import ElementCandidate
from sidus.tools.elements._types import DataElementType
from sidus.utils._tables import (
    _get_table_keys,
    get_sidus_keys,
    is_table_dtype,
    update_sidus_attrs,
)
from sidus.utils._utils import _as_list, _get_index_name
from sidus.utils.sdata_utils import lookup_element


def _validate_table_name_consistency(queries: Query) -> str | None:
    """Return the one table a query's columns resolve against, refusing any other shape.

    A query reads the element and at most one table, and each projection, filter
    conjunct, and grouping key reads one of them alone, its reductions' own filters
    included. A column without a ``table_name`` reads the element, so the rule is
    checked once the query is bound to one.

    Args:
        queries: The query whose columns, and whose join's columns, may carry a
            ``table_name``.

    Returns:
        The table name the query's columns carry, or ``None`` when none carries one.
    """
    plan = queries.map
    keys = () if plan.groupby is None else plan.groupby.keys
    reads = [
        (expr, {c.table_name for c in walk_filtered(expr, Column, reduction_filters=True)})
        for expr in (*plan.column, *conjuncts(plan.where), *keys)
    ]
    reads += [(c, {c.table_name}) for c in queries.walk_query("join", expr_type=Column)]
    #
    tables = sorted({name for _, names in reads for name in names} - {None})
    invalid = [
        expr
        for expr, names in reads
        if len(names) > 1 or (len(tables) > 1 and any(name is not None for name in names))
    ]
    if invalid:
        dumps = (
            str(expr.model_dump(mode="json", exclude_none=True, exclude_defaults=True))
            for expr in invalid
        )
        raise InvalidTableNameConsistencyError(tables, list(dict.fromkeys(dumps)))
    return next(iter(tables), None)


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
        element_type: str | Sequence[str] | None,
        *,
        strict: bool = False,
    ) -> None:
        self.sdata = sdata
        self.element_type = DataElementType.parse(element_type)
        self.strict = strict

    def _valid_element_keys(self, element_type: str, *, strict: bool) -> list[str]:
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
            msg = "Could not find any '%s' elements in the SpatialData input."
            raise SidusValueError(msg, element_type)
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
                "Could not find any matching elements for 'label': %r, "
                "sampleid: %r in any element types."
            )
            raise SidusValueError(msg, request.element_id, request.sampleid)
        #
        return out


class _ElementParser:
    """Parse concrete element keys from resolved selections to typed configs.

    With ``allow_table_queries`` off, a table that a query would attach to is refused.
    """

    def __init__(
        self,
        sdata: SpatialData,
        element_type: DataElementType | None = None,
        *,
        strict: bool = False,
        allow_table_queries: bool = True,
    ) -> None:
        self.sdata = sdata
        self._element_selector = _ElementSelector(sdata, element_type, strict=strict)
        self._allow_table_queries = allow_table_queries

    def _is_not_table_dtype(
        self,
        element_id: str,
        candidate: ElementCandidate,
        merged: dict[str, Any],
        element: TablesElement,
    ) -> bool:
        """Return whether the table's datatype matches a requested ``dtype`` filter.

        Non-direct tables that miss a set ``dtype`` filter are dropped. A direct
        table without a datatype has the requested ``dtype`` stamped onto it via
        :func:`~.update_sidus_attrs`, so user-supplied tables need no prior setup;
        a direct table with a different pre-set datatype raises instead of being
        silently discarded.

        Raises:
            DirectTableDtypeMismatchError: If ``request.direct`` is ``True``, a
                ``dtype`` filter is set, and the table carries a different datatype.
        """
        dtype = merged.get(DCONST.DTYPE)
        datatype = get_sidus_keys(element)[0]
        #
        if not is_table_dtype(element, dtype, strict=True) and candidate.request.direct:
            if datatype is not None:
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
        resolved table. A table's query is attached without its join.
        """
        merged = candidate.merged_config.copy()
        #
        if element_type == DataElementType.TABLES:
            if self._is_not_table_dtype(element_id, candidate, merged, element):
                return None
            if resolved := candidate.get_query_config_with_source():
                query, idx = resolved
                if candidate.is_table_valid(query, element_id, element):
                    # A join binds a frame to a table; a table reads only itself.
                    query = query if query.join is None else query.with_join(None)
                    if query and not self._allow_table_queries:
                        raise TableAnalysisSelectionError(
                            TableAnalysisSelectionError.QUERY_CLAUSES, element_id
                        )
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
    EXPLICIT = 6


@dataclass(frozen=True)
class AnnotationMatch:
    """A table's estimated relationship to an element, from the per-table match.

    Ranking reads ``order``; join synthesis reads ``keys`` of the winning table only.

    Args:
        order: The precedence class the table matched at.
        keys: The key names the match found, which both sides share. The instance key's
            one name or compound pair for the instance-key classes, the join's right
            ``instance_key`` taking the place of the table's declared one; the element's
            index names the table's obs also holds for the table-keys classes; and empty
            for ``EXPLICIT``, whose keys come from the user's join.
    """

    order: RegionTableMatchOrder
    keys: tuple[str, ...] = ()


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
        self,
        element: ShapesElement | PointsElement,
        table: TablesElement,
        join: Join | None = None,
    ) -> AnnotationMatch | None:
        """Return the table's annotation match, or ``None`` when there is no match.

        Args:
            element: A :class:`~.ShapesElement` or :class:`~.PointsElement` to match
                against the table.
            table: The table element to check for matches.
            join: The user's join, if any. A ``region_key`` or ``instance_key`` on its
                ``right`` column takes the place of the table's declared one, and a
                ``right_on`` held by the table's obs qualifies it at the
                lowest-precedence ``EXPLICIT`` class.

        Returns:
            The precedence class with the key names it found. The class is determined
            in the order of region, instance keys (should be the index of the data
            but all columns are checked), then the element data index in the obs
            columns, then the explicit join. An instance key applies only when the
            table's obs holds each of its names. Tables with no valid relationship
            return ``None``.
        """
        adata = self.sdata[table.element_id]
        if join is not None and join.right is not None:
            overrides = (
                join.right.base_column.region_key,
                join.right.base_column.instance_key,
            )
        else:
            overrides = ()
        #
        regions, _, instance_key = _get_table_keys(adata, *overrides)
        data_index = _get_index_name(self.sdata[element.element_id])
        data_keys = [*data_index, *self.sdata[element.element_id].columns]
        table_keys = [*_get_index_name(adata.obs), *adata.obs.columns]
        #
        shared = tuple(name for name in data_index if name in table_keys)
        instance = _as_list(instance_key)
        instance = tuple(instance) if instance and set(instance) <= set(table_keys) else ()
        #
        if element.element_id in regions:
            if bool(instance) and set(instance) <= set(data_index):
                return AnnotationMatch(RegionTableMatchOrder.REGION, instance)
            if bool(instance) and set(instance) <= set(data_keys):
                return AnnotationMatch(RegionTableMatchOrder.REGION_DATA_INDEX, instance)
            if shared:
                return AnnotationMatch(RegionTableMatchOrder.REGION_TABLE_KEYS, shared)
        if bool(instance) and set(instance) <= set(data_index):
            return AnnotationMatch(RegionTableMatchOrder.INSTANCE, instance)
        #
        if bool(instance) and set(instance) <= set(data_keys):
            return AnnotationMatch(RegionTableMatchOrder.INSTANCE_DATA_INDEX, instance)
        #
        if shared:
            return AnnotationMatch(RegionTableMatchOrder.INSTANCE_TABLE_KEYS, shared)
        #
        explicit = set(_as_list(join.right_on)) if join and join.right_on else set()
        if explicit and explicit <= set(table_keys):
            return AnnotationMatch(RegionTableMatchOrder.EXPLICIT)
        return None

    def _get_annotation_target_from_tables(
        self, element: ShapesElement | PointsElement, query: Query
    ) -> tuple[str, AnnotationMatch] | None:
        """Resolve table and target element for table-derived filter keys.

        Resolution order:
            1. Find all tables that contain requested columns or where config.
            2. For each table, check the candidate elements for those element
               ids that are annotated by the table via region keys.
            3. If no region-key matches are found, check for candidate elements
               that contain the table's instance key, then for an explicit join
               whose ``right_on`` the table holds.
            4. If no table has a valid annotation relationship, return
               ``None``.

        Returns:
            The winning table's name with its match, or ``None``.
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
            if (
                match := self._check_region_table_keys(element, table, query.join)
            ) is not None:
                matches[match.order].append((table.element_id, match))
        # resolve the highest precedence match (min), or return None if no matches
        winners = matches[min(matches)] if matches else []
        if len(winners) > 1:
            names = ", ".join(name for name, _ in winners)
            raise AnnotationTableLookupError(element, names, query.as_string())
        return winners[0] if winners else None

    @staticmethod
    def _shared_binding(
        keys: tuple[str, ...], index_names: list[str]
    ) -> str | tuple[str, str] | None:
        """Return the binding the shared names give, or ``None`` when ambiguous.

        One name binds as itself. Names equal to the frame's two MultiIndex levels bind
        as the compound pair. Anything else, including no names, is ambiguous.
        """
        if len(keys) == 1:
            return keys[0]
        if len(index_names) == QueryCONST.COMPOUND_KEY_SIZE and set(keys) == set(index_names):
            return tuple(keys)
        return None

    def _join_error(
        self,
        element: ShapesElement | PointsElement,
        table_name: str,
        message: str,
        detail: Any,
    ) -> JoinResolutionError:
        """Build a ``JoinResolutionError`` naming the element, table, and frame."""
        frame = self.sdata[element.element_id]
        names = (_get_index_name(frame), list(frame.columns))
        return JoinResolutionError(message, element.element_id, table_name, names, detail)

    def _check_left_side(
        self,
        element: ShapesElement | PointsElement,
        table_name: str,
        left: Expr | None,
    ) -> None:
        """Refuse a user ``left`` pinned to a table; ``left`` is evaluated on the element."""
        if left is None:
            return
        for column in walk_filtered(left, Column, QueryCONST.TABLE_NAME):
            raise self._join_error(
                element, table_name, JoinResolutionError.LEFT_ON_TABLE, column.table_name
            )

    def _derive_join_keys(
        self,
        element: ShapesElement | PointsElement,
        table_name: str,
        match: AnnotationMatch,
        join: Join,
    ) -> tuple[str | tuple[str, ...], str | tuple[str, ...]]:
        """Return the binding keys, each the user's when given and the match's otherwise.

        A key given on one side only is filled on the other from the match; an
        ``EXPLICIT`` match found no keys, so its one given side is mirrored. An
        instance-key match binds as its key, a pair as a compound key; a table-keys
        match binds as :meth:`~._AnnotationParser._shared_binding` reads its names.

        Raises:
            JoinResolutionError: If the match's shared keys are ambiguous.
        """
        left_on, right_on = join.left_on, join.right_on
        if left_on is not None and right_on is not None:
            return left_on, right_on
        shared = (
            RegionTableMatchOrder.REGION_TABLE_KEYS,
            RegionTableMatchOrder.INSTANCE_TABLE_KEYS,
        )
        if not match.keys:
            derived = left_on or right_on
        elif match.order in shared:
            index_names = _get_index_name(self.sdata[element.element_id])
            derived = self._shared_binding(match.keys, index_names)
        else:
            derived = match.keys[0] if len(match.keys) == 1 else match.keys
        if derived is None:
            raise self._join_error(
                element, table_name, JoinResolutionError.AMBIGUOUS_KEYS, ", ".join(match.keys)
            )
        return left_on or derived, right_on or derived

    def _check_key_names(
        self,
        element: ShapesElement | PointsElement,
        table_name: str,
        left_on: str | tuple[str, ...],
        right_on: str | tuple[str, ...],
    ) -> None:
        """Check ``left_on`` names fields of the frame and ``right_on`` the table's obs.

        Raises:
            JoinResolutionError: If a left name is not a field or index level of the
                frame, or a right name is not an obs column or index level of the table.
        """
        frame, obs = self.sdata[element.element_id], self.sdata[table_name].obs
        frame_keys = {*_get_index_name(frame), *frame.columns}
        table_keys = {*_get_index_name(obs), *obs.columns}
        for name in _as_list(left_on):
            if name not in frame_keys:
                raise self._join_error(
                    element, table_name, JoinResolutionError.LEFT_KEY_MISSING, name
                )
        for name in _as_list(right_on):
            if name not in table_keys:
                raise self._join_error(
                    element, table_name, JoinResolutionError.RIGHT_KEY_MISSING, name
                )

    def _synthesize_join(
        self,
        element: ShapesElement | PointsElement,
        table_name: str,
        match: AnnotationMatch,
        join: Join | None,
        query: Query,
        table_side: tuple[Column, ...],
    ) -> Join:
        """Complete the user's join (or none) from the winning table's match.

        The join is a proposal: keys are checked by name only, and execution verifies
        row compatibility and grain against the live table. Only ``table_name`` is
        stamped on columns; the table's declared keys are never copied onto the plan,
        and a ``region_key`` or ``instance_key`` the user put on ``right`` is kept.
        A user value always wins over a derived one, and a binding key the user gave on
        one side only is filled on the other from the match; an ``EXPLICIT`` match
        found no keys, so its one given side is mirrored.

        Args:
            element: The element the table annotates.
            table_name: The winning table.
            match: The winning table's match.
            join: The user's join, or ``None``.
            query: The query the join is attached to.
            table_side: The query's columns that are pinned to the table.

        Returns:
            A join with all four slots, the right side pinned to ``table_name``.
        """
        join = join or Join()
        self._check_left_side(element, table_name, join.left)
        left_on, right_on = self._derive_join_keys(element, table_name, match, join)
        self._check_key_names(element, table_name, left_on, right_on)
        #
        left = join.left or Column(field=_as_list(left_on)[0])
        right = join.right or Column(field=_as_list(right_on)[0])
        right = Query(column=right).with_columns(table_name=table_name).map.column[0]
        join = Join(left=left, left_on=left_on, right=right, right_on=right_on, how=join.how)
        #
        region_key = right.base_column.region_key
        keys = {"table_name": table_name} | ({"region_key": region_key} if region_key else {})
        #
        bound = query.with_columns(table_side, **keys)
        return bound.with_join(join)

    def _split_direct_element_matches(
        self, element: ShapesElement | PointsElement, query: Query
    ) -> tuple[Column, ...]:
        """Return the query's table-side columns, once each.

        A column is table-side when the element does not hold its field, or when it is
        pinned to a table by ``table_name``. Walks every column the query references, its
        reductions' own filters included, so a field reached through ``where`` is resolved
        the same way as one named by ``column``.
        """
        element_columns = {
            *_get_index_name(self.sdata[element.element_id]),
            *self.sdata[element.element_id].columns,
        }
        return tuple(
            dict.fromkeys(
                column
                for column in query.walk_query(expr_type=Column, reduction_filters=True)
                if column.field is not None
                and (column.table_name is not None or column.field not in element_columns)
            )
        )

    def _parse_queries(
        self, element: ShapesElement | PointsElement, candidate: ElementCandidate
    ) -> ShapesElement | PointsElement:
        """Bind the effective query to this element, directly or through a table.

        Columns the element holds stay as they are unless pinned to a table; the
        rest are bound to the table that annotates it, and the plan carries the join
        completed from that table's match. Both live in one plan, since ``table_name``
        is addressed per column rather than per query. A ``region_key`` on the join's
        right is set on every bound column too, so each names the column holding its
        rows' region.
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
        table_side = self._split_direct_element_matches(element, query)
        #
        if not table_side:
            # No table-side columns means no annotation relation, whatever the join says.
            element.query = query if query.join is None else query.with_join(None)
        elif found := self._get_annotation_target_from_tables(
            element, Query(column=list(table_side)).with_join(query.join)
        ):
            element.query = self._synthesize_join(
                element, *found, query.join, query, table_side
            )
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
