"""Execute a resolved plan across the spatial and annotation engines.

Engines only ever see join-free sub-plans. The coordinator is the one layer holding both
relations, so it splits a joined plan by side, runs each sub-plan on its own engine, and has
the spatial frame engine merge the annotation relation onto the filtered frame.
A join is accepted on its structure alone, whoever built it, and checked against the live
relations at execution, where the grain rule holds.
"""

import dask.dataframe as dd
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype

from sidus.logging.exceptions import JoinQueryGrainError, QueryCoordinationError
from sidus.shared._constants import QueryCONST
from sidus.tools._query._dsl import agg
from sidus.tools._query._expr import (
    Agg,
    Column,
    Expr,
    Join,
    Logical,
    Projection,
    Select,
)
from sidus.tools._query._types import JoinType
from sidus.tools._query._utils import conjuncts, walk_filtered
from sidus.tools._query.backends._base import MergableEngine, QueryEngine
from sidus.utils._tables import _get_table_keys
from sidus.utils._utils import _as_list


class QueryCoordinator:
    """Execute a resolved plan against a spatial frame, annotated from a table when joined.

    The frame side is filter-only. The output is the whole filtered frame plus the labels
    the plan projects from the table; a frame-side projection is checked to exist and never
    narrows the frame, and a table label sharing a frame column's name replaces that column.
    A plan without a :class:`~.Join` runs on the frame engine alone, and when it groups
    returns the frame engine's grouped relation instead. A joined plan must be
    resolved, with ``left`` reading the frame and ``right`` a column pinned to the table by
    ``table_name``. Its filter is split on top-level ``and`` so each engine filters its own
    relation, the annotation side projects ``right_on`` ahead of its labels, and the frame
    engine merges the two under the join's ``how``.

    The grain is checked on the annotation relation alone. After the sample and region
    restrictions and the table-side filter, a labeled relation carries one row
    per binding, or the plan is refused before the merge. A where-only relation is
    deduplicated instead, since a semi-join attaches no labels. A dask frame stays lazy
    throughout; a dask annotation relation is computed once, so the merge receives pandas.

    A joined plan that groups is split the same way, its keys too. The annotation side
    projects the table-side keys and reduced fields ungrouped, each under its output label,
    and after the merge the frame engine groups the annotated frame, where each of them is a
    plain column. The output is the grouped relation.

    Args:
        left_engine: The engine owning the spatial frame. A joined plan needs one that
            can merge (:class:`~.MergableEngine`).
        right_engine: The engine owning the annotation table, or ``None`` when plans
            read the frame alone.
    """

    def __init__(
        self, left_engine: QueryEngine, right_engine: QueryEngine | None = None
    ) -> None:
        self.left_engine = left_engine
        self.right_engine = right_engine

    def _validate_join(self, join: Join) -> str:
        """Check the join is resolved and the engines can run it, and return the table name."""
        slots = (join.left, join.left_on, join.right, join.right_on)
        if None in slots:
            raise QueryCoordinationError(QueryCoordinationError.UNRESOLVED_JOIN, *slots)
        if any(True for _ in walk_filtered(join.left, Column, QueryCONST.TABLE_NAME)):
            raise QueryCoordinationError(
                QueryCoordinationError.SIDE_CONTRACT, "'left' addresses a table"
            )
        if not join.is_resolved:
            raise QueryCoordinationError(
                QueryCoordinationError.SIDE_CONTRACT, "'right' is not table-pinned"
            )
        table_name = next(walk_filtered(join.right, Column, QueryCONST.TABLE_NAME)).table_name
        if self.right_engine is None:
            raise QueryCoordinationError(
                QueryCoordinationError.TABLE_ENGINE_MISSING, table_name
            )
        if not isinstance(self.left_engine, MergableEngine):
            raise QueryCoordinationError(
                QueryCoordinationError.MERGE_UNSUPPORTED, type(self.left_engine).__name__
            )
        return table_name

    @staticmethod
    def _is_right_side(expr: Expr) -> bool:
        """Whether ``expr`` reads the annotation table, refusing one that reads both sides."""
        columns = tuple(walk_filtered(expr, Column))
        table = [column.field for column in columns if column.table_name is not None]
        frame = [column.field for column in columns if column.table_name is None]
        if table and frame:
            raise QueryCoordinationError(
                QueryCoordinationError.CROSS_RELATION_PREDICATE, expr.kind, frame, table
            )
        return bool(table)

    @staticmethod
    def _split(exprs: tuple[Expr, ...]) -> tuple[tuple[Expr, ...], tuple[Expr, ...]]:
        """Partition ``exprs`` into those reading the frame and those reading the table."""
        sides = ([], [])
        for expr in exprs:
            sides[QueryCoordinator._is_right_side(expr)].append(expr)
        return tuple(sides[0]), tuple(sides[1])

    @staticmethod
    def _ungrouped_right_side(
        plan: Select, right_side_name: str, right_side_columns: tuple[Expr, ...]
    ) -> tuple[Expr, ...]:
        """Return a joined grouped plan's table-side reads, ungrouped, binding key first.

        The binding key columns lead, then each table-side key under its output label, then
        each table-side reduction's operand under the reduction's label, so a key or
        reduction labeled like a binding component is a duplicate label. A plan reading
        neither from the table returns no reads, its relation the where-only one.
        """
        if plan.groupby is None:
            return right_side_columns
        bound = tuple(
            Column(field=key, table_name=right_side_name)
            for key in _as_list(plan.join.right_on)
        )
        keys = [key for key in plan.groupby.keys if QueryCoordinator._is_right_side(key)]
        operands = [
            c.bare.column.alias(c.output_label)
            for c in plan.column
            if isinstance(c.bare, Agg) and QueryCoordinator._is_right_side(c)
        ]
        if not (keys or operands):
            return ()
        return (*bound, *(key for key in keys if key not in bound), *operands)

    @staticmethod
    def _nullable_kind(
        relation: pd.DataFrame, label: str
    ) -> pd.BooleanDtype | pd.Int64Dtype | None:
        """Return ``relation`` with each integer or boolean ``labels`` column made nullable.

        A ``left`` merge fills an unmatched row with a missing value, which would promote an
        integer column to float, rounding a value above 2**53, and a boolean one to object.
        """
        if is_bool_dtype(relation[label].dtype):
            return pd.BooleanDtype()
        return pd.Int64Dtype() if is_integer_dtype(relation[label].dtype) else None

    @staticmethod
    def _convert_nullable_kinds(relation: pd.DataFrame, join_keys: list[str]) -> pd.DataFrame:
        """Return ``relation`` with each integer or boolean ``labels`` column made nullable.

        A ``left`` merge fills an unmatched row with a missing value, which would promote an
        integer column to float, rounding a value above 2**53, and a boolean one to object.
        """
        labels = [label for label in relation.columns if label not in join_keys]
        casts = [QueryCoordinator._nullable_kind(relation, label) for label in labels]
        casts_map = {
            label: cast for label, cast in zip(labels, casts, strict=True) if cast is not None
        }
        return relation.astype(casts_map) if casts_map else relation

    def _execute_left_side(
        self,
        plan: Select,
        columns: tuple[Expr, ...],
        where: tuple[Expr, ...],
        sampleid: str,
        region: str,
    ) -> pd.DataFrame | dd.DataFrame:
        """Return the filtered frame, of the engine's type, lazy when dask."""
        for column in (*columns, plan.join.left):
            self.left_engine.compile(column)
        sampled = self.left_engine.on_sampleid(
            Select(where=Logical.safe_join(where)), sampleid
        )
        frame = self.left_engine.select_data(self.left_engine.on_region(sampled, region))
        present = [*frame.columns, frame.index.name]
        if key := [k for k in _as_list(plan.join.left_on) if k not in present]:
            raise QueryCoordinationError(
                QueryCoordinationError.KEY_MISSING, key if len(key) > 1 else key[0], present
            )
        return frame

    def _verify_right_side(
        self, right_name: str, exprs: tuple[Expr, ...], right_key: Projection | None
    ) -> None:
        """Check every table-side column in ``exprs`` reads the join's table.

        Also check the table-side ``instance_key`` assertions against the declared keys.
        """
        named = {
            column.table_name
            for expr in exprs
            for column in walk_filtered(expr, Column, QueryCONST.TABLE_NAME)
        }
        others = sorted(named - {right_name})
        if others:
            reason = (
                f"table-side columns address {others}, not the join's table {right_name!r}"
            )
            raise QueryCoordinationError(QueryCoordinationError.SIDE_CONTRACT, reason)
        #
        _, region_key, instance_key = _get_table_keys(self.right_engine.data)
        invalid_keys = [
            column
            for expr in (*exprs, right_key)
            for column in walk_filtered(expr, Column, QueryCONST.INSTANCE_KEY)
            if column.instance_key not in (instance_key, (region_key, instance_key))
        ]
        if invalid_keys:
            fields = [c.field for c in invalid_keys]
            instances = [c.instance_key for c in invalid_keys]
            keys = [right_name, instance_key, region_key]
            raise QueryCoordinationError(
                QueryCoordinationError.INSTANCE_KEY_MISMATCH, fields, instances, *keys
            )

    def _execute_right_side(
        self,
        plan: Select,
        right_name: str,
        columns: tuple[Expr, ...],
        where: tuple[Expr, ...],
        sampleid: str | None,
        region: str | None,
    ) -> pd.DataFrame:
        """Run the annotation sub-plan, binding key first, and return a relation unique on it.

        A dask relation is computed once here so the check and the frame engine's merge read
        pandas. Rows with a null in any binding component are dropped, since a null names no
        instance. A where-only relation is deduplicated, since a semi-join attaches no
        labels; a labeled one is checked for one row per binding.
        """
        _keys = self._split(plan.groupby.keys)[1] if plan.groupby is not None else ()
        self._verify_right_side(right_name, (*columns, *where, *_keys), plan.join.right)
        #
        right_on = _as_list(plan.join.right_on)
        #
        columns = self._ungrouped_right_side(plan, right_name, columns)
        bound = tuple(
            Column(field=key, table_name=right_name)
            for key in [
                key
                for key in right_on
                if key not in [column.output_label for column in columns]
            ]
        )
        subplan = Select(column=(*bound, *columns), where=Logical.safe_join(where))
        #
        sampled = self.right_engine.on_sampleid(subplan, sampleid)
        restricted = self.right_engine.on_region(sampled, region)
        values = self.right_engine.select_data(restricted)
        #
        if isinstance(values, dd.DataFrame | dd.Series):
            values = values.compute()
        if not isinstance(values, pd.DataFrame):
            values = pd.DataFrame({plan.join.right_on: values})
        #
        table = values.dropna(subset=right_on)
        if not columns:
            return table.drop_duplicates(subset=right_on)
        #
        sample = sampleid if sampled != subplan else None
        region = region if restricted != sampled else None
        repeated = table.loc[table.duplicated(subset=right_on), right_on].drop_duplicates()
        if not repeated.empty:
            keys = _get_table_keys(self.right_engine.data)
            raise JoinQueryGrainError(right_on, right_name, keys, sample, region, repeated)
        #
        if plan.groupby is not None and JoinType(plan.join.how) is JoinType.LEFT:
            return self._convert_nullable_kinds(table, right_on)
        return table

    def _regroup(self, plan: Select) -> Select:
        """Rebuild a joined grouped plan to group the annotated frame, without join or filter.

        A table-side key or reduction is rewritten over the merged column named by its
        label; a frame-side one is kept, a key under its alias.
        """
        columns = [
            (agg(c.output_label, c.bare.operator) if self._is_right_side(c) else c)
            for c in [c for c in plan.column if isinstance(c.bare, Agg)]
        ]
        keys = tuple(
            key if key.base_column.table_name is None else Column(field=key.output_label)
            for key in plan.groupby.keys
        )
        return Select(column=columns, groupby=plan.groupby.model_copy(update={"keys": keys}))

    def _execute_join(
        self, plan: Select, sampleid: str | None = None, region: str | None = None
    ) -> pd.DataFrame | dd.DataFrame:
        """Run a joined plan, returning the annotated frame or its grouped relation."""
        right_name = self._validate_join(plan.join)
        #
        left_columns, right_columns = self._split(plan.column)
        left_conjuncts, right_conjuncts = self._split(conjuncts(plan.where))
        #
        left_side = self._execute_left_side(
            plan, left_columns, left_conjuncts, sampleid, region
        )
        right_side = self._execute_right_side(
            plan, right_name, right_columns, right_conjuncts, sampleid, region
        )
        #
        anno = self.left_engine.merge(
            right_side, plan.join.left_on, plan.join.right_on, plan.join.how, left=left_side
        )
        if plan.groupby is None:
            return anno
        return type(self.left_engine)(anno).select_data(self._regroup(plan))

    def execute(
        self, plan: Select, sampleid: str | None = None, region: str | None = None
    ) -> pd.DataFrame | dd.DataFrame:
        """Return the filtered spatial frame, annotated with the plan's table-side labels.

        Args:
            plan: A resolved plan; its join, when present, carries all four slots.
            sampleid: The sample each engine restricts its relation to, where it carries
                one.
            region: The element each engine restricts its relation to, where it declares
                the element as a region.

        Returns:
            The whole filtered frame, of the frame engine's type and lazy when its frame
            is, with the table-side labels merged on when the plan joins. A grouped plan
            returns the frame engine's computed grouped relation.
        """
        if plan.join is not None:
            return self._execute_join(plan, sampleid, region)
        #
        if plan.groupby is not None:
            sampled = self.left_engine.on_sampleid(plan, sampleid)
            return self.left_engine.select_data(self.left_engine.on_region(sampled, region))
        #
        for column in plan.column:
            self.left_engine.compile(column)
        filtered = self.left_engine.on_region(
            self.left_engine.on_sampleid(Select(where=plan.where), sampleid), region
        )
        #
        return self.left_engine.select_data(filtered)
