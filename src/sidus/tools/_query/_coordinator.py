"""Execute a resolved plan across the spatial and annotation engines.

Engines only ever see join-free sub-plans. The coordinator is the one layer holding both
relations, so it splits a joined plan by side, runs each sub-plan on its own engine, and has
the spatial frame engine merge the annotation relation onto the filtered frame (ADR 0009).
A join is accepted on its structure alone, whoever built it, and checked against the live
relations at execution (ADR 0007), where the grain rule holds (ADR 0010).
"""

from typing import Any

import dask.dataframe as dd
import pandas as pd
from spatialdata.models import get_table_keys

from sidus.logging.exceptions import QueryCoordinationError
from sidus.tools._query._compiler import BaseQueryCompiler
from sidus.tools._query._expr import Alias, Column, Expr, Join, Logical, Predicate, Select
from sidus.tools._query._utils import conjuncts, walk_filtered
from sidus.tools._query.backends._base import QueryEngine, SupportsMerge
from sidus.utils._utils import _as_list


class QueryCoordinator:
    """Execute a resolved plan against a spatial frame, annotated from a table when joined.

    The frame side is filter-only. The output is the whole filtered frame plus the labels
    the plan projects from the table; a frame-side projection is checked to exist and never
    narrows the frame, and a table label sharing a frame column's name replaces that column.
    A plan without a :class:`~.Join` runs on the frame engine alone. A joined plan must be
    resolved, with ``left`` reading the frame and ``right`` a column pinned to the table by
    ``table_name``. Its filter is split on top-level ``and`` so each engine filters its own
    relation, the annotation side projects ``right_on`` ahead of its labels, and the frame
    engine merges the two under the join's ``how``.

    The grain rule (ADR 0010) is checked on the annotation relation alone. After the sample
    and region restrictions and the table-side filter, a labeled relation carries one row
    per binding, or the plan is refused before the merge. A where-only relation is
    deduplicated instead, since a semi-join attaches no labels. A dask frame stays lazy
    throughout; a dask annotation relation is computed once, so the merge receives pandas.

    Args:
        frame_engine: The engine owning the spatial frame. A joined plan needs one that
            can merge (:class:`~.SupportsMerge`).
        table_engine: The engine owning the annotation table, or ``None`` when plans
            read the frame alone.
    """

    def __init__(
        self, frame_engine: QueryEngine, table_engine: QueryEngine | None = None
    ) -> None:
        self.frame_engine = frame_engine
        self.table_engine = table_engine

    @classmethod
    def _is_table_side(cls, expr: Expr) -> bool:
        """Whether ``expr`` reads the annotation table, refusing one that reads both sides."""
        columns = tuple(walk_filtered(expr, Column))
        table = [column.field for column in columns if column.table_name is not None]
        frame = [column.field for column in columns if column.table_name is None]
        if table and frame:
            raise QueryCoordinationError(
                QueryCoordinationError.CROSS_RELATION_PREDICATE, (expr.kind, frame, table)
            )
        return bool(table)

    @classmethod
    def _split(cls, exprs: tuple[Expr, ...]) -> tuple[tuple[Expr, ...], tuple[Expr, ...]]:
        """Partition ``exprs`` into those reading the frame and those reading the table."""
        sides = ([], [])
        for expr in exprs:
            sides[cls._is_table_side(expr)].append(expr)
        return tuple(sides[0]), tuple(sides[1])

    @staticmethod
    def _output_label(expr: Expr) -> str | None:
        """The name a projection is read under, its alias label or its column's name."""
        if not isinstance(expr, (Column, Alias)):
            return None
        return expr.label if isinstance(expr, Alias) else expr.field or expr.column_key

    @classmethod
    def _require_keys(cls, keys: list[str], present: list[Any]) -> None:
        """Check every frame-side binding key is among the frame's ``present`` names."""
        if key := [k for k in keys if k not in present]:
            raise QueryCoordinationError(
                QueryCoordinationError.KEY_MISSING, (key if len(key) > 1 else key[0], present)
            )

    def _validate_join(self, join: Join) -> str:
        """Check the join is resolved and the engines can run it, and return the table name."""
        slots = (join.left, join.left_on, join.right, join.right_on)
        if None in slots:
            raise QueryCoordinationError(QueryCoordinationError.UNRESOLVED_JOIN, slots)
        if any(True for _ in walk_filtered(join.left, Column, "table_name")):
            raise QueryCoordinationError(
                QueryCoordinationError.SIDE_CONTRACT, ("'left' addresses a table",)
            )
        if not join.is_resolved:
            raise QueryCoordinationError(
                QueryCoordinationError.SIDE_CONTRACT, ("'right' is not table-pinned",)
            )
        table_name = next(walk_filtered(join.right, Column, "table_name")).table_name
        if self.table_engine is None:
            raise QueryCoordinationError(
                QueryCoordinationError.TABLE_ENGINE_MISSING, (table_name,)
            )
        if not isinstance(self.frame_engine, SupportsMerge):
            engine = type(self.frame_engine).__name__
            raise QueryCoordinationError(QueryCoordinationError.MERGE_UNSUPPORTED, (engine,))
        return table_name

    @classmethod
    def _require_table(cls, table_name: str, exprs: tuple[Expr, ...]) -> None:
        """Check every table-side column in ``exprs`` reads the join's table."""
        named = {
            column.table_name
            for expr in exprs
            for column in walk_filtered(expr, Column, "table_name")
        }
        others = sorted(named - {table_name})
        if others:
            reason = (
                f"table-side columns address {others}, not the join's table {table_name!r}"
            )
            raise QueryCoordinationError(QueryCoordinationError.SIDE_CONTRACT, (reason,))

    def _declared_keys(self) -> tuple[str, str]:
        """The annotation table's declared region key and instance key, read live."""
        _, region_key, instance_key = get_table_keys(self.table_engine.data)
        return region_key, instance_key

    def _verify_grain_assertions(self, table_name: str, exprs: tuple[Expr, ...]) -> None:
        """Verify the table-side ``instance_key`` assertions against the declared keys."""
        asserting = [
            column for expr in exprs for column in walk_filtered(expr, Column, "instance_key")
        ]
        if not asserting:
            return
        region_key, instance_key = self._declared_keys()
        for column in asserting:
            if column.instance_key not in (instance_key, (region_key, instance_key)):
                raise QueryCoordinationError(
                    QueryCoordinationError.INSTANCE_KEY_MISMATCH,
                    (column.field, column.instance_key, table_name, instance_key, region_key),
                )

    def _filtered_frame(
        self,
        columns: tuple[Expr, ...],
        where: Predicate | None,
        sampleid: str | None,
        region: str | None,
    ) -> pd.DataFrame | dd.DataFrame:
        """Check the frame-side projections exist, and return the whole filtered frame."""
        for column in columns:
            self.frame_engine.compile(column)
        sampled = self.frame_engine.on_sampleid(Select(where=where), sampleid)
        return self.frame_engine.select_data(self.frame_engine.on_region(sampled, region))

    def _check_grain(
        self,
        relation: pd.DataFrame,
        right_on: str | tuple[str, str],
        table_name: str,
        sample: str | None,
        region: str | None,
    ) -> None:
        """Check the labeled relation carries one row per binding (the grain rule).

        ``sample`` and ``region`` are the restrictions the table engine applied, each
        ``None`` when it applied none; the message names them beside the declared grain.
        """
        binding = _as_list(right_on)
        repeated = relation.loc[relation.duplicated(subset=binding), binding].drop_duplicates()
        if repeated.empty:
            return
        region_key, instance_key = self._declared_keys()
        grain = instance_key if isinstance(right_on, str) else (region_key, instance_key)
        case = (
            QueryCoordinationError.GRAIN_VIOLATED
            if right_on == grain
            else QueryCoordinationError.GRAIN_FINER_THAN_BINDING
        )
        first = next(repeated.itertuples(index=False, name=None))
        example = first[0] if len(first) == 1 else first
        applied = [
            f"{kind} {value!r}"
            for kind, value in (("sample", sample), ("region", region))
            if value is not None
        ]
        restriction = (
            f"restriction to {' and '.join(applied)}" if applied else "no restriction"
        )
        raise QueryCoordinationError(
            case,
            (
                table_name,
                instance_key,
                region_key,
                right_on,
                restriction,
                len(repeated),
                example,
            ),
        )

    def _annotation_relation(
        self,
        join: Join,
        table_name: str,
        columns: tuple[Expr, ...],
        where: Predicate | None,
        sampleid: str | None,
        region: str | None,
    ) -> pd.DataFrame:
        """Run the annotation sub-plan, binding key first, and return a relation unique on it.

        A dask relation is computed once here so the check and the frame engine's merge read
        pandas. Rows with a null in any binding component are dropped, since a null names no
        instance. A where-only relation is deduplicated, since a semi-join attaches no
        labels; a labeled one is checked for one row per binding.
        """
        labels = [self._output_label(column) for column in columns]
        keys = [key for key in _as_list(join.right_on) if key not in labels]
        subplan = Select(
            column=(*(Column(field=key, table_name=table_name) for key in keys), *columns),
            where=where,
        )
        sampled = self.table_engine.on_sampleid(subplan, sampleid)
        restricted = self.table_engine.on_region(sampled, region)
        values = self.table_engine.select_data(restricted)
        if isinstance(values, dd.DataFrame | dd.Series):
            values = values.compute()
        if not isinstance(values, pd.DataFrame):
            values = pd.DataFrame({join.right_on: values})
        binding = _as_list(join.right_on)
        relation = values.dropna(subset=binding)
        if not columns:
            return relation.drop_duplicates(subset=binding)
        sample = sampleid if sampled != subplan else None
        element = region if restricted != sampled else None
        self._check_grain(relation, join.right_on, table_name, sample, element)
        return relation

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
            is, with the table-side labels merged on when the plan joins.
        """
        BaseQueryCompiler.refuse_groupby(plan)
        if plan.join is None:
            return self._filtered_frame(plan.column, plan.where, sampleid, region)
        #
        table_name = self._validate_join(plan.join)
        #
        frame_columns, table_columns = self._split(plan.column)
        frame_conjuncts, table_conjuncts = self._split(conjuncts(plan.where))
        self._require_table(table_name, (*table_columns, *table_conjuncts))
        self._verify_grain_assertions(
            table_name, (*table_columns, *table_conjuncts, plan.join.right)
        )
        #
        frame_where, table_where = map(Logical.safe_join, (frame_conjuncts, table_conjuncts))
        frame = self._filtered_frame(
            (*frame_columns, plan.join.left), frame_where, sampleid, region
        )
        present = [*frame.columns, frame.index.name]
        self._require_keys(_as_list(plan.join.left_on), present)
        #
        relation = self._annotation_relation(
            plan.join, table_name, table_columns, table_where, sampleid, region
        )
        return self.frame_engine.merge(
            relation, plan.join.left_on, plan.join.right_on, plan.join.how, data=frame
        )
