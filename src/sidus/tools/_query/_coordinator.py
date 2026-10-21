"""The query coordinator: executes a resolved plan across the spatial and annotation engines.

Engines only ever see join-free sub-plans; the coordinator is the one layer that holds
both relations. It splits a joined plan by side, runs each sub-plan on its own engine,
and has the spatial frame engine merge the annotation relation onto the filtered frame
(ADR 0009). A join reaching it is accepted on its structure alone, whoever built it, and
is checked against the live relations at execution (ADR 0007), where the grain rule holds:
the annotation relation it merges carries one row per binding (ADR 0010).
"""

from typing import Any

import dask.dataframe as dd
import pandas as pd
from spatialdata.models import get_table_keys

from sidus.logging.exceptions import QueryCoordinationError
from sidus.tools._query._expr import Alias, Column, Expr, Join, Logical, Predicate, Select
from sidus.tools._query._types import LogicalOperator
from sidus.tools._query._utils import walk_filtered
from sidus.tools._query.backends._base import QueryEngine, SupportsMerge
from sidus.utils._utils import _as_list


class QueryCoordinator:
    """Executes a resolved plan against a spatial frame, annotated from a table when joined.

    The frame side is filter-only: the output is the whole filtered frame -- geometry,
    coordinates, and every column -- plus the labels the plan projects from the table. A
    projection of frame columns is checked to exist but never narrows the frame. A table
    label sharing a frame column's name replaces that column.

    A plan without a :class:`~.Join` runs on the frame engine alone, which refuses any
    column addressed at a table. A joined plan must
    be resolved: ``left`` reads the frame, ``right`` reads a column pinned to the
    annotation table by ``table_name``, as must every table-side column of the plan, and
    all four slots are given. Its filter is split
    on top-level ``and``, each conjunct going to the relation it reads, and each engine
    filters its own relation. The annotation side always projects the binding key
    ``right_on`` ahead of its labels, unless a label already is the key: a projection
    labeled ``right_on`` is the key by declaration, while an alias of the key under another
    label is a label, not the key. A plan that only filters on the table attaches the key
    alone. The relations are then merged on the binding under the join's ``how``:
    ``inner`` keeps the frame rows with a match and ``left`` keeps every row. A table-side
    filter restricts the annotation before the merge, so under ``left`` a row whose
    annotation it excludes keeps missing labels, like a row with no annotation.

    The grain rule (ADR 0010): annotating never multiplies the frame's rows, so a labeled
    annotation relation must carry one row per binding -- the ``right_on`` column(s), as a
    tuple for a compound binding -- after the sample and region restrictions and the
    table-side filter, under ``inner`` and ``left`` alike. The table engine restricts the
    relation to ``sampleid`` when the table carries that sample, and to ``region`` when
    the table declares it as a region, so a table annotating several regions contributes
    the element's rows alone; either stands down when the plan already filters that
    column. A repeat raises before the merge, naming the table's declared grain against
    the binding, the restrictions the engine applied (sample, region, both, or none), the
    repeated-key count, an example key, and the remedies. Rows with a null in any binding
    component are dropped first, since a null names no instance; frame-side null keys are
    left to the merge, where they drop under ``inner`` and keep missing labels under
    ``left``. A where-only annotation side is deduplicated: a semi-join attaches no labels,
    so a frame row matches when any of its sub-instances does. A table-side column
    asserting an ``instance_key`` is verified against the table's declared keys at entry:
    a ``str`` must be the declared instance key and a pair the declared
    ``(region_key, instance_key)``.

    A dask frame stays lazy: nothing on the frame side is computed, and binding keys are
    checked against the frame's metadata only. A dask annotation relation is computed
    once, so the merge receives a pandas relation.

    Args:
        frame_engine: The engine owning the spatial frame. A joined plan needs one that
            can merge (:class:`~.SupportsMerge`).
        table_engine: The engine owning the annotation table, or ``None`` when plans
            read the frame alone.

    Examples:
        >>> import anndata as ad
        >>> from sidus.tools.query_dsl import col, join, select
        >>> from sidus.tools._query.backends._anndata import AnnDataEngine
        >>> from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine
        >>> frame = pd.DataFrame({"cell_id": ["c1", "c2", "c3"], "x": [0.0, 1.0, 2.0]})
        >>> obs = pd.DataFrame(
        ...     {"cell_id": ["c1", "c3"], "cluster": ["a", "b"]}, index=["0", "1"]
        ... )
        >>> plan = select(
        ...     column=col("cluster", table_name="t"),
        ...     join=join(
        ...         col("cell_id"), "cell_id", col("cell_id", table_name="t"), "cell_id"
        ...     ),
        ... )
        >>> engines = SpatialFrameEngine(frame), AnnDataEngine(ad.AnnData(obs=obs))
        >>> QueryCoordinator(*engines).execute(plan)
          cell_id    x cluster
        0      c1  0.0       a
        1      c3  2.0       b
    """

    def __init__(
        self, frame_engine: QueryEngine, table_engine: QueryEngine | None = None
    ) -> None:
        self.frame_engine = frame_engine
        self.table_engine = table_engine

    @classmethod
    def _conjuncts(cls, predicate: Predicate | None) -> tuple[Predicate, ...]:
        """The top-level AND conjuncts of ``predicate``, nested ANDs flattened."""
        if predicate is None:
            return ()
        if isinstance(predicate, Logical) and predicate.operator == LogicalOperator.AND:
            return tuple(c for operand in predicate.operands for c in cls._conjuncts(operand))
        return (predicate,)

    @classmethod
    def _is_table_side(cls, expr: Expr) -> bool:
        """Whether ``expr`` reads the annotation table, refusing one that reads both sides.

        Raises:
            QueryCoordinationError: If ``expr`` reads frame and table columns together.
        """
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
        """The name a projection is read under: its alias label, or its column's name."""
        if not isinstance(expr, (Column, Alias)):
            return None
        return expr.label if isinstance(expr, Alias) else expr.field or expr.column_key

    @classmethod
    def _require_keys(cls, keys: list[str], present: list[Any]) -> None:
        """Check every frame-side binding key is among the frame's ``present`` names.

        Raises:
            QueryCoordinationError: If a key is missing.
        """
        if key := [k for k in keys if k not in present]:
            raise QueryCoordinationError(
                QueryCoordinationError.KEY_MISSING, (key if len(key) > 1 else key[0], present)
            )

    def _validate_join(self, join: Join) -> str:
        """Check a joined plan can be executed, returning the annotation table's name.

        Raises:
            QueryCoordinationError: If a slot is missing, a side reads the wrong relation,
                there is no table engine, or the frame engine cannot merge.
        """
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
        """Check every table-side column in ``exprs`` reads the join's table.

        Raises:
            QueryCoordinationError: If a column names another table.
        """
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
        """Verify the table-side ``instance_key`` assertions against the declared keys.

        Raises:
            QueryCoordinationError: If a ``str`` assertion is not the declared instance key,
                or a pair is not the declared ``(region_key, instance_key)``.
        """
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

        ``sample`` and ``region`` are the sample and region the table engine restricted
        the relation to, each ``None`` when it applied no such restriction.

        Raises:
            QueryCoordinationError: If a binding value repeats -- ``GRAIN_VIOLATED`` when
                the binding is the table's declared grain, ``GRAIN_FINER_THAN_BINDING``
                otherwise -- naming the table, its declared keys, the binding, the
                restrictions applied, the repeated-key count, and one example key.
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

        A dask relation is computed once here, so the null drop, the check, and the frame
        engine's ``merge`` all read pandas. Rows with a null in any binding component are
        dropped: a null names no instance. A where-only relation is then deduplicated, since
        a semi-join attaches no labels, and a labeled relation is checked for one row per
        binding; its message names the sample and the region only when ``on_sampleid``
        and ``on_region`` restricted the relation to them.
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
            The whole filtered frame -- a GeoDataFrame or a lazy dask frame, matching the
            frame engine's -- with the table-side labels merged on when the plan joins.

        Raises:
            CompileError: If a frame-side column cannot be resolved against the frame,
                including a column addressed at a table in a plan without a join.
            QueryCoordinationError: If the join is partial or breaks the side contract, a
                predicate or projection reads both relations, the engines cannot execute
                a join, a frame-side binding key is missing from the frame, an asserted
                ``instance_key`` is not the table's declared grain, or a labeled
                annotation relation repeats a binding value (the grain rule).
        """
        if plan.join is None:
            return self._filtered_frame(plan.column, plan.where, sampleid, region)
        #
        table_name = self._validate_join(plan.join)
        #
        frame_columns, table_columns = self._split(plan.column)
        frame_conjuncts, table_conjuncts = self._split(self._conjuncts(plan.where))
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
