"""Execute a resolved plan across the spatial and annotation engines.

Engines only ever see join-free sub-plans. The coordinator is the one layer holding both
relations, so it splits a joined plan by side, runs each sub-plan on its own engine, and has
the spatial frame engine merge the annotation relation onto the filtered frame.
A joined plan arrives resolved; the grain rule is checked against the live relations at
execution.
"""

import dask.dataframe as dd
import pandas as pd

from sidus.logging.exceptions import JoinQueryGrainError
from sidus.shared._constants import QueryCONST
from sidus.tools._query._dsl import agg
from sidus.tools._query._expr import (
    Column,
    Expr,
    GroupBy,
    Join,
    Logical,
    Select,
)
from sidus.tools._query._types import AggregateOperator, JoinType
from sidus.tools._query._utils import conjuncts, walk_filtered
from sidus.tools._query.backends._base import QueryEngine
from sidus.utils._array_utils import mask_nullable, nullable_dtype
from sidus.utils._utils import _as_list


class QueryCoordinator:
    """Execute a resolved plan against a spatial frame, annotated from a table when joined.

    The frame side is filter-only. The output is the whole filtered frame plus the labels
    the plan projects from the table; a table label sharing a frame column's name replaces
    that column. A plan without a :class:`~.Join` runs on the frame engine alone. In a
    joined plan ``left`` reads the frame and ``right`` a column pinned to the table by
    ``table_name``; each engine filters its own relation and the frame engine merges the
    two under the join's ``how``. A dask frame stays lazy throughout.

    A joined plan that groups is split the same way, its keys too: the frame engine groups
    the annotated frame after the merge, and the output is the plan's projection, one row
    per group.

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

    @staticmethod
    def _is_right_side(expr: Expr) -> bool:
        """Whether ``expr`` reads the annotation table.

        The resolver binds each expression to one side, a reduction's own filter included,
        so one pinned column places the whole expression on the table side.
        """
        columns = walk_filtered(expr, Column, reduction_filters=True)
        return any(column.table_name is not None for column in columns)

    @staticmethod
    def _split(exprs: tuple[Expr, ...]) -> tuple[tuple[Expr, ...], tuple[Expr, ...]]:
        """Partition ``exprs`` into those reading the frame and those reading the table."""
        sides = ([], [])
        for expr in exprs:
            sides[QueryCoordinator._is_right_side(expr)].append(expr)
        return tuple(sides[0]), tuple(sides[1])

    @staticmethod
    def _right_side_keys(plan: Select) -> dict[Column, str]:
        """Return each table-side grouping key with the label it merges under."""
        return {
            key: QueryCONST.MERGED_LABEL.format("key", position)
            for position, key in enumerate(plan.groupby.keys)
            if QueryCoordinator._is_right_side(key)
        }

    @staticmethod
    def _right_side_reductions(plan: Select) -> dict[str, Expr]:
        """Return each table-side reduction by the label its operand merges under, in order."""
        return {
            QueryCONST.MERGED_LABEL.format("reduction", position): source
            for position, source in enumerate(plan.grouped_sources())
            if source not in plan.groupby.keys and QueryCoordinator._is_right_side(source)
        }

    @staticmethod
    def _ungrouped_right_side(
        keys: dict[Column, str], reductions: dict[str, Expr]
    ) -> tuple[Expr, ...]:
        """Return a joined grouped plan's table-side reads, ungrouped.

        Each table-side key and each table-side reduction's operand is read under its
        reserved label. An operand read here is unfiltered; the reduction's own filter
        applies once the relation is read. A plan reading neither from the table returns no
        reads, its relation the where-only one.
        """
        merged_keys = [key.alias(label) for key, label in keys.items()]
        operands = [c.bare.column.alias(label) for label, c in reductions.items()]
        return (*merged_keys, *operands)

    @staticmethod
    def _right_side_subplan(
        join: Join, reads: tuple[Expr, ...], where: tuple[Expr, ...] = ()
    ) -> Select:
        """Return the annotation sub-plan reading ``reads`` behind the binding key.

        A binding column a read already names is not read twice.
        """
        labels = [read.output_label for read in reads]
        bound = tuple(
            Column(field=key, table_name=join.table_name)
            for key in _as_list(join.right_on)
            if key not in labels
        )
        return Select(column=(*bound, *reads), where=Logical.safe_join(where))

    def _compile_right_side_reads(
        self, plan: Select, keys: dict[Column, str], reductions: dict[str, Expr]
    ) -> None:
        """Compile a joined grouped plan's table-side reads on the table engine, by their labels.

        A refused read is named by the plan's field or alias for it. The table-side keys
        compile as one grouping, with the values the plan lists for each.
        Each key and each table-side reduction's operand then compiles alone beside the
        binding key, as the ungrouped relation reads it. Both run before a read merges under
        its reserved label.
        """
        groupby = plan.groupby
        if keys:
            listed = (
                None
                if groupby.groups is None
                else tuple(
                    values
                    for key, values in zip(groupby.keys, groupby.groups, strict=True)
                    if key in keys
                )
            )
            self.right_engine.compile(
                GroupBy(keys=tuple(keys), groups=listed, pairing=groupby.pairing)
            )
        for read in (*keys, *(c.bare.column for c in reductions.values())):
            self.right_engine.compile(self._right_side_subplan(plan.join, (read,)))

    @staticmethod
    def _convert_nullable_kinds(relation: pd.DataFrame, join_keys: list[str]) -> pd.DataFrame:
        """Return ``relation`` with each integer or boolean non-key column made nullable.

        A ``left`` merge fills an unmatched row with a missing value, which would promote an
        integer column to float, rounding a value above 2**53, and a boolean one to object.
        """
        labels = [label for label in relation.columns if label not in join_keys]
        casts = [nullable_dtype(relation[label].dtype) for label in labels]
        casts_map = {
            label: cast for label, cast in zip(labels, casts, strict=True) if cast is not None
        }
        return relation.astype(casts_map) if casts_map else relation

    @staticmethod
    def _regroup(plan: Select, keys: dict[Column, str], reductions: dict[str, Expr]) -> Select:
        """Rebuild a joined grouped plan to group the annotated frame, without join or filter.

        The projection keeps its order and labels. Each table-side key becomes the merged
        column its reserved label names, and each table-side reduction reduces its merged
        operand, without the filter the annotation side already applied. The merged operand
        keeps the plan's label for it, which a refusal of the reduction names.
        """
        operands = {reduction.output_label: label for label, reduction in reductions.items()}
        columns = []
        for entry, source in zip(plan.column, plan.grouped_sources(), strict=True):
            if entry.output_label in operands:
                operand = Column(field=operands[entry.output_label])
                operand = operand.alias(source.bare.column.output_label)
                merged = agg(operand, source.bare.operator)
                columns.append(merged.alias(entry.output_label))
            elif QueryCoordinator._is_right_side(source):
                columns.append(Column(field=keys[source]).alias(entry.output_label))
            else:
                columns.append(entry)
        #
        regrouped = tuple(
            Column(field=keys[key]) if key in keys else key for key in plan.groupby.keys
        )
        groupby = plan.groupby.model_copy(update={"keys": regrouped})
        return Select(column=columns, groupby=groupby)

    def _relation(self, subplan: Select, right_on: list[str]) -> pd.DataFrame:
        """Run ``subplan`` on the table engine and return its relation as one pandas frame.

        A dask relation is computed once here, so the grain check and the frame engine's
        merge read pandas. Rows with a null in any binding component are dropped, since a
        null names no instance.
        """
        values = self.right_engine.select_data(subplan)
        if isinstance(values, dd.DataFrame | dd.Series):
            values = values.compute()
        if not isinstance(values, pd.DataFrame):
            values = pd.DataFrame({right_on[0]: values})
        return values.dropna(subset=right_on)

    def _kept_counts(
        self,
        restricted: Select,
        right_on: list[str],
        table_name: str,
        reductions: dict[str, Expr],
    ) -> pd.DataFrame | None:
        """Return, per binding, how many entries each filtered table-side reduction keeps.

        One grouped pass on the table engine groups ``restricted``'s relation by the binding
        and counts each reduction's operand under its own filter, so the engine evaluates the
        filter over the relation the plan's filter leaves. ``None`` when no grouped
        reduction carries a filter.
        """
        counts = [
            agg(c.bare.column, AggregateOperator.COUNT, where=c.bare.where).alias(label)
            for label, c in reductions.items()
            if c.bare.where is not None
        ]
        if not counts:
            return None
        bound = tuple(Column(field=key, table_name=table_name) for key in right_on)
        grouped = Select(
            column=(*bound, *counts), where=restricted.where, groupby=GroupBy(keys=bound)
        )
        return self._relation(grouped, right_on)

    @staticmethod
    def _hide_rejected(
        table: pd.DataFrame, kept: pd.DataFrame, right_on: list[str]
    ) -> pd.DataFrame:
        """Return ``table`` with each ``kept`` operand's entries hidden at rejected bindings.

        A binding is rejected when its kept count is not above zero. An integer or
        boolean operand becomes nullable, so a rejected entry is missing without promoting
        the column to float.
        """
        labels = [label for label in kept.columns if label not in right_on]
        counts = table[right_on].merge(kept, on=right_on, how="left")
        hidden = {
            label: mask_nullable(table[label], ~(counts[label] > 0).to_numpy())
            for label in labels
        }
        return table.assign(**hidden)

    def _check_grain(
        self,
        table: pd.DataFrame,
        right_on: list[str],
        table_name: str,
        sample: str | None,
        region: str | None,
    ) -> None:
        """Refuse a labeled relation carrying more than one row for a binding."""
        repeated = table.loc[table.duplicated(subset=right_on), right_on].drop_duplicates()
        if not repeated.empty:
            raise JoinQueryGrainError(right_on, table_name, sample, region, repeated)

    def _execute_right_side(
        self,
        plan: Select,
        reads: tuple[Expr, ...],
        where: tuple[Expr, ...],
        reductions: dict[str, Expr],
        sampleid: str | None,
        region: str | None,
    ) -> pd.DataFrame:
        """Run the annotation sub-plan, binding key first, and return a relation unique on it.

        A where-only relation is deduplicated, since a semi-join attaches no labels; a
        labeled one is checked for one row per binding. In a grouped plan, each filtered
        reduction's operand comes back already filtered.
        """
        right_on = _as_list(plan.join.right_on)
        subplan = self._right_side_subplan(plan.join, reads, where)
        #
        sampled = self.right_engine.on_sampleid(subplan, sampleid)
        restricted = self.right_engine.on_region(sampled, region)
        kept = self._kept_counts(restricted, right_on, plan.join.table_name, reductions)
        table = self._relation(restricted, right_on)
        if not reads:
            return table.drop_duplicates(subset=right_on)
        #
        self._check_grain(
            table,
            right_on,
            plan.join.table_name,
            sampleid if sampled != subplan else None,
            region if restricted != sampled else None,
        )
        if kept is not None:
            table = self._hide_rejected(table, kept, right_on)
        if plan.groupby is not None and JoinType(plan.join.how) is JoinType.LEFT:
            return self._convert_nullable_kinds(table, right_on)
        return table

    def _execute_left_side(
        self,
        columns: tuple[Expr, ...],
        where: tuple[Expr, ...],
        sampleid: str | None,
        region: str | None,
    ) -> pd.DataFrame | dd.DataFrame:
        """Return the filtered frame, of the engine's type, lazy when dask."""
        for column in columns:
            self.left_engine.compile(column)
        sampled = self.left_engine.on_sampleid(Select(where=where), sampleid)
        return self.left_engine.select_data(self.left_engine.on_region(sampled, region))

    def _execute_join(
        self, plan: Select, sampleid: str | None = None, region: str | None = None
    ) -> pd.DataFrame | dd.DataFrame:
        """Run a joined plan, returning the annotated frame or its grouped relation."""
        lf_columns, right_columns = self._split(plan.column)
        lf_conjuncts, right_conjuncts = self._split(conjuncts(plan.where))
        keys, reductions = {}, {}
        if plan.groupby is not None:
            keys, reductions = self._right_side_keys(plan), self._right_side_reductions(plan)
            self._compile_right_side_reads(plan, keys, reductions)
            right_columns = self._ungrouped_right_side(keys, reductions)
        #
        right_side = self._execute_right_side(
            plan, right_columns, right_conjuncts, reductions, sampleid, region
        )
        lf_side = self._execute_left_side(
            (*lf_columns, plan.join.left), Logical.safe_join(lf_conjuncts), sampleid, region
        )
        #
        anno = self.left_engine.merge(
            right_side, plan.join.left_on, plan.join.right_on, plan.join.how, left=lf_side
        )
        if plan.groupby is None:
            return anno
        return type(self.left_engine)(anno).select_data(self._regroup(plan, keys, reductions))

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
            returns the frame engine's computed grouped relation, which holds the plan's
            projection.
        """
        if plan.join is not None:
            return self._execute_join(plan, sampleid, region)
        #
        if plan.groupby is not None:
            sampled = self.left_engine.on_sampleid(plan, sampleid)
            return self.left_engine.select_data(self.left_engine.on_region(sampled, region))
        return self._execute_left_side(plan.column, plan.where, sampleid, region)
