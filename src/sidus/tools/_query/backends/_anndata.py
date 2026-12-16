"""The AnnData backend lowers and evaluates the query IR against one table.

The backend is split by what each part has to know. :class:`~.AnnDataCompiler` holds one
compile layer per node kind and decides only what a node lowers to. The per-node rules a
lowering applies -- the comparison semantics of a :class:`~.Where`, the three-valued
combination of a :class:`~.Logical`, the result shape of an :class:`~.Agg` -- belong to
that node's evaluator in :mod:`~._anndata_evaluators`, and a rule two compile layers both
apply belongs to :class:`~.CompiledValidator`. Where a column lives and how it is read is
:mod:`~._anndata_store`'s. :class:`~.AnnDataEngine` holds the table and the query axis and
answers the front end, reaching the IR only through its compiler.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData, settings
from anndata import acc as ad
from scipy.sparse import issparse

from sidus.logging.exceptions import CompileError
from sidus.logging.exceptions._query import CompileIncompatibleFilterError
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools._query._compiler import BaseQueryCompiler
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    IndexedBy,
    Logical,
    Predicate,
    Select,
    Where,
)
from sidus.tools._query._types import LogicalOperator, ReadShape
from sidus.tools._query._utils import conjuncts, walk_filtered
from sidus.tools._query.backends._anndata_evaluators import (
    _AggEvaluator,
    _GroupByEvaluator,
    _LogicalEvaluator,
    _OperatorEvaluator,
    _refuse_unpaired_index,
    _SelectEvaluator,
)
from sidus.tools._query.backends._anndata_store import (
    CompiledValidator,
    _AnnDataExpr,
    _AnnDataSelector,
    _KeptRows,
    _TableSelector,
    get_query_keys,
)
from sidus.tools._query.backends._base import QueryEngine
from sidus.tools._query.backends._groupby_utils import (
    compile_keys,
    refuse_key,
    refuse_unprojected,
)
from sidus.utils._array_utils import fill_mask, mark_through, read_through
from sidus.utils._tables import _get_table_keys, get_sampleid, get_sidus_keys


class AnnDataCompiler(BaseQueryCompiler[_AnnDataExpr]):
    """Lowers the query IR into callables over an :class:`~anndata.AnnData`.

    Every public method is a compile layer that resolves its node against ``table``'s
    schema, assembles the artifact that reads it, and leaves the node's own rules to that
    node's evaluator. Resolution happens here because the schema is known while compiling
    and the data is not, which is what lets a mixed axis or an unreadable field be refused
    before a plan runs. ``table`` and ``axis`` are fixed at construction, so a compiled plan
    runs on ``table`` or a subset of it stored the same way.
    """

    def __init__(self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS) -> None:
        self.table = table
        self.axis = axis

    @property
    def _opposite_axis(self) -> ad.MetaAcc:
        """The accessor of the axis opposite the query axis; its ``dim`` names that axis."""
        return ad.A.var if self.axis == AnnDataCONST.OBS else ad.A.obs

    def _indexed_reads(
        self, column: Column, indexed_by: tuple[str, ...]
    ) -> list[_AnnDataExpr]:
        """Compile ``column`` and each index field, refusing a read that is not ragged."""
        fields = (column, *(column.model_copy(update={"field": key}) for key in indexed_by))
        reads = []
        for field in fields:
            compiled = self.compile_column(field)
            if compiled.shape is not ReadShape.RAGGED:
                labels = (column.output_label, indexed_by, field.output_label)
                raise CompileError(CompileError.INDEXED_READ, *labels, compiled.shape)
            reads.append(compiled)
        return reads

    def _indexed_read(self, expr: Column) -> _AnnDataExpr:
        """Lower a ragged field read through its ragged index fields, in index order."""
        bare = expr.model_copy(update={"indexed_by": None, "slots": None})
        read, *indices = self._indexed_reads(bare, expr.indexed_by)
        slots = expr.slots
        flat = isinstance(slots, int)
        return replace(
            read,
            fn=lambda data: read_through(read(data), [i(data) for i in indices], slots),
            shape=ReadShape.FLAT if flat else ReadShape.RAGGED,
            index_keys=None if flat else expr.indexed_by,
        )

    def _query_axis_mask(self, predicate: Predicate) -> _AnnDataExpr | None:
        """Return ``predicate`` compiled, or ``None`` when it aligns to the opposite axis."""
        other = self._opposite_axis
        columns = list(walk_filtered(predicate, Column))
        if columns and all(
            column.id_column is None
            and column.field in self.table[other].columns
            and get_query_keys(column, self.table) == other
            for column in columns
        ):
            return None
        mask = self.compile(predicate)
        return None if mask.shape is ReadShape.FLAT and mask.query_axis == other.dim else mask

    def _reduction_mask(self, expr: Agg, operand: _AnnDataExpr) -> _AnnDataExpr:
        """Compile the reduction's own filter, refusing one that cannot reach ``operand``."""
        mask = self._query_axis_mask(expr.where)
        if mask is None:
            raise CompileError(
                CompileError.OPPOSITE_AXIS_FILTER,
                operand.output_label,
                self._opposite_axis.dim,
                self.axis,
            )
        _SelectEvaluator.validate_mask_query(expr, (operand,), mask, applying=True)
        if operand.return_type == QueryCONST.SCALAR:
            raise CompileIncompatibleFilterError(
                operand.output_label,
                QueryCONST.SCALAR,
                operand.column_key,
                mask.shape,
                mask.column_key,
            )
        return mask

    def _kept_read(self, expr: Agg, operand: _AnnDataExpr) -> _AnnDataExpr:
        """Return ``operand`` read at the entries the reduction's own filter keeps."""
        mask = self._reduction_mask(expr, operand)
        if operand.shape is ReadShape.FLAT:
            return _SelectEvaluator.keep_rows(operand, mask)
        return _SelectEvaluator.hide_entries(operand, mask)

    def compile_column(self, expr: Column) -> _AnnDataExpr:
        """Lower a column to a callable reading the data it addresses from a table."""
        if expr.indexed_by is not None:
            return self._indexed_read(expr)
        ad_expr = _AnnDataExpr.from_table(table=self.table, expr=expr, query_axis=self.axis)
        args = (ad_expr.column_key, ad_expr.axis, ad_expr.index)
        return replace(
            ad_expr,
            fn=lambda data: _AnnDataSelector.data_from_table(
                data, *args, query_axis=ad_expr.query_axis
            ),
        )

    def compile_alias(self, expr: Alias) -> _AnnDataExpr:
        """Compile the aliased expression, keeping the output name on the artifact."""
        return replace(self.compile(expr.expression), label=expr.label)

    def compile_where(self, expr: Where) -> _AnnDataExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op."""
        column = self.compile(expr.column)
        op, value, is_noop = expr.operator, expr.value, expr.is_noop()
        right = self.compile(value) if isinstance(value, Expr) else value
        operands = (column, right) if isinstance(right, _AnnDataExpr) else (column,)
        #
        CompiledValidator.check_mixed_axis(operands)
        _refuse_unpaired_index(operands)
        _OperatorEvaluator.check_kind(self.table, expr, column)
        #
        broadest = max(operands, key=lambda operand: operand.shape)
        #
        return replace(
            column,
            fn=_OperatorEvaluator.evaluate(column, op, right, is_noop=is_noop),
            return_type=CompiledValidator.compiled_return_type(operands),
            shape=broadest.shape,
            axis=broadest.axis,
            column_key=broadest.column_key,
            index_keys=broadest.index_keys,
        )

    def _combine(
        self, op: LogicalOperator, operands: tuple[_AnnDataExpr, ...]
    ) -> _AnnDataExpr:
        """Combine compiled predicates, broadcasting flat operands into ragged and 2-D ones."""
        axes, column_key, shape = _LogicalEvaluator.get_keys(operands)
        return _AnnDataExpr(
            fn=lambda data: _LogicalEvaluator.evaluate(data, op, operands=operands),
            column_key=column_key,
            axis=axes,
            return_type=CompiledValidator.compiled_return_type(operands),
            query_axis=operands[0].query_axis if shape is ReadShape.FLAT else self.axis,
            shape=shape,
            index_keys=next((o.index_keys for o in operands if o.index_keys), None),
        )

    def compile_logical(self, expr: Logical) -> _AnnDataExpr:
        """Combine predicates, broadcasting flat operands into ragged and 2-D ones."""
        return self._combine(
            expr.operator, tuple(self.compile(operand) for operand in expr.operands)
        )

    def compile_indexed_by(self, expr: IndexedBy) -> _AnnDataExpr:
        """Mark the records of a ragged store that its ragged index fields name."""
        store, *indices = self._indexed_reads(expr.column, expr.indexed_by)
        slots = expr.slots
        return replace(
            store,
            fn=lambda data: mark_through(store(data), [i(data) for i in indices], slots),
        )

    def compile_agg(self, expr: Agg) -> _AnnDataExpr:
        """Reduce an expression by one dimension to a :attr:`~.ReadShape.FLAT` result."""
        subexpr = self.compile(expr.column)
        _AggEvaluator.check_operand(self.table, expr, subexpr)
        read = subexpr if expr.where is None else self._kept_read(expr, subexpr)
        if subexpr.return_type == QueryCONST.SCALAR:
            # a nested reduction's one value is a read of one entry
            read = replace(read, fn=lambda data, inner=read: np.atleast_1d(inner(data)))
        args = subexpr.shape, subexpr.return_type, subexpr.query_axis
        return_type, return_axis = _AggEvaluator.return_type(expr.operator, subexpr)
        op = expr.operator
        #
        return replace(
            subexpr,
            fn=lambda data: _AggEvaluator.evaluate(read(data), op, *args),
            shape=ReadShape.FLAT,
            axis=return_axis,
            query_axis=return_axis or subexpr.query_axis,
            return_type=return_type,
            instance_key=subexpr.instance_key if subexpr.shape is ReadShape.RAGGED else None,
            index_keys=None,
        )

    def compile_clauses(
        self, expr: Select, *, applying: bool = False, mask: _AnnDataExpr | None = None
    ) -> tuple[tuple[_AnnDataExpr, ...], _AnnDataExpr | None]:
        """Compile a plan's projections and filter, which must reach them when ``applying``.

        A given ``mask`` must be the plan's filter compiled against ``table``.
        """
        columns = tuple(self.compile(column) for column in expr.column)
        if expr.where is None:
            return columns, None
        #
        mask = self.compile(expr.where) if mask is None else mask
        _SelectEvaluator.validate_mask_query(expr, columns, mask, applying=applying)
        return columns, mask

    def _compile_key(
        self, key: Column, listed: Sequence[Any]
    ) -> tuple[_AnnDataExpr | None, dict[str, Any]]:
        """Compile a grouping key with its refusals; an opposite-axis key is not compiled."""
        other = self._opposite_axis
        if (
            key.id_column is None
            and key.field in self.table[other].columns
            and get_query_keys(key, self.table) == other
        ):
            return None, refuse_key(key.output_label, None, listed, shaped=False)
        compiled = self.compile(key)
        dtype = (
            None
            if compiled.shape.is_block
            else _AnnDataSelector.dtype_from_table(self.table, compiled.column_key)
        )
        shaped = not compiled.shape.is_block
        return compiled, refuse_key(compiled.output_label, dtype, listed, shaped=shaped)

    def compile_groupby(self, expr: GroupBy) -> _AnnDataExpr:
        """Compile the grouping keys into one read of every key, by key column."""
        reads = compile_keys(expr, self._compile_key)
        return _AnnDataExpr(
            fn=lambda data: {key: read(data) for key, read in reads.items()},
            axis=self.axis,
            query_axis=self.axis,
            reads=reads,
        )

    def _stored_value_mask(
        self, expr: Expr, block: _AnnDataExpr
    ) -> Callable[[np.ndarray], Any] | None:
        """Return ``expr`` as a mask over ``block``'s stored values, else ``None``."""
        if isinstance(expr, Logical):
            parts = [self._stored_value_mask(operand, block) for operand in expr.operands]
            if None in parts:
                return None
            operands, op = tuple(_AnnDataExpr(fn=part) for part in parts), expr.operator
            return lambda values: _LogicalEvaluator.evaluate(values, op, operands)
        if (
            not isinstance(expr, Where)
            or isinstance(expr.value, Expr)
            or not isinstance(expr.column.bare, Column)
        ):
            return None
        column = self.compile(expr.column.bare)
        if column.shape is not block.shape or column.column_key != block.column_key:
            return None
        values = _AnnDataExpr(fn=lambda values: values)
        return _OperatorEvaluator.evaluate(
            values, expr.operator, expr.value, is_noop=expr.is_noop()
        )

    def _hide_rejected(
        self, predicate: Predicate, read: _AnnDataExpr, mask: _AnnDataExpr
    ) -> _AnnDataExpr:
        """Return the grouped ``read`` missing at each entry ``mask`` rejects.

        A sparse block is refused unless ``predicate``, which ``mask`` compiles, compares the
        block's own values with literals.
        """
        keep = self._stored_value_mask(predicate, read) if read.sparse else None
        if read.sparse and keep is None:
            raise CompileError(CompileError.SPARSE_BLOCK_FILTER, read.output_label)
        return _SelectEvaluator.hide_entries(read, mask, keep)

    def _compile_operand(self, reduction: Alias | Agg) -> _AnnDataExpr:
        """Compile a reduction's operand, carrying its operator, any alias, and its filter.

        A ``min`` or ``max`` of a non-numeric column is refused.
        """
        compiled = self.compile(reduction.bare.column)
        _AggEvaluator.check_operand(self.table, reduction.bare, compiled, grouped=True)
        compiled = replace(
            compiled,
            label=reduction.label if isinstance(reduction, Alias) else compiled.label,
            operator=reduction.bare.operator,
        )
        if compiled.shape.is_block and isinstance(reduction.bare.column.bare, Column):
            column_key, shape, axis = compiled.column_key, compiled.shape, self.axis
            compiled = replace(
                compiled,
                fn=lambda data: _AnnDataSelector.block_from_table(
                    data, column_key, shape=shape, query_axis=axis
                ),
                sparse=issparse(self.table[column_key]),
            )
        if reduction.bare.where is None:
            return compiled
        #
        mask = self._reduction_mask(reduction.bare, compiled)
        if mask.shape is ReadShape.FLAT:
            return replace(compiled, row_filter=mask)
        return self._hide_rejected(reduction.bare.where, compiled, mask)

    def _block_rows(
        self, expr: Predicate | None, read: _AnnDataExpr, mask: _AnnDataExpr | None
    ) -> _AnnDataExpr:
        """Return the operand ``read`` as the group step reduces it."""
        if not read.shape.is_block:
            return read
        read = replace(
            read,
            column_names=_AnnDataSelector.block_names(
                self.table, read.column_key, shape=read.shape, query_axis=self.axis
            ),
        )
        if mask is not None and mask.shape.is_block:
            read = self._hide_rejected(expr, read, mask)
        if read.shape is ReadShape.SPANNING and self.axis == AnnDataCONST.VAR:
            return replace(read, fn=lambda data: read(data).T)
        return read

    def _compile_grouped(
        self, expr: Select, *, mask: _AnnDataExpr | None = None
    ) -> _AnnDataExpr:
        """Lower a grouped plan to its evaluator's group step, which returns its projection.

        A given ``mask`` must be the plan's filter compiled against ``table``.
        """
        refuse_unprojected(expr)
        keys = self.compile(expr.groupby)
        if mask is None and expr.where is not None:
            mask = self.compile(expr.where)
        sources = expr.grouped_sources()
        operands, names = [], []
        for entry, source in zip(expr.column, sources, strict=True):
            if source in expr.groupby.keys:
                names.append([self.compile(entry).output_label])
                continue
            read = self._block_rows(expr.where, self._compile_operand(source), mask)
            operands.append(read)
            names.append(
                [read.output_label] if read.column_names is None else read.column_names
            )
        #
        evaluator = _GroupByEvaluator(expr, keys, mask, tuple(operands), sources, tuple(names))
        evaluator.validate(self.axis)
        return _AnnDataExpr(fn=evaluator.evaluate, axis=self.axis, query_axis=self.axis)

    def compile_select(
        self, expr: Select, *, mask: _AnnDataExpr | None = None
    ) -> _AnnDataExpr:
        """Project the plan's columns, filtered, or the primary matrix when it names none.

        A given ``mask`` must be the plan's filter compiled against ``table``.
        """
        if expr.groupby is not None:
            return self._compile_grouped(expr, mask=mask)
        if not expr.column:
            expr = expr.model_copy(update={"column": (Column(),)})
        columns, mask = self.compile_clauses(expr, applying=True, mask=mask)
        projected = _SelectEvaluator.project(columns)
        #
        if mask is None:
            return projected
        if mask.shape is ReadShape.RAGGED:
            return replace(projected, fn=lambda data: projected(data)[fill_mask(mask(data))])
        if mask.shape is ReadShape.FLAT:
            return replace(
                projected, fn=lambda data: projected(_KeptRows.from_mask(data, mask))
            )
        return _SelectEvaluator.hide_entries(projected, mask)


class AnnDataEngine(QueryEngine[AnnData, _AnnDataExpr]):
    """Executes query plans against one :class:`~anndata.AnnData` table.

    The engine holds the table and the axis plans align to, along with the plan rewrites
    that need the table itself rather than the IR. Those are the sample and region
    restrictions this table can express, and the split of a filter into the conjuncts that
    narrow the opposite axis and those that run on the query axis. Narrowing first subsets
    the table and compiles what remains against that subset, so an opposite-axis condition
    never has to broadcast while the plan runs. Each result form -- a mask, the projected
    data, a table copy -- compiles through a compiler over the table its own restriction
    left.
    """

    def __init__(self, data: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS) -> None:
        self.data = data
        self.axis = axis
        self._compiler = AnnDataCompiler(data, axis=axis)

    @staticmethod
    def _append_filter(
        selectable: Select, column: str, value: str | None, value_set: list[str] | None
    ) -> Select:
        """Return ``selectable`` with ``column`` equal to ``value`` anded onto its filter."""
        has_filter = selectable.where is not None and any(
            col.field == column for col in walk_filtered(selectable.where, Column)
        )
        if value is None or value_set is None or has_filter or value not in value_set:
            return selectable
        _filter = Where(column=column, value=value)
        filters = _filter if selectable.where is None else selectable.where & _filter
        return selectable.model_copy(update={"where": filters})

    def _narrowed_table(
        self, restriction: list[Predicate], *, remove_unused_categories: bool
    ) -> AnnData | None:
        """Return the table the opposite-axis ``restriction`` keeps, or ``None`` for all."""
        other = AnnDataCONST.VAR if self.axis == AnnDataCONST.OBS else AnnDataCONST.OBS
        #
        restricting = Select(where=Logical.safe_join(restriction))
        _, mask = AnnDataCompiler(self.data, axis=other).compile_clauses(restricting)
        #
        kept = fill_mask(mask(self.data))
        if kept.all():
            return None
        with settings.override(remove_unused_categories=remove_unused_categories):
            return self.data[kept] if other == AnnDataCONST.OBS else self.data[:, kept]

    def _prepare(
        self, selectable: Select, *, remove_unused_categories: bool = False
    ) -> tuple[AnnDataCompiler, Select, _AnnDataExpr | None]:
        """Restrict the table by the plan's opposite-axis conjuncts.

        Returns the compiler over the restricted table, the plan of remaining conjuncts, and
        their filter already compiled when the restriction left the whole table, else ``None``.
        """
        restriction, remaining, masks = [], [], []
        for conjunct in conjuncts(selectable.where):
            # pylint: disable-next=protected-access
            mask = self._compiler._query_axis_mask(conjunct)  # noqa: SLF001
            if mask is None:
                restriction.append(conjunct)
                continue
            remaining.append(conjunct)
            masks.append(mask)
        #
        plan = selectable
        if restriction:
            plan = selectable.model_copy(update={"where": Logical.safe_join(remaining)})
            table = self._narrowed_table(
                restriction, remove_unused_categories=remove_unused_categories
            )
            if table is not None:
                return AnnDataCompiler(table, axis=self.axis), plan, None
        #
        mask = masks[0] if len(masks) == 1 else None
        if len(masks) > 1:
            # pylint: disable-next=protected-access
            mask = self._compiler._combine(LogicalOperator.AND, tuple(masks))  # noqa: SLF001
        return self._compiler, plan, mask

    def on_sampleid(self, expr: Select, sampleid: str | None = None) -> Select:
        """Return ``expr`` constrained to ``sampleid`` by the sample column, when it can."""
        selectable = self._as_select(expr)
        return self._append_filter(
            selectable, get_sidus_keys(self.data)[2], sampleid, get_sampleid(self.data)
        )

    def on_region(self, expr: Select, region: str | None = None) -> Select:
        """Return ``expr`` constrained to the element ``region`` through the region key."""
        selectable = self._as_select(expr)
        named = walk_filtered(
            selectable, Column, QueryCONST.REGION_KEY, reduction_filters=True
        )
        region_key = next((column.region_key for column in named), None)
        regions, region_key, _ = _get_table_keys(self.data, region_key)
        #
        return self._append_filter(selectable, region_key, region, regions)

    def compile(self, expr: Expr) -> _AnnDataExpr:
        """Lower ``expr`` against this engine's table into a reusable artifact."""
        return self._compiler.compile(expr)

    def execute(
        self, expr: Expr | _AnnDataExpr, data: AnnData | None = None
    ) -> pd.api.extensions.ExtensionArray | pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Compile ``expr`` and run it against ``data``, defaulting to this table."""
        compiled = self._compiler.compile(expr) if isinstance(expr, Expr) else expr
        return compiled(self.data if data is None else data)

    def select_masks(self, expr: Select) -> ak.Array | np.ndarray | None:
        """Return the filter's mask over the relation the plan runs on, or ``None``.

        A dense mask is filled ``False`` where missing; a ragged one keeps ``None``.
        """
        compiler, selectable, mask = self._prepare(self._as_select(expr, "masks"))
        _, mask = compiler.compile_clauses(selectable, mask=mask)
        if mask is None:
            return None
        out = mask(compiler.table)
        return out if mask.shape is ReadShape.RAGGED else fill_mask(out)

    def select_data(
        self, expr: Select
    ) -> pd.api.extensions.ExtensionArray | pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the data ``expr`` projects, restricted by its filter.

        One projection returns its read as the store holds it; several return a frame.
        """
        compiler, selectable, mask = self._prepare(self._as_select(expr))
        return compiler.compile_select(selectable, mask=mask)(compiler.table)

    def select_table(self, expr: Select) -> AnnData:
        """Return an in-memory copy of the table restricted to what ``expr`` selects."""
        compiler, selectable, mask = self._prepare(
            self._as_select(expr, "subset-table"), remove_unused_categories=True
        )
        columns, mask_expr = compiler.compile_clauses(selectable, mask=mask)
        return _TableSelector.select_table(compiler.table, columns, mask_expr, self.axis)
