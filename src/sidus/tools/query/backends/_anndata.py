"""The AnnData backend: resolves and evaluates the query IR against AnnData.

Everything that knows about AnnData's storage layout lives here, so the IR in
:mod:`~._expr` stays neutral.

Columns are resolved against a *schema* when the plan is compiled, and the
resulting :class:`~.CompiledExpr` is executed against
data afterwards -- the same split a SQL compiler makes between catalog lookup
and query execution. Resolution is what determines a column's axis and whether
it is ragged, so it cannot be deferred to execution without losing the
compile-time checks that make ragged combination safe.
"""

import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from numbers import Number
from typing import Any, ClassVar, Literal, Self

import awkward as ak
import dask.array as da
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata import acc as ad
from scipy.sparse import csr_matrix, issparse

from sidus.logging.exceptions import CompileError
from sidus.shared._constants import AnnDataCONST, QueryCONST, SpatialCONST
from sidus.tools.query._compiler import BaseCompiler, CompiledExpr
from sidus.tools.query._expr import Agg, Alias, Column, Expr, Join, Projection, Select, Where
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.utils._tables import (
    _check_awkward_compatibility,
    _get_awkward_field_from_iter,
    _verify_table_key,
    get_sidus_keys,
)
from sidus.utils._utils import _as_list


def get_query_keys(
    column: Column,
    table: AnnData,
    element_id: str | None = None,
    *,
    strict: bool = False,
) -> ad.MetaAcc | ad.MultiMapAcc | ad.GraphMapAcc | ad.LayerAcc | ad.LayerMapAcc | None:
    """Resolve the AnnData location holding ``column``'s field.

    Args:
        column: The column to resolve.
        table: Table to search for the column's ``field``.
        element_id: Table element key being evaluated. When both this and the
            column's ``table_name`` are set, a mismatch means the column does
            not apply to this table.
        strict: Whether a missing field raises instead of returning ``None``.

    Returns:
        The resolved table value location, such as ``A.obs`` or ``A.var``, or
        ``None`` when this column does not apply to the table.

    Examples:
        Given ``adata`` holding ``phenotype`` in ``obs`` and ``gene_name`` in
        ``var``, the resolved location is an accessor, not a plain string::

            >>> get_query_keys(Column(field="phenotype"), adata, "cell_table")
            A.obs
            >>> get_query_keys(Column(field="gene_name", table_key="var"), adata)
            A.var
    """
    if (None in (element_id, column.table_name) or element_id == column.table_name) and (
        None in (get_sidus_keys(table)[0], column.dtype)
        or get_sidus_keys(table)[0] == column.dtype
    ):
        return _verify_table_key(table, column.column_key, column.table_key, required=strict)
    if strict:
        args = (column.column_key, column.table_key, column.table_name, column.dtype)
        raise CompileError(CompileError.INVALID_FIELD, args)
    return None


@dataclass(frozen=True)
class _AnnDataExpr(CompiledExpr):
    """Resolve and check the storage location a column addresses.

    Args:
        *args: Passed to :class:`~.CompiledExpr`.
        index: The feature position along the column's axis, or ``None`` when the
            column is ragged, aligned to the query axis, or is a layer expression.
            This is resolved at compile time, so the resulting callable does not
            need to look up the feature position at runtime.
        **kwargs: Passed to :class:`~.CompiledExpr`.
    """

    index: int | None = None
    still_awkward: bool = True

    @classmethod
    def from_table(
        cls, table: AnnData, expr: Column, query_axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> Self:
        """Resolve and check the storage location a column addresses.

        Args:
            table: The table to resolve against.
            expr: The column being read.
            query_axis: The axis being selected along. This determines the output shape
                of the query, which is not necessarily the same as the column's ``axis``.
                See :class:`~.CompiledExpr` docstring for details.

        Raises:
            NotImplementedError: If the column resolves to ``obsp`` or ``varp``.
                These are pairwise matrices over one axis and could be implemented in
                the future, but are not currently supported.
        """
        table_key = get_query_keys(expr, table, strict=True)
        #
        if table_key in (ad.A.obsp, ad.A.varp):
            msg = f"Table key {table_key} is not supported for selection."
            raise NotImplementedError(msg)
        #
        column_key = expr.column_key
        axis = table_key.dim if table_key != ad.A.layers else None

        if table_key in (ad.A.layers, ad.A.varm, ad.A.obsm) or axis == query_axis:
            index = None
        else:
            lookup = table_key[None] if expr.var_column is None else table_key[expr.var_column]
            if expr.field not in table[lookup]:
                raise CompileError(CompileError.MISSING_FIELD, (expr.field, table_key))
            index = int(
                pd.Index(table[lookup]).get_indexer(_as_list(expr.field, allow_none=True))[0]
            )
        #
        layer_name = None if expr.layer_name == AnnDataCONST.X else expr.layer_name
        #
        return cls(
            fn=lambda x: x,
            table_key=table_key,
            column_key=column_key,
            axis=axis,
            query_axis=query_axis,
            layer_name=layer_name,
            index=index,
        )

    @property
    def is_awkfield(self) -> bool:
        """Whether ``column`` addresses a ragged (awkward) obsm field.

        A ``':'`` in the field name denotes ragged access for an obsm field.

        Returns:
            Whether reading this column yields a ragged result.
        """
        return (
            self.still_awkward
            and self.column_key is not None
            and AnnDataCONST.AWKWARD_ARRAY_ID_SEP in self.column_key
            and self.table_key in (None, ad.A.obsm, AnnDataCONST.OBSM)
        )


class _AnnDataSelector:
    """Reads the data a column addresses. Applies no filtering."""

    N_AXES: ClassVar[int] = 2
    """A table spans two axes, so a read is at most two-dimensional."""

    def __init__(self, expr: _AnnDataExpr):
        self.expr = expr

    def to_dense(
        self, _x: np.ndarray | np.ma.MaskedArray | csr_matrix | da.Array
    ) -> np.ndarray | np.ma.MaskedArray | da.Array:
        """Return a dense array, flattening a one-feature read to one dimension.

        ``csr_matrix[:, 1]`` keeps a singleton second dimension and
        ``csr_matrix[1]`` a singleton first one, where a dense read of either
        is already flat.

        Args:
            _x: A dense array, a masked array, or any scipy sparse matrix or
                array. Anything else, e.g. a dask array, or an ``h5py``/``zarr``
                dataset from a backed table, passes through as it is, so a
                lazy read stays lazy.

        Returns:
            A dense array sharing the table's buffer where the container allows
            it, shaped ``(n,)`` when ``single_feature``. A masked array keeps
            its mask: what a missing entry means is the evaluator's decision,
            not the reader's.
        """
        if np.ma.isMaskedArray(_x):
            values = np.ma.asanyarray(_x)  # keeps both the mask and the buffer
        elif isinstance(_x, np.ndarray):
            values = np.asarray(_x)  # strips ArrayView; shares the buffer
        elif issparse(_x):
            values = np.asarray(_x.toarray())
        else:
            values = _x
        #
        if self.expr.index is None or len(values.shape) != _AnnDataSelector.N_AXES:
            return values
        return values.reshape(-1)

    def select_data(
        self, table: AnnData
    ) -> pd.api.extensions.ExtensionArray | np.ndarray | ak.Array:
        """Return the data ``column`` addresses in ``table``.

        Args:
            table: The table to read from.
            expr: The expression to evaluate.

        Returns:
            The values, not copied: a pandas extension array for metadata, an
            array for a matrix read, or an ``ak.Array`` for a ragged obsm
            field.
        """
        #
        if self.expr.is_awkfield:
            keys = self.expr.column_key.split(AnnDataCONST.AWKWARD_ARRAY_ID_SEP)
            return _get_awkward_field_from_iter(
                keys[1:], array=table[self.expr.table_key[keys[0]]]
            )
        #
        if self.expr.index is None:
            return self.to_dense(table[self.expr.table_key[self.expr.column_key]])
        #
        data = (
            table[ad.A.layers[self.expr.layer_name]][self.expr.index]
            if self.expr.query_axis == self.expr.axis
            else table[ad.A.layers[self.expr.layer_name]][:, self.expr.index]
        )
        #
        return self.to_dense(data)


class _OperatorEvaluator:
    """Applies a comparison operator to selected data.

    Dispatch is by container type: pandas, awkward, and numpy each need a
    different spelling of the same comparison.
    """

    NUMPY_OPERATORS: ClassVar[dict[Operator, Callable[..., Any]]] = {
        Operator.EQ: np.equal,
        Operator.NE: np.not_equal,
        Operator.GT: np.greater,
        Operator.LT: np.less,
        Operator.GE: np.greater_equal,
        Operator.LE: np.less_equal,
        Operator.IN: np.isin,
        Operator.NOT_IN: lambda x, y: ~np.isin(x, y),
        Operator.BETWEEN: lambda x, y: np.logical_and(
            np.greater_equal(x, y[0]), np.less_equal(x, y[1])
        ),
        Operator.BITWISE_AND: np.bitwise_and,
        Operator.BITWISE_OR: np.bitwise_or,
    }

    PANDAS_OPERATORS: ClassVar[dict[Operator, Callable[..., Any]]] = {
        Operator.EQ: operator.eq,
        Operator.NE: operator.ne,
        Operator.GT: operator.gt,
        Operator.LT: operator.lt,
        Operator.GE: operator.ge,
        Operator.LE: operator.le,
        Operator.BITWISE_AND: operator.and_,
        Operator.BITWISE_OR: operator.or_,
    }

    @staticmethod
    def _eval_numpy(array: np.ndarray, op: Operator, value: Any) -> np.ndarray:
        """Apply the operator with NumPy semantics."""
        return _OperatorEvaluator.NUMPY_OPERATORS[op](array, value)

    @staticmethod
    def _as_bool(result: Any) -> np.ndarray:
        """Return a plain boolean array, reading missing as False.

        Comparing a nullable extension array yields a ``BooleanArray``, which
        holds ``pd.NA`` and cannot index a NumPy array. Collapsing missing to
        False here is the flat counterpart of the ``ak.fill_none(..., False)``
        that :meth:`_eval_awkward` applies to ragged results.
        """
        return (
            result.to_numpy(dtype=bool, na_value=False)
            if isinstance(result, pd.api.extensions.ExtensionArray)
            else np.asarray(result, dtype=bool)
        )

    @staticmethod
    def _eval_pandas(
        array: pd.Series | pd.api.extensions.ExtensionArray, op: Operator, value: Any
    ) -> pd.Series | np.ndarray:
        """Apply the operator with pandas semantics.

        This covers extension arrays as well as ``Series``, which is what
        reads produce when accessing a column from an AnnData object.
        For example, ``adata[A.obs['x']]`` hands back ``df['x'].array``.
        The distinction is not cosmetic: a ``Categorical`` compares against
        its codes here, where NumPy would first densify it to an object array.

        Returns:
            A ``Series`` when given one, so labels survive; otherwise a plain
            boolean array.
        """
        if op == Operator.IN:
            result = array.isin(value)
        elif op == Operator.NOT_IN:
            result = ~array.isin(value)
        elif op == Operator.BETWEEN:
            lower, upper = value
            if not isinstance(array, pd.Series):
                return _OperatorEvaluator._as_bool(
                    array >= lower
                ) & _OperatorEvaluator._as_bool(array <= upper)
            result = array.between(lower, upper, inclusive="both")
        else:
            result = _OperatorEvaluator.PANDAS_OPERATORS[op](array, value)
        #
        if isinstance(array, pd.Series):
            return result
        return _OperatorEvaluator._as_bool(result)

    @staticmethod
    def _awk_is_in(values: ak.Array, value: list[str | Number]) -> ak.Array:
        """Apply the ``in`` filter to a ragged array.

        ``value`` must be non-empty: the strategy is chosen from its first
        element.
        """
        if isinstance(value[0], str):
            return ak.str.is_in(values, value)  # pylint: disable=no-member
        # A regular array can go through NumPy directly.
        if isinstance(value[0], Number) and len(np.unique_values(ak.num(values))) == 1:
            return ak.from_regular(np.isin(values, value))
        mask = ak.zeros_like(values, dtype=bool)
        for val in value:
            mask = mask | (values == val)
        return mask

    @staticmethod
    def _eval_awkward(array: ak.Array, op: Operator, value: Any) -> ak.Array:
        """Apply the operator to a ragged array, treating missing as False."""
        if op == Operator.IN:
            awk = _OperatorEvaluator._awk_is_in(array, value)
        elif op == Operator.NOT_IN:
            awk = ~_OperatorEvaluator._awk_is_in(array, value)
        else:
            awk = _OperatorEvaluator._eval_numpy(array, op, value)
        return ak.fill_none(awk, value=False)

    @staticmethod
    def evaluate(data: Any, op: Operator, value: Any) -> Any:
        """Apply ``op`` to ``data``, dispatching on the container type.

        Extension arrays go the pandas way, not the NumPy way: a metadata read
        returns ``df[k].array``, and sending a ``Categorical`` through
        :func:`numpy.isin` densifies it to an object array first.
        """
        if isinstance(data, (pd.Series, pd.api.extensions.ExtensionArray)):
            return _OperatorEvaluator._eval_pandas(data, op, value)
        if isinstance(data, ak.Array):
            return _OperatorEvaluator._eval_awkward(data, op, value)
        return _OperatorEvaluator._eval_numpy(data, op, value)

    @staticmethod
    def all_true(data: Any) -> Any:
        """Return an all-True mask shaped like ``data``."""
        if isinstance(data, ak.Array):
            return ak.ones_like(data, dtype=bool)
        if isinstance(data, pd.Series):
            return pd.Series(data=True, index=data.index)
        return np.ones(np.shape(data), dtype=bool)


class _LogicalEvaluator:
    """Evaluate logical expressions in the context of an AnnData object."""

    BINARY: ClassVar[dict[LogicalOperator, Callable[[bool, bool], bool]]] = {
        LogicalOperator.AND: operator.and_,
        LogicalOperator.OR: operator.or_,
        LogicalOperator.XOR: operator.xor,
    }

    @staticmethod
    def axes(operands: tuple[_AnnDataExpr, ...]) -> Literal["obs", "var"] | None:
        """Return the axes of the operands, ignoring scalars."""
        axes = {operand.axis for operand in operands if operand.axis is not None}
        if len(axes) > 1:
            raise CompileError(CompileError.MIXED_AXIS, tuple(sorted(axes)))
        return next(iter(axes), None)

    @staticmethod
    def get_keys(operands: tuple[_AnnDataExpr, ...]) -> str | None:
        """Return the key of the first ragged operand, or of the first operand."""
        keys = [operand.column_key for operand in operands if operand.is_awkfield]
        return next(iter(keys or [operand.column_key for operand in operands]), None)

    @staticmethod
    def evaluate(data: Any, op: LogicalOperator, operands: tuple[_AnnDataExpr, ...]) -> Any:
        """The logical operator applied to the operands' data, dispatching on data type."""
        if op is LogicalOperator.NOT:
            return ~operands[0](data)
        #
        datas = [operand(data) for operand in operands]
        ragged = [d for d in datas if isinstance(d, ak.Array)]
        keys = [
            o.column_key
            for o, d in zip(operands, datas, strict=True)
            if isinstance(d, ak.Array)
        ]
        #
        if len(ragged) > 1 and not _check_awkward_compatibility(ragged):
            raise CompileError(CompileError.MIXED_SOURCE, tuple(keys[:2]))
        return reduce(_LogicalEvaluator.BINARY[op], datas)


class _AggEvaluator:
    """Evaluate aggregation expressions in the context of an AnnData object."""

    AWK_AGG: ClassVar[dict[AggregateOperator, Callable[..., ak.Array]]] = {
        AggregateOperator.ANY: ak.any,
        AggregateOperator.ALL: ak.all,
        AggregateOperator.MEAN: ak.mean,
    }
    #
    NUMPY_AGG: ClassVar[dict[AggregateOperator, Callable[..., np.ndarray]]] = {
        AggregateOperator.ANY: np.any,
        AggregateOperator.ALL: np.all,
        AggregateOperator.MEAN: np.mean,
    }

    @staticmethod
    def return_kind(
        op: AggregateOperator, operand: _AnnDataExpr
    ) -> tuple[Literal["mask", "values", "scalar"], Literal["obs", "var"] | None]:
        """Return the kind of result an aggregation produces."""
        reduces_to_mask = op in (AggregateOperator.ANY, AggregateOperator.ALL)
        kind = SpatialCONST.MASK if reduces_to_mask else QueryCONST.VALUES
        #
        if operand.is_awkfield:
            return kind, operand.axis
        if operand.axis is None and operand.kind == SpatialCONST.MASK:
            return kind, operand.query_axis
        return "scalar", None

    @staticmethod
    def evaluate(
        data: Any,
        op: AggregateOperator,
        operand_axis: int | None,
        operand_kind: Literal["mask", "values", "scalar"],
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> Callable[..., Any]:
        """Evaluate an aggregation expression in the context of an AnnData object."""
        #
        if isinstance(data, ak.Array):
            return _AggEvaluator.AWK_AGG[op](data, axis=1)
        #
        if operand_axis is None and operand_kind == SpatialCONST.MASK:
            # A representation spans both axes; reduce away the one we are not selecting on.
            over = 1 if query_axis == AnnDataCONST.OBS else 0
            return _AggEvaluator.NUMPY_AGG[op](data, axis=over)
        #
        return _AggEvaluator.NUMPY_AGG[op](data)


class _SelectEvaluator:
    """Evaluate select expressions in the context of an AnnData object."""

    @staticmethod
    def _instance_index(
        data: AnnData, keys: str | tuple[str, str], query_axis: Literal["obs", "var"]
    ) -> pd.Index | pd.MultiIndex:
        """Label the projection by the key joining this table to its element.

        A pair of keys becomes a :class:`~pandas.MultiIndex`. That is the form
        that works for a table spanning several regions, where instance ids
        repeat and a single key does not identify a row on its own.
        """
        df = data.obs if query_axis == AnnDataCONST.OBS else data.var
        if isinstance(keys, str):
            return pd.Index(df[keys], name=keys)
        return pd.MultiIndex.from_arrays([df[key] for key in keys], names=list(keys))

    @staticmethod
    def _get_instance_keys(nodes: tuple[Projection, ...]) -> str | tuple[str, str] | None:
        """Return the key(s) joining this table to its element.

        A pair of keys is returned when the table spans several regions, where
        instance ids repeat and a single key does not identify a row on its own.
        """
        node_keys = (
            node.instance_key
            for node in nodes
            if getattr(node, "instance_key", None) is not None
        )
        return next(node_keys, None)

    @staticmethod
    def _project_single_column(
        expr: _AnnDataExpr, keys: str | tuple[str, str] | None
    ) -> _AnnDataExpr:
        """Return a single column as its own projection.

        A single column is its own projection and is returned as-is, so a single
        read still comes back in whatever container it was read from.
        """
        if keys is None:
            return expr
        return expr.replace(
            fn=lambda data: pd.Series(
                expr(data), index=_SelectEvaluator._instance_index(data, keys, expr.query_axis)
            )
        )

    @staticmethod
    def project(
        nodes: tuple[Projection, ...],
        columns: tuple[_AnnDataExpr, ...],
        query_axis: Literal["obs", "var"],
    ) -> _AnnDataExpr:
        """Return one artifact producing the whole projection.

        A lone column is its own projection and is returned as-is, so a single
        read still comes back in whatever container it was read from. Several
        become one frame of ``(n_entities, n_fields)`` *at execution time* --
        this always returns a single :class:`~.CompiledExpr`.

        A frame rather than a stacked array because projections routinely mix
        dtypes -- a numeric layer column beside a categorical obs column.

        When a column names an ``instance_key``, the result is labelled by it,
        so a caller assigning into the element this table annotates aligns on
        the join key rather than on position.
        """
        keys = _SelectEvaluator._get_instance_keys(nodes)
        #
        if len(columns) == 1:
            return _SelectEvaluator._project_single_column(columns[0], keys)
        #
        names = [getattr(node, QueryCONST.FIELD, None) or node.kind for node in nodes]

        def _frame(data: AnnData) -> pd.DataFrame:
            frame = pd.DataFrame({at: column(data) for at, column in enumerate(columns)})
            frame.columns = names
            if keys is not None:
                frame.index = _SelectEvaluator._instance_index(data, keys, query_axis)
            return frame

        return _AnnDataExpr(fn=_frame, axis=next((c.axis for c in columns if c.axis), None))

    @staticmethod
    def validate_mask(
        expr: Select, columns: tuple[_AnnDataExpr, ...], mask: _AnnDataExpr
    ) -> None:
        """Raise if ``mask`` is not a boolean array."""
        if mask.kind != SpatialCONST.MASK:
            raise CompileError(CompileError.NOT_A_MASK, (expr.where.kind, mask.kind))
        #
        for node, column in zip(expr.columns, columns, strict=True):
            if not mask.is_awkfield or column.is_awkfield:
                continue
            name = getattr(node, QueryCONST.FIELD, None) or node.kind
            raise CompileError(CompileError.RAGGED_FILTER, (name, mask.column_key, mask.axis))


def _refuse_groupby(plan: Select, owner: object) -> None:
    """Reject a plan that groups, which no AnnData lowering implements.

    Args:
        plan: The selection being compiled or executed.
        owner: Whichever of the compiler or the engine is refusing.

    Raises:
        NotImplementedError: If ``plan`` carries a ``groupby``. The IR accepts
            the clause but this backend has no reduction for it.
    """
    if not plan.groupby:
        return
    fields = tuple(column.field for column in plan.groupby)
    msg = (
        f"{type(owner).__name__} does not support 'groupby' expressions "
        f"(grouping on {fields}). Reduce with an aggregation instead, or group "
        "the projected result yourself."
    )
    raise NotImplementedError(msg)


class AnnDataCompiler(BaseCompiler[_AnnDataExpr]):
    """Lowers the query IR into callables over an :class:`~anndata.AnnData`.

    Columns are resolved against ``table`` at compile time, which is what
    determines each node's axis and raggedness. The resulting artifact is then
    reusable against any table sharing that table.

    Args:
        table: A representative table used to resolve columns.
        axis: The axis being selected along.

    Examples:
        Given ``adata`` whose ``obs["group"]`` reads ``["A", "B", "A", "B"]``,
        compiling a projection filtered to group ``A`` and running it against
        that table keeps the matching rows::

            >>> from sidus.tools.query._expr import select
            >>> compiled = AnnDataCompiler(adata).compile(select(field="group", value=["A"]))
            >>> compiled(adata)
            array(['A', 'A'], dtype=object)
    """

    def __init__(self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS):
        self.table = table
        self.axis = axis

    def compile_column(self, expr: Column) -> _AnnDataExpr:
        """Read the data a column addresses, resolving it against the table."""
        #
        ad_expr = _AnnDataExpr.from_table(table=self.table, expr=expr, query_axis=self.axis)
        return ad_expr.replace(fn=lambda data: _AnnDataSelector(ad_expr).select_data(data))

    def compile_alias(self, expr: Alias) -> _AnnDataExpr:
        """Names are metadata in memory, so this is the aliased expression."""
        return self.compile(expr.expression)

    def compile_where(self, expr: Where) -> _AnnDataExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op."""
        column = self.compile(expr.column)
        if expr.is_noop():
            return column.replace(
                fn=lambda data: _OperatorEvaluator.all_true(column(data)),
                kind=SpatialCONST.MASK,
            )
        op, value = expr.operator, expr.value
        return column.replace(
            fn=lambda data: _OperatorEvaluator.evaluate(column(data), op, value),
            kind=SpatialCONST.MASK,
        )

    def compile_join(self, expr: Join) -> _AnnDataExpr:
        """Combine predicates, broadcasting flat operands into ragged ones.

        Raises:
            CompileError: If the operands resolve on different axes, or are
                ragged with layouts that cannot be combined element-wise, or the logical
                operator has no implementation here.
        """
        operands = tuple(self.compile(operand) for operand in expr.operands)
        op = expr.operator
        #
        return _AnnDataExpr(
            fn=lambda data: _LogicalEvaluator.evaluate(data, op, operands=operands),
            column_key=_LogicalEvaluator.get_keys(operands),
            axis=_LogicalEvaluator.axes(operands),
            kind=SpatialCONST.MASK,
            query_axis=self.axis,
            still_awkward=any(op.is_awkfield for op in operands),
        )

    def compile_agg(self, expr: Agg) -> _AnnDataExpr:
        """Reduce an expression by one dimension.

        Three cases, distinguished by what the operand is aligned to:

        - **ragged** -- collapse the ragged dimension, leaving a flat result on
          the same axis. This is the explicit ragged-to-flat boundary.
        - **unaligned** (``axis=None``, a layer or other 2-D representation) --
          collapse the *other* axis, leaving one value per entity on this
          compiler's join axis.
        - **flat** -- already one value per entity, so reduce to a scalar.

        ``ANY``/``ALL`` keep the result usable as a filter; ``MEAN`` marks it
        ``"values"``, which :meth:`compile_select` then refuses as a mask.

        Raises:
            CompileError: If the aggregation operator has no reducer.
        """
        subexpr = self.compile(expr.column)
        #
        op = expr.operator
        operand_axis, operand_kind, query_axis = subexpr.axis, subexpr.kind, subexpr.query_axis
        return_kind, return_axis = _AggEvaluator.return_kind(op, subexpr)
        #
        return subexpr.replace(
            fn=lambda data: _AggEvaluator.evaluate(
                subexpr(data), op, operand_axis, operand_kind, query_axis
            ),
            still_awkward=False,
            axis=return_axis,
            kind=return_kind,
        )

    def _compile_select_groups(
        self, expr: Select, columns: tuple[_AnnDataExpr, ...]
    ) -> _AnnDataExpr | None:
        """Compile the grouping mask clauses of a select expression.

        Returns:
            The compiled grouping mask, or ``None`` if no grouping is specified.
        """
        if expr.where is None:
            return None
        #
        mask = self.compile(expr.where)
        _SelectEvaluator.validate_mask(expr, columns, mask)
        return mask

    def _compile_select_columns(
        self, expr: Select, columns: tuple[_AnnDataExpr, ...], mask: _AnnDataExpr | None
    ) -> _AnnDataExpr | None:
        """Project columns, applying the filter when one is present.

        Raises:
            CompileError: If the filter does not produce a mask -- a ``mean``
                reduction, say -- or if a ragged filter is applied to a flat
                column, whose rows it has no per-element shape for.
        """
        if not columns:
            return None
        #
        if mask is None:
            return _SelectEvaluator.project(expr.columns, columns, self.axis)
        #
        projected = _SelectEvaluator.project(expr.columns, columns, self.axis)
        return projected.replace(fn=lambda data: projected(data)[mask(data)])

    def compile_select(self, expr: Select) -> _AnnDataExpr:
        """Project columns, applying the filter when one is present.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``. The IR
                accepts the clause but this backend has no reduction for it.
            CompileError: If the filter does not produce a mask -- a ``mean``
                reduction, say -- or if a ragged filter is applied to a flat
                column, whose rows it has no per-element shape for.
        """
        _refuse_groupby(expr, self)
        #
        columns = tuple(self.compile(column) for column in expr.columns)
        #
        if expr.where is None and not columns:
            raise CompileError(CompileError.NOOP_SELECT, (columns, expr.where))
        #
        mask = self._compile_select_groups(expr, columns)
        projected = self._compile_select_columns(expr, columns, mask)
        #
        return mask if projected is None else projected


class AnnDataEngine:
    """Executes query plans against one :class:`~anndata.AnnData` table.

    Owns an :class:`~.AnnDataCompiler` for lowering and the table for execution
    -- the split a SQL backend makes between statement compilation and the
    connection that runs statements. :meth:`compile` and :meth:`execute` are
    the general-purpose entry points; :meth:`filter_masks` and :meth:`select`
    implement the :class:`~.QueryEngine` seam
    the front end is written against.

    Args:
        table: The table queries run against, also used to resolve columns at
            compile time.
        axis: The axis queries join on.

    Examples:
        Given ``adata`` whose ``obs["group"]`` reads ``["A", "B", "A", "B"]``,
        a one-shot selection names the table once, at construction::

            >>> from sidus.tools.query._expr import select
            >>> AnnDataEngine(adata).execute(select(field="group", value=["A"]))
            array(['A', 'A'], dtype=object)
    """

    def __init__(self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS):
        self.table = table
        self.axis = axis
        self.compiler = AnnDataCompiler(table, axis=axis)

    def _check_alignment(self, compiled: CompiledExpr, name: str) -> None:
        """Reject a predicate that cannot produce a mask on the join axis.

        Args:
            compiled: The compiled predicate to check.
            name: How to name the predicate in the error message.

        Raises:
            CompileError: If the predicate aligns to no axis, meaning it spans
                both and would produce a two-dimensional mask, or aligns to
                the axis this engine does not join on.
        """
        if compiled.axis is None:
            raise CompileError(CompileError.NO_AGGREGATOR, (name, self.axis))
        if compiled.axis != self.axis:
            raise CompileError(CompileError.CROSS_AXIS, (name, compiled.axis, self.axis))

    def _as_indexed_series(self, values: np.ndarray | pd.Series) -> pd.Series:
        """Return ``values`` as a mask labeled by the axis it aligns to."""
        indices = (
            self.table.obs_names if self.axis == AnnDataCONST.OBS else self.table.var_names
        )
        if isinstance(values, pd.Series):
            return values.set_axis(indices)
        return pd.Series(np.asarray(values), index=indices)

    def filter_masks(
        self,
        predicate: Expr | None,
        *,
        mask: np.ndarray | pd.Series | None = None,
        name: str = "",
    ) -> tuple[pd.Series | None, ak.Array | None]:
        """Return the axis mask and the ragged mask for ``predicate``.

        Args:
            predicate: The filter to evaluate, or ``None`` to only pass
                ``mask`` through, labeled by the join axis.
            mask: An existing mask to intersect with, aligned to the join axis.
            name: How to name the predicate in error messages.

        Returns:
            A ``(mask, ragged_mask)`` pair. The first is always aligned to the
            join axis. The second is ``None`` unless the predicate reached into
            a ragged representation, in which case it retains the element-level
            detail the reduced mask cannot express.

        Raises:
            CompileError: If the predicate spans both axes without an
                aggregator, or resolves on the axis this engine does not
                join on.
        """
        if predicate is None:
            return (None if mask is None else self._as_indexed_series(mask)), None
        #
        compiled = self.compile(predicate)
        self._check_alignment(compiled, name)
        #
        result = compiled(self.table)
        ragged = result if compiled.is_awkfield else None
        flat = ak.any(result, axis=1) if compiled.is_awkfield else result
        #
        out = self._as_indexed_series(flat)
        if mask is not None:
            out &= self._as_indexed_series(mask)
        return out, ragged

    def _apply_mask(
        self,
        values: Any,
        compiled: _AnnDataExpr | None,
        mask: np.ndarray | pd.Series | None,
    ) -> Any:
        """Restrict ``values`` to ``mask``, along the axis being selected.

        Applied *after* the read rather than by narrowing the table first.
        Restricting the table builds an AnnData view, which materializes the
        whole of a layer before a single column is taken out of it, and --
        more importantly -- re-indexes the axis that a ragged mask is aligned
        to.

        Args:
            values: The values read for the projection.
            compiled: The artifact that produced them, or ``None`` for the
                primary matrix, which spans both axes by definition.
            mask: The flat mask to apply, or ``None`` for no restriction.
        """
        if mask is None:
            return values
        selector = np.asarray(mask)
        #
        spans_both_axes = compiled is None or (
            compiled.axis is None and not compiled.is_awkfield
        )
        if spans_both_axes and np.ndim(values) > 1:
            return values[selector] if self.axis == compiled.axis else values[:, selector]
        return values[selector]

    def select(
        self,
        plan: Select,
        *,
        mask: np.ndarray | pd.Series | None = None,
        ragged_mask: ak.Array | None = None,
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the data ``plan`` projects, restricted by the masks.

        Args:
            plan: The selection to evaluate. With nothing projected this falls
                back to the primary matrix, which is what a caller asking only
                for a layer expects.
            mask: A mask aligned to the join axis restricting the selection.
            ragged_mask: A ragged mask restricting ragged selections.

        Returns:
            The projected values. One projection returns whatever it read -- a
            pandas extension array for metadata, an array for a matrix column,
            an ``ak.Array`` for a ragged field. Several return a
            ``(n_entities, n_fields)`` frame, so they sit side by side rather
            than stacking.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``. Checked
                here as well as at compile time, because the fallback below
                returns before anything is compiled.
        """
        _refuse_groupby(plan, self)
        #
        if not plan.columns:
            return self._apply_mask(self.table.X, None, mask)
        #
        compiled = self.compile(plan)
        values = compiled(self.table)
        #
        # The ragged mask selects *within* each row and leaves the outer length
        # alone; the flat mask then drops rows. Both were built against the
        # unrestricted table, so this order is the only one that lines up.
        if compiled.is_awkfield and ragged_mask is not None:
            values = values[ragged_mask]
        return self._apply_mask(values, compiled, mask)

    def compile(self, expr: Expr) -> _AnnDataExpr:
        """Lower ``expr`` against this engine's table into a reusable artifact.

        The artifact resolves columns against this table's schema and can then
        be executed against any table sharing it.
        """
        return self.compiler.compile(expr)

    def execute(self, expr: Expr, data: AnnData | None = None) -> Any:
        """Compile ``expr`` and run it against ``data``, defaulting to this table."""
        return self.compile(expr)(self.table if data is None else data)
