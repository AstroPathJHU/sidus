"""The AnnData backend: resolves and evaluates the query IR against AnnData.

Everything that knows about AnnData's storage layout lives here, so the IR in
:mod:`sidus.tools.query._expr` stays neutral.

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
from sidus.tools.query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools.query._expr import Agg, Alias, Column, Expr, Join, Projection, Select, Where
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools.query.backends._base import QueryEngine
from sidus.utils._tables import (
    _check_awkward_compatibility,
    _get_awkward_field_from_iter,
    _verify_table_key,
    get_sampleid,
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

    Two coordinates gate the lookup before it happens, and both must pass:
    ``element_id`` against the column's ``table_name``, and the table's
    :term:`datatype_key` (``get_sidus_keys(table)[0]``) against the column's
    ``dtype``. Each gate is satisfied when either side is unset or the two
    match, so a column carrying neither coordinate resolves against any table.
    A gate that fails means the column addresses a different table.

    Args:
        column: The column to resolve.
        table: Table to search for the column's ``field``.
        element_id: Table element key being evaluated, matched against the
            column's ``table_name``.
        strict: Whether a column that does not apply, or a missing field,
            raises instead of returning ``None``.

    Returns:
        The resolved table value location, such as ``A.obs`` or ``A.var``, or
        ``None`` when this column does not apply to the table.

    Raises:
        CompileError: If ``strict`` and either gate fails, naming the column
            key, table key, ``table_name`` and ``dtype`` that were asked for.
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
    def _get_valid_axis_index(
        cls, table: AnnData, expr: Column, table_key: str, query_axis: Literal["obs", "var"]
    ) -> tuple[int | None, ad.LayerMapAcc]:
        """Get the axis index when the column is resolved through ``id_column``.

        Performs additional validation to check if the key is resolved to the table
        and the correct axis before returning. Errors raised are described in the
        calling :meth:`~.AnnDataExpr.from_table` docstring.

        Returns:
            A tuple of the resolved index and table key.
        """
        lookup = table_key[None] if expr.id_column is None else table_key[expr.id_column]
        identifiers = pd.Index(table[lookup])
        #
        if expr.field not in identifiers:
            if expr.field in table[table_key]:
                raise CompileError(
                    CompileError.CROSS_AXIS_COLUMN, (expr.field, table_key, query_axis)
                )
            raise CompileError(CompileError.MISSING_FIELD, (expr.field, table_key))
        if not identifiers.is_unique:
            raise CompileError(
                CompileError.NON_UNIQUE_ID, (expr.id_column, table_key, expr.field)
            )
        #
        index = int(identifiers.get_indexer(_as_list(expr.field, allow_none=True))[0])
        layer_name = None if expr.layer_name == AnnDataCONST.X else expr.layer_name
        table_key = ad.A.layers[layer_name]
        #
        return index, table_key

    @classmethod
    def from_table(
        cls, table: AnnData, expr: Column, query_axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> Self:
        """Resolve and check the storage location a column addresses.

        Args:
            table: The table to resolve against.
            expr: The column being read.
            query_axis: The axis the result aligns to, which determines the output
                shape of the query. The column's own ``axis`` -- the axis its data
                comes from -- is resolved from the storage location, so a
                ``var``-identified feature read on an obs query keeps ``axis="var"``
                and gains an ``index``. See :class:`~.CompiledExpr` for details.

        Returns:
            An artifact carrying the resolved ``table_key``, ``column_key``,
            ``axis``, ``query_axis`` and ``index``, and an identity ``fn`` for
            the caller to replace with the read.

        Raises:
            NotImplementedError: If the column resolves to ``obsp`` or ``varp``.
                These are pairwise matrices over one axis and could be implemented in
                the future, but are not currently supported.
            CompileError: If an axis name is read as a column on its own axis; if
                a cross-axis identifier names a metadata column of the other axis
                instead of one of its values; if a cross-axis identifier is absent
                from both the id lookup and the frame columns; or if the identifying
                column holds duplicate values, so no single feature position can
                be resolved.
        """
        table_key = get_query_keys(expr, table, strict=True)
        #
        if table_key in (ad.A.obsp, ad.A.varp):
            msg = f"Table key {table_key} is not supported for selection."
            raise NotImplementedError(msg)
        #
        column_key = expr.column_key
        axis = table_key.dim if table_key != ad.A.layers else None

        if table_key in (ad.A.layers, ad.A.varm, ad.A.obsm):
            index = None
        elif axis == query_axis:
            if column_key not in table[table_key]:
                raise CompileError(CompileError.OWN_AXIS_NAME, (column_key, table_key))
            index = None
        else:
            index, table_key = cls._get_valid_axis_index(table, expr, table_key, query_axis)
        #
        return cls(
            fn=lambda x: x,
            table_key=table_key,
            column_key=column_key,
            axis=axis,
            query_axis=query_axis,
            index=index,
        )

    @property
    def is_awkfield(self) -> bool:
        """Is the expression for a ragged field (obsm and has ``':'`` in the field name)."""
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

    def __init__(self, expr: _AnnDataExpr) -> None:
        self.expr = expr

    def _to_dense(
        self, _x: np.ndarray | np.ma.MaskedArray | csr_matrix | da.Array
    ) -> np.ndarray | np.ma.MaskedArray | da.Array:
        """Return a dense array, flattening single features to one dimension.

        Args:
            _x: A dense array, a masked array, or any scipy sparse matrix or
                array.

        Returns:
            A dense array sharing the table's buffer where the container allows
            it, shaped ``(n,)`` when query is for a single feature. A masked array
            keeps its mask, downstream numpy operations ignore these values. A dask
            array or ``h5py``/``zarr`` dataset from a backed table, pass through as is,
            so a lazy read stays lazy.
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
        if self.expr.index is not None and values.ndim >= 1 and min(values.shape) == 1:
            return np.ravel(values)
        return values

    def data_from_table(
        self, table: AnnData
    ) -> pd.api.extensions.ExtensionArray | np.ndarray | ak.Array:
        """Return the data this selector's expression addresses in ``table``.

        Args:
            table: The table to read from.

        Returns:
            The values, not copied: a pandas extension array for metadata, an
            array for a matrix read, or an ``ak.Array`` for a ragged obsm field.
        """
        if self.expr.is_awkfield:
            keys = self.expr.column_key.split(AnnDataCONST.AWKWARD_ARRAY_ID_SEP)
            return _get_awkward_field_from_iter(
                keys[1:], array=table[self.expr.table_key[keys[0]]]
            )
        #
        if self.expr.index is None:
            return self._to_dense(table[self.expr.table_key[self.expr.column_key]])
        # (axis='obs' and query_axis='var') -> var shape
        # (axis='var' and query_axis='obs') -> obs shape
        data = (
            table[self.expr.table_key][self.expr.index]
            if self.expr.axis == AnnDataCONST.OBS
            else table[self.expr.table_key][:, self.expr.index]
        )
        #
        return self._to_dense(data)


class _OperatorEvaluator:
    """Applies a comparison operator to selected data.

    Dispatch is by container type: pandas, awkward, and numpy.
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
    """Element-wise callables for numpy arrays, also used for ragged reads."""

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
    """Element-wise callables for pandas containers.

    ``IN``, ``NOT_IN`` and ``BETWEEN`` are handled through the pandas methods
    in :meth:`_eval_pandas`.
    """

    @staticmethod
    def _eval_numpy(array: np.ndarray, op: Operator, value: Any) -> np.ndarray:
        """Apply the operator with NumPy semantics."""
        return _OperatorEvaluator.NUMPY_OPERATORS[op](array, value)

    @staticmethod
    def _as_bool(result: Any) -> np.ndarray:
        """Return a plain boolean array, reading missing as False."""
        return (
            result.to_numpy(dtype=bool, na_value=False)
            if isinstance(result, pd.api.extensions.ExtensionArray)
            else np.asarray(result, dtype=bool)
        )

    @staticmethod
    def _eval_pandas(
        array: pd.Series | pd.api.extensions.ExtensionArray, op: Operator, value: Any
    ) -> pd.Series | np.ndarray:
        """Apply the operator with pandas semantics."""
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
        """Apply an ``in`` filter to a ragged array.

        The strategy comes from the first filter value's type: strings go
        through ``ak.str.is_in``, numbers through numpy when every row has the
        same length, and anything else builds the mask by OR-ing element-wise
        equality against each filter value.
        """
        if isinstance(value[0], str):
            return ak.str.is_in(values, value)  # pylint: disable=no-member
        # A regular array can go through numpy directly.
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

        Returns:
            The comparison result in the container family ``data`` arrived in:
            a ``Series`` for a ``Series``, a boolean array for any other pandas
            container, an ``ak.Array`` for a ragged read, and a numpy array
            otherwise.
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
    }

    @staticmethod
    def axes(operands: tuple[_AnnDataExpr, ...]) -> Literal["obs", "var"] | None:
        """Return the one axis the operands resolve on, ignoring unaligned ones.

        Returns:
            The axis shared by every aligned operand, or ``None`` when every
            operand is unaligned -- a layer or other two-dimensional read.

        Raises:
            CompileError: If the operands resolve on more than one axis
                (:attr:`~.CompileError.MIXED_AXIS`).
        """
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
        """Apply ``op`` to the operands' data, dispatching on the container type.

        ``NOT`` short-circuits on the first operand: it inverts that operand's
        result and the remaining operands are never evaluated. The binary
        operators evaluate every operand and reduce the results left to right.

        Raises:
            CompileError: If two or more operands are ragged with layouts that
                cannot be combined element-wise
                (:attr:`~.CompileError.MIXED_SOURCE`).
        """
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
        """Return the kind of result an aggregation produces, and its axis.

        ``ANY``/``ALL`` keep the result usable as a filter (``"mask"``);
        ``MEAN`` marks it ``"values"``. What the result aligns to depends on
        the operand:

        - **ragged** -- the ragged dimension collapses, leaving the operand's
          own axis.
        - **unaligned mask** (``axis`` is ``None``) -- the axis that is not
          being selected on collapses, leaving the operand's ``query_axis``.
        - **flat** -- already one value per entity, so the result is
          ``("scalar", None)``.
        """
        reduces_to_mask = op in (AggregateOperator.ANY, AggregateOperator.ALL)
        kind = SpatialCONST.MASK if reduces_to_mask else QueryCONST.VALUES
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
    ) -> ak.Array | np.ndarray | np.generic:
        """Reduce ``data`` with ``op``, dispatching on the operand's alignment.

        Args:
            data: The operand's result.
            op: The reduction to apply.
            operand_axis: The axis the operand's data comes from, ``None`` for
                a layer or other two-dimensional read.
            operand_kind: How the operand's result may be used downstream.
            query_axis: The axis the result aligns to.

        Returns:
            The reduced result: an ``ak.Array`` with one value per row for a
            ragged operand, an array along ``query_axis`` for an unaligned
            mask, and a scalar for an operand that is already flat.
        """
        if isinstance(data, ak.Array):
            return _AggEvaluator.AWK_AGG[op](data, axis=1)
        #
        if operand_axis is None and operand_kind == SpatialCONST.MASK:
            # A representation spans both axes; reduce away the one we are not selecting on.
            over = 1 if query_axis == AnnDataCONST.OBS else 0
            return _AggEvaluator.NUMPY_AGG[op](data, axis=over)
        return _AggEvaluator.NUMPY_AGG[op](data)


class _SelectEvaluator:
    """Evaluate select expressions in the context of an AnnData object."""

    @staticmethod
    def _refuse_groupby(plan: Select | None) -> None:
        """Reject a plan that groups, which no AnnData lowering implements.

        Args:
            plan: The selection being compiled or executed.

        Raises:
            NotImplementedError: If ``plan`` carries a ``groupby``. The IR accepts
                the clause but this backend has no reduction for it.
        """
        if plan is None or not plan.groupby:
            return
        fields = tuple(column.field for column in plan.groupby)
        msg = (
            f"'groupby' expressions are not yet supported "
            f"(grouping on {fields}). Reduce with an aggregation instead, or group "
            "the projected result yourself."
        )
        raise NotImplementedError(msg)

    @staticmethod
    def _validate_mask(
        expr: Select, columns: tuple[_AnnDataExpr, ...], mask: _AnnDataExpr
    ) -> None:
        """Raise if ``mask`` is not a boolean array."""
        if mask.kind != SpatialCONST.MASK:
            raise CompileError(CompileError.NOT_A_MASK, (expr.where.kind, mask.kind))
        #
        for node, column in zip(expr.column, columns, strict=True):
            if not mask.is_awkfield or column.is_awkfield:
                continue
            name = getattr(node, QueryCONST.FIELD, None) or node.kind
            raise CompileError(CompileError.RAGGED_FILTER, (name, mask.column_key, mask.axis))

    @staticmethod
    def validate_query(
        plan: Select | None,
        columns: tuple[_AnnDataExpr, ...] | None,
        _query_axis: str,
        mask: _AnnDataExpr | None = None,
    ) -> None:
        """Raise if the plan is not executable against AnnData.

        Args:
            plan: The selection being compiled or executed.
            columns: A tuple of compiled columns, or ``None`` if no columns are projected.
            _query_axis: Accepted and unused, reserved for alignment checks
                between the columns and the axis being selected along.
            mask: The mask expression, or ``None`` if no mask is applied.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``.
            CompileError: If ``mask`` is not a boolean mask
                (:attr:`~.CompileError.NOT_A_MASK`), or if it is ragged while a
                projected column is flat
                (:attr:`~.CompileError.RAGGED_FILTER`).
        """
        _SelectEvaluator._refuse_groupby(plan)
        #
        if mask is not None:
            _SelectEvaluator._validate_mask(plan, columns, mask)

    @staticmethod
    def _instance_index(
        data: AnnData, keys: str | tuple[str, str], query_axis: Literal["obs", "var"]
    ) -> pd.Index | pd.MultiIndex:
        """Label the projection by the key joining this table to its element."""
        df = data.obs if query_axis == AnnDataCONST.OBS else data.var
        if isinstance(keys, str):
            return pd.Index(df[keys], name=keys)
        return pd.MultiIndex.from_arrays([df[key] for key in keys], names=list(keys))

    @staticmethod
    def _project_single_column(
        expr: _AnnDataExpr, keys: str | tuple[str, str] | None
    ) -> _AnnDataExpr:
        """Return a single column as its own projection."""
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
        node_keys = (
            node.instance_key
            for node in nodes
            if getattr(node, "instance_key", None) is not None
        )
        keys = next(node_keys, None)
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


class AnnDataCompiler(BaseQueryCompiler[_AnnDataExpr]):
    """Lowers the query IR into callables over an :class:`~anndata.AnnData`.

    Columns are resolved against ``table`` at compile time, which is what
    determines each node's axis and raggedness. The resulting artifact is then
    reusable against any table sharing that schema.

    Args:
        table: A representative table used to resolve columns.
        axis: The axis being selected along.
    """

    def __init__(self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS) -> None:
        self.table = table
        self.axis = axis

    def compile_column(self, expr: Column) -> _AnnDataExpr:
        """Read the data a column addresses, resolving it against the table."""
        #
        ad_expr = _AnnDataExpr.from_table(table=self.table, expr=expr, query_axis=self.axis)
        return ad_expr.replace(fn=lambda data: _AnnDataSelector(ad_expr).data_from_table(data))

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

    def compile_select(self, expr: Select) -> _AnnDataExpr:
        """Project columns, applying the filter when one is present.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``. The IR
                accepts the clause but this backend has no reduction for it.
            CompileError: If the filter does not produce a mask -- a ``mean``
                reduction, say -- or if a ragged filter is applied to a flat
                column, whose rows it has no per-element shape for.
        """
        #
        columns = tuple(self.compile(column) for column in expr.column)
        _SelectEvaluator.validate_query(expr, columns, self.axis)
        #
        if expr.where is None and not columns:
            expr = Select(column=(Column(),))
            columns = tuple(self.compile(column) for column in expr.column)
            return _SelectEvaluator.project(expr.column, columns, self.axis)
        #
        if expr.where is None:
            return _SelectEvaluator.project(expr.column, columns, self.axis)
        #
        mask = self.compile(expr.where)
        _SelectEvaluator.validate_query(expr, columns, self.axis, mask)
        if not columns:
            return mask
        #
        projected = _SelectEvaluator.project(expr.column, columns, self.axis)
        return projected.replace(fn=lambda data: projected(data)[mask(data)])


class AnnDataEngine(QueryEngine[AnnData, _AnnDataExpr]):
    """Executes query plans against one :class:`~anndata.AnnData` table.

    Owns an :class:`~.AnnDataCompiler` for lowering and the table for execution
    -- the split a SQL backend makes between statement compilation and the
    connection that runs statements. :meth:`compile` and :meth:`execute` are
    the general-purpose entry points; :meth:`select_masks` and
    :meth:`select_data` implement the :class:`~.QueryEngine` seam the front end
    is written against.

    Args:
        data: The table queries run against, also used to resolve columns at
            compile time.
        axis: The axis queries join on.
    """

    def __init__(self, data: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS) -> None:
        self.data = data
        self.axis = axis
        self._compiler = AnnDataCompiler(data, axis=axis)

    def _as_select(self, expr: Expr) -> Select:
        """Extract the select expression from a general expression."""
        return expr if isinstance(expr, Select) else Select.model_validate(expr)

    def on_sampleid(self, expr: Expr, sampleid: str | None = None) -> Select:
        """Return ``expr`` constrained to ``sampleid``, when that is wanted.

        Returns the query untouched unless a ``sampleid`` was given, the table
        carries it, and the query does not already constrain the sample key. A
        table with no sample column at all reads as not carrying it.

        When it does apply, the result is a copy whose ``where`` is the
        incoming filter AND-joined with a comparison on the table's sample key.
        :meth:`~.Query.masks_from_query` is the caller this is written for; it
        reads the filter off the returned selection.
        """
        selectable = self._as_select(expr)
        sample_key = get_sidus_keys(self.data)[2]
        constrained = any(column.field == sample_key for column in selectable.iter_clauses())
        carried = get_sampleid(self.data) or ()
        if sampleid is None or constrained or sampleid not in carried:
            return selectable
        sample_filter = Where(column=sample_key, value=sampleid)
        filters = (
            sample_filter if selectable.where is None else selectable.where & sample_filter
        )
        return selectable.model_copy(update={"where": filters})

    def select_masks(self, expr: Expr) -> pd.Series | ak.Array | np.ndarray | None:
        """Compile and execute the where mask clauses of a select expression."""
        selectable = self._as_select(expr)
        if selectable.where is None:
            return None
        column = tuple(self.compile(column) for column in selectable.column)
        #
        mask = self.compile(selectable.where)
        _SelectEvaluator.validate_query(selectable, column, self.axis, mask)
        return mask(self.data)

    def select_data(
        self, expr: Expr, mask: np.ndarray | pd.Series | ak.Array | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the data ``plan`` projects, restricted by the masks.

        Args:
            expr: The selection to evaluate. With nothing projected this falls
                back to the primary matrix, which is what a caller asking only
                for a layer expects.
            mask: A mask aligned to the join axis restricting the selection.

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
        compiled = self.compile(self._as_select(expr))
        values = compiled(self.data)
        #
        spans_both_axes = compiled is None or (
            compiled.axis is None and not compiled.is_awkfield
        )
        if mask is None:
            return values
        # this separate mask logic is a hold over from the old implementation which
        # used a data mask and a selection mask. Might get rid of this soon since
        # the logic is now encapsulated in the selection itself. Pending final
        # join with the shapes and points queries.
        #
        # Do not add additional tests the input physical masks separately unless explicitly
        # requested or verified with the development team. Use a where clause or a conditioned
        # column clause instead and let the query engine handle the filtering.
        #
        selector = np.asarray(mask)
        #
        if spans_both_axes and np.ndim(values) > 1:
            return values[selector] if self.axis == AnnDataCONST.OBS else values[:, selector]
        return values[selector]

    def compile(self, expr: Expr) -> _AnnDataExpr:
        """Lower ``expr`` against this engine's table into a reusable artifact.

        The artifact resolves columns against this table's schema and can then
        be executed against any table sharing it.
        """
        return self._compiler.compile(expr)

    def execute(
        self, expr: Expr | _AnnDataExpr, data: AnnData | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Compile ``expr`` and run it against ``data``, defaulting to this table."""
        compiled = self._compiler.compile(expr) if isinstance(expr, Expr) else expr
        return compiled(self.data if data is None else data)
