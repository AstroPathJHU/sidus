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
from dataclasses import dataclass, replace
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

from sidus.logging.exceptions import CompileError, CompileLookUpError, InvalidDtypeError
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools.query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools.query._expr import Agg, Alias, Column, Expr, Join, Select, Where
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

    Two column fields gate the lookup before it happens, and both must pass:
    ``element_id`` against the column's ``table_name``, and the table's
    :term:`datatype_key` (``get_sidus_keys(table)[0]``) against the column's
    ``dtype``. Each gate is satisfied when either side is unset or the two
    match, so a column carrying neither field resolves against any table.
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
        raise InvalidDtypeError(
            column.column_key, column.table_key, column.table_name, column.dtype
        )
    return None


def _is_ragged(
    column_key: str | None = None,
    table_key: (
        str
        | ad.MetaAcc
        | ad.MultiMapAcc
        | ad.GraphMapAcc
        | ad.LayerAcc
        | ad.LayerMapAcc
        | None
    ) = None,
) -> bool:
    """Check if the the expression for a ragged field.

    This is defined as being an obsm field, having a ``':'`` in the field
    name.

    Args:
        column_key: The column to get the ragged status for.
        table_key: The table key to check against.

    Returns:
        True if the column has a ragged specification, False otherwise.
    """
    return (
        column_key is not None
        and AnnDataCONST.AWKWARD_ARRAY_ID_SEP in column_key
        and table_key in (None, ad.A.obsm, AnnDataCONST.OBSM)
    )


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
    is_ragged: bool = False

    @classmethod
    def _get_valid_axis_index(
        cls,
        table: AnnData,
        expr: Column,
        table_key: str,
        query_axis: Literal["obs", "var"],
        axis: Literal["obs", "var"],
    ) -> tuple[int | None, ad.LayerMapAcc]:
        """Get the axis index when the column is resolved through ``id_column``.

        Performs additional validation to check if the key is resolved to the table
        and the correct axis before returning. Errors raised are described in the
        calling :meth:`~._AnnDataExpr.from_table` docstring.

        Returns:
            A tuple of the resolved index and table key.
        """
        lookup = table_key[None] if expr.id_column is None else table_key[expr.id_column]
        ids = pd.Index(table[lookup])
        #
        if expr.field not in ids or not ids.is_unique:
            field = expr.field in table[lookup]
            raise CompileLookUpError(
                expr.field, table_key, query_axis, axis, is_unique=ids.is_unique, exists=field
            )
        #
        index = int(ids.get_indexer(_as_list(expr.field, allow_none=True))[0])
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
                shape of the query. See :class:`~.CompiledExpr` for details on how
                the axes affect the data resolution.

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
        is_ragged = _is_ragged(column_key, table_key)
        #
        if table_key in (ad.A.layers, ad.A.varm, ad.A.obsm) or axis == query_axis:
            if table_key in (ad.A.obs, ad.A.var) and column_key not in table[table_key]:
                raise CompileLookUpError(column_key, table_key, query_axis, axis)
            if not is_ragged:
                column_key = table_key[column_key]
            index = None
        else:
            index, column_key = cls._get_valid_axis_index(
                table, expr, table_key, query_axis, axis
            )
        #
        return cls(
            fn=lambda x: x,
            table_key=table_key,
            column_key=column_key,
            axis=axis,
            query_axis=query_axis,
            index=index,
            instance_key=expr.instance_key,
            field=expr.field,
            is_ragged=is_ragged,
        )

    @property
    def table_access_keys(
        self,
    ) -> tuple[ad.MetaAcc | ad.LayerAcc | ad.GraphAcc, Literal["obs", "var"], int | None]:
        """Return the keys needed to access the table data."""
        return (self.column_key, self.axis, self.index)


class _AnnDataSelector:
    """Reads the data a column addresses. Applies no filtering."""

    N_AXES: ClassVar[int] = 2
    """A table spans two axes, so a read is at most two-dimensional."""

    @staticmethod
    def _to_dense(
        _x: np.ndarray | np.ma.MaskedArray | csr_matrix | da.Array,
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
            return np.ma.asanyarray(_x)  # keeps both the mask and the buffer
        if isinstance(_x, np.ndarray):
            return np.asarray(_x)  # strips ArrayView; shares the buffer
        if issparse(_x):
            return np.asarray(_x.toarray())
        return _x

    @staticmethod
    def data_from_table(
        table: AnnData,
        column_key: str,
        axis: Literal["obs", "var"],
        index: int | None,
        *,
        is_ragged: bool = False,
    ) -> pd.api.extensions.ExtensionArray | np.ndarray | ak.Array:
        """Return the data this selector's expression addresses in ``table``.

        Args:
            table: The table to read from.
            column_key: The key of the column to read.
            axis: The axis to read from.
            index: The index of the row or column to read.
            is_ragged: Whether the data is ragged.

        Returns:
            The values, not copied: a pandas extension array for metadata, an
            array for a matrix read, or an ``ak.Array`` for a ragged obsm field.
        """
        if is_ragged:
            return _get_awkward_field_from_iter(column_key, table=table)
        if index is None:
            return _AnnDataSelector._to_dense(table[column_key])
        out = (
            _AnnDataSelector._to_dense(table[column_key][index])
            if axis == AnnDataCONST.OBS
            else _AnnDataSelector._to_dense(table[column_key][:, index])
        )
        return np.ravel(out) if out.ndim >= 1 and min(out.shape) == 1 else out


class _OperatorEvaluator:
    """Applies a comparison operator to selected data.

    Dispatch is by container type: pandas, awkward, and numpy.
    """

    NUMPY_OPERATORS: ClassVar[
        dict[Operator, Callable[[np.ndarray | ak.Array, Any], np.ndarray | ak.Array]]
    ] = {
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

    PANDAS_OPERATORS: ClassVar[
        dict[
            Operator,
            Callable[
                [pd.api.extensions.ExtensionArray | pd.Categorical, Any],
                pd.api.extensions.ExtensionArray | np.ndarray,
            ],
        ]
    ] = {
        Operator.EQ: operator.eq,
        Operator.NE: operator.ne,
        Operator.GT: operator.gt,
        Operator.LT: operator.lt,
        Operator.GE: operator.ge,
        Operator.LE: operator.le,
        Operator.BITWISE_AND: np.bitwise_and,
        Operator.BITWISE_OR: np.bitwise_or,
        Operator.IN: lambda x, y: x.isin(y),
        Operator.NOT_IN: lambda x, y: ~x.isin(y),
        Operator.BETWEEN: NUMPY_OPERATORS[Operator.BETWEEN],
    }
    """Element-wise callables for pandas containers.

    ``BETWEEN`` reuses the numpy implementation.
    """

    @staticmethod
    def _eval_numpy(array: np.ndarray, op: Operator, value: Any) -> np.ndarray:
        """Apply the operator with NumPy semantics."""
        if op in (Operator.BITWISE_OR, Operator.BITWISE_AND):
            return np.not_equal(_OperatorEvaluator.NUMPY_OPERATORS[op](array, value), 0)
        return _OperatorEvaluator.NUMPY_OPERATORS[op](array, value)

    @staticmethod
    def _eval_pandas(
        array: pd.api.extensions.ExtensionArray, op: Operator, value: Any
    ) -> np.ndarray:
        """Apply the operator with Pandas semantics."""
        result = _OperatorEvaluator.PANDAS_OPERATORS[op](array, value)
        if op in (Operator.BITWISE_OR, Operator.BITWISE_AND):
            result = np.not_equal(result, 0, dtype=bool)
        if isinstance(result, np.ndarray):
            return np.asarray(result, dtype=bool)
        return result.to_numpy(dtype=bool, na_value=False)

    @staticmethod
    def _awk_is_in(values: ak.Array, value: list[str | Number]) -> ak.Array:
        """Apply an ``in`` filter to a ragged array.

        The strategy comes from the first filter value's type: strings go
        through ``ak.str.is_in``, numbers through numpy when every row has the
        same length, and anything else builds the mask by OR-ing element-wise
        equality against each filter value.
        """
        if isinstance(value[0], str):
            # pylint: disable=no-member, invalid-unary-operand-type
            return ak.mask(ak.str.is_in(values, value), ~ak.is_none(values, axis=1))
        # A regular array can go through numpy directly.
        if isinstance(value[0], Number) and len(np.unique_values(ak.num(values))) == 1:
            return ak.from_regular(np.isin(values, value))
        mask = ak.zeros_like(values, dtype=bool)
        for val in value:
            mask = mask | (values == val)
        return mask

    @staticmethod
    def _eval_awkward(array: ak.Array, op: Operator, value: Any) -> ak.Array:
        """Apply the operator to a ragged array, returns an option array."""
        if op == Operator.IN:
            return _OperatorEvaluator._awk_is_in(array, value)
        if op == Operator.NOT_IN:
            return ~_OperatorEvaluator._awk_is_in(array, value)
        return _OperatorEvaluator._eval_numpy(array, op, value)

    @staticmethod
    def _all_true(data: Any) -> Any:
        """Return an all-True mask shaped like ``data``."""
        if isinstance(data, ak.Array):
            return ak.ones_like(data, dtype=bool)
        return np.ones(np.shape(data), dtype=bool)

    @staticmethod
    def evaluate(
        data: Any, op: Operator, value: Any, *, is_noop: bool
    ) -> np.ndarray | ak.Array:
        """Apply ``operator`` to ``data``, based on the container type, returning a mask."""
        if is_noop:
            return _OperatorEvaluator._all_true(data)
        if isinstance(data, pd.api.extensions.ExtensionArray):
            return _OperatorEvaluator._eval_pandas(data, op, value)
        if isinstance(data, ak.Array):
            return _OperatorEvaluator._eval_awkward(data, op, value)
        return _OperatorEvaluator._eval_numpy(data, op, value)

    @staticmethod
    def _check_pair(
        left: ak.Array | np.ndarray,
        left_type: type,
        right: ak.Array | np.ndarray,
        right_type: type,
    ) -> bool:
        """Return whether the two evaluated outputs can broadcast together."""
        if left_type is np.ndarray and right_type is np.ndarray:
            return (
                (np.isscalar(left) or left.ndim == 0)
                or (np.isscalar(right) or right.ndim == 0)
                or np.shape(left) == np.shape(right)
            )
        #
        if left_type is ak.Array and right_type is ak.Array:
            return _check_awkward_compatibility([left, right])
        #
        ragged_side, flat = (left, right) if left_type is ak.Array else (right, left)
        return (np.ndim(flat) == 1 and len(flat) == len(ragged_side)) or (
            np.isscalar(flat) or flat.ndim == 0
        )

    @staticmethod
    def evaluate_pairwise(
        left: ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Categorical,
        op: Operator,
        right: ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Categorical,
    ) -> ak.Array | np.ndarray:
        """Compare two evaluated operands element-wise.

        Scalars broadcast; equal dense shapes compare directly; a flat vector
        broadcasts each row's value across a ragged array with the same outer
        length; two ragged layouts must be combinable. Missing ragged elements
        stay missing. The operator applies to the pair through the numpy table,
        so a scalar left side is never reversed.

        Raises:
            CompileError: If the outputs cannot broadcast together
                (:attr:`~.CompileError.INCOMPATIBLE_COMPARISON`).
        """
        (left, left_type), (right, right_type) = (
            (_op, ak.Array) if isinstance(_op, ak.Array) else (np.asarray(_op), np.ndarray)
            for _op in (left, right)
        )
        if _OperatorEvaluator._check_pair(left, left_type, right, right_type):
            return _OperatorEvaluator._eval_numpy(left, op, right)
        shapes = tuple(
            f"ragged[{len(d)}]" if isinstance(d, ak.Array) else f"shape {np.shape(d)}"
            for d in (left, right)
        )
        raise CompileError(CompileError.INCOMPATIBLE_COMPARISON, shapes)

    @classmethod
    def choose_evaluator(
        cls, column: _AnnDataExpr, op: Operator, value: Any, *, is_noop: bool
    ) -> Callable[
        [ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Categorical, Any],
        ak.Array | np.ndarray,
    ]:
        """Choose the appropriate evaluator for the given operands."""
        if isinstance(value, _AnnDataExpr):
            return lambda data: _OperatorEvaluator.evaluate_pairwise(
                column(data), op, value(data)
            )
        return lambda data: _OperatorEvaluator.evaluate(
            column(data), op, value, is_noop=is_noop
        )


class _LogicalEvaluator:
    """Evaluate logical expressions in the context of an AnnData object."""

    BINARY: ClassVar[dict[LogicalOperator, Callable[[bool, bool], bool]]] = {
        LogicalOperator.AND: operator.and_,
        LogicalOperator.OR: operator.or_,
    }

    @staticmethod
    def get_keys(
        operands: tuple[_AnnDataExpr, ...],
    ) -> tuple[Literal["obs", "var"] | None, str | None]:
        """Return the axis and the ragged key the operands resolve on.

        Returns:
            The axis shared by every aligned operand, or ``None`` when every
            operand is unaligned -- a layer or other two-dimensional read.
            The first none None key, or None if no such key exists.

        Raises:
            CompileError: If the operands resolve on more than one axis.
        """
        axes = {operand.axis for operand in operands if operand.axis is not None}
        if len(axes) > 1:
            raise CompileError(CompileError.MIXED_AXIS, tuple(sorted(axes)))
        fields = [operand.column_key for operand in operands if operand.column_key is not None]
        return next(iter(axes), None), next(iter(fields), None)

    @staticmethod
    def evaluate(data: Any, op: LogicalOperator, operands: tuple[_AnnDataExpr, ...]) -> Any:
        """Apply the operator to operands, dispatching on the container type.

        Raises:
            CompileError: If two or more operands are ragged with layouts that
                cannot be combined element-wise.
        """
        if op is LogicalOperator.NOT:
            return ~operands[0](data)
        #
        datas = [operand(data) for operand in operands]
        ragged = [d for d in datas if isinstance(d, ak.Array)]
        #
        if len(ragged) > 1 and not _check_awkward_compatibility(ragged):
            keys = [
                operand.column_key
                for operand, out in zip(operands, datas, strict=True)
                if isinstance(out, ak.Array)
            ]
            raise CompileError(CompileError.MIXED_SOURCE, tuple(keys[:2]))
        #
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
    def return_type(
        op: AggregateOperator, operand: _AnnDataExpr
    ) -> tuple[Literal["values", "computed", "scalar"], Literal["obs", "var"] | None]:
        """Return the type of result an aggregation produces, and its axis."""
        reduces_to_mask = op in (AggregateOperator.ANY, AggregateOperator.ALL)
        return_type = QueryCONST.VALUES if reduces_to_mask else QueryCONST.COMPUTED
        if operand.is_ragged:
            return return_type, operand.axis
        if operand.axis is None and operand.return_type == QueryCONST.VALUES:
            return return_type, operand.query_axis
        return QueryCONST.SCALAR, None

    @staticmethod
    def evaluate(
        data: Any,
        op: AggregateOperator,
        operand_axis: int | None,
        operand_return_type: Literal["values", "computed", "scalar"],
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> np.ndarray | np.ma.MaskedArray | np.generic:
        """Reduce ``data`` with ``op``, dispatching on the operand's alignment.

        Args:
            data: The operand's result.
            op: The reduction to apply.
            operand_axis: The axis the operand's data comes from, ``None`` for a 2D read.
            operand_return_type: How the operand's result may be used downstream.
            query_axis: The axis the result aligns to.

        Returns:
            The reduced result: a numpy array with one value per row for a ragged operand, an
            array along ``query_axis`` for an unaligned mask, and a scalar for an operand
            that is already flat.
        """
        if isinstance(data, ak.Array):
            out = _AggEvaluator.AWK_AGG[op](data, axis=1, mask_identity=True)
            return ak.to_numpy(ak.fill_none(out, value=False))
        if operand_axis is None and operand_return_type == QueryCONST.VALUES:
            over = 1 if query_axis == AnnDataCONST.OBS else 0
            return _AggEvaluator.NUMPY_AGG[op](data, axis=over)
        return _AggEvaluator.NUMPY_AGG[op](data)


class _SelectEvaluator:
    """Evaluate select expressions in the context of an AnnData object."""

    @staticmethod
    def refuse_groupby(plan: Select | None) -> None:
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
            f"'groupby' expressions are not yet supported (grouping on {fields}). "
            "Reduce with an aggregation instead, or group the projected data beforehand."
        )
        raise NotImplementedError(msg)

    @staticmethod
    def validate_mask_query(
        plan: Select,
        columns: tuple[_AnnDataExpr, ...],
        mask: _AnnDataExpr,
        *,
        applying: bool = False,
    ) -> None:
        """Raise if the plan is not executable against AnnData.

        Args:
            plan: The selection being compiled or executed.
            columns: A tuple of compiled columns.
            mask: The mask expression.
            applying: Whether the mask is being applied to ``columns``, rather
                than returned on its own. A mask that spans both table axes
                is only a problem once it is applied to a column that does not.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``.
            CompileError: If ``mask`` is not a boolean mask
                (:attr:`~.CompileError.NOT_A_MASK`); if it is ragged while a
                projected column is flat (:attr:`~.CompileError.RAGGED_FILTER`);
                or, when ``applying``, if it spans both axes while a projected
                column does not (:attr:`~.CompileError.SPANNING_FILTER`).
        """
        _SelectEvaluator.refuse_groupby(plan)
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, (plan.where.kind, mask.return_type))
        #
        for node, column in zip(plan.column, columns, strict=True):
            if (
                applying
                and mask.axis is None
                and not mask.is_ragged
                and (column.axis is not None or column.is_ragged)
            ):
                name = getattr(node, QueryCONST.FIELD, None) or node.kind
                raise CompileError(CompileError.SPANNING_FILTER, (name,))
            if not mask.is_ragged or column.is_ragged:
                continue
            name = getattr(node, QueryCONST.FIELD, None) or node.kind
            raise CompileError(CompileError.RAGGED_FILTER, (name, mask.column_key, mask.axis))

    @staticmethod
    def _instance_index(
        data: AnnData, keys: str | tuple[str, str] | None, query_axis: Literal["obs", "var"]
    ) -> pd.Index | pd.MultiIndex | None:
        """Label the projection by the key joining this table to its element."""
        if keys is None:
            return None
        df = data.obs if query_axis == AnnDataCONST.OBS else data.var
        if isinstance(keys, str):
            return pd.Index(df[keys], name=keys)
        return pd.MultiIndex.from_arrays([df[key] for key in keys], names=list(keys))

    @staticmethod
    def _project_single_column(
        column: _AnnDataExpr,
        keys: str | tuple[str, str] | None,
        query_axis: Literal["obs", "var"],
    ) -> _AnnDataExpr:
        """Return a single column as its own projection."""
        if column.is_ragged or (keys is None and column.label is None):
            return column
        return replace(
            column,
            fn=lambda data: pd.Series(
                column(data),
                index=_SelectEvaluator._instance_index(data, keys, query_axis),
                name=column.name,
            ),
        )

    @staticmethod
    def project(
        columns: tuple[_AnnDataExpr, ...], query_axis: Literal["obs", "var"]
    ) -> _AnnDataExpr:
        """Return one artifact producing the whole projection.

        A single column is returned as-is, unless it carries an alias or an ``instance_key``,
        in which case it is wrapped in a labeled ``pd.Series``. Several columns are compiled
        to one ``(n_entities, n_fields)`` frame built at execution time -- a frame because
        projections routinely mix dtypes, with an explicit one-row index when every column
        reduces to a scalar. Frame columns are named by precedence: alias column, then
        ``field``, then ``column_key``.

        An ``instance_key`` adds an index to the result by the join key it names.
        """
        column_keys = (
            column.instance_key for column in columns if column.instance_key is not None
        )
        keys = next(column_keys, None)
        #
        if len(columns) == 1:
            return _SelectEvaluator._project_single_column(columns[0], keys, query_axis)
        #
        names = [column.name for column in columns]

        def _frame(data: AnnData) -> pd.DataFrame:
            read = {at: column(data) for at, column in enumerate(columns)}
            frame = (
                pd.DataFrame(read, index=[0])
                if all(np.ndim(values) == 0 for values in read.values())
                else pd.DataFrame(read)
            )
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
        ad_expr = _AnnDataExpr.from_table(table=self.table, expr=expr, query_axis=self.axis)
        args, is_ragged = ad_expr.table_access_keys, ad_expr.is_ragged
        return replace(
            ad_expr,
            fn=lambda data: _AnnDataSelector.data_from_table(data, *args, is_ragged=is_ragged),
        )

    def compile_alias(self, expr: Alias) -> _AnnDataExpr:
        """Compile the aliased expression, keeping the output name on the artifact."""
        return replace(self.compile(expr.expression), label=expr.label)

    def compile_where(self, expr: Where) -> _AnnDataExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op.

        The comparison value may be a literal or a compiled expression.
        """
        column = self.compile(expr.column)
        op, value, is_noop = expr.operator, expr.value, expr.is_noop()
        right = self.compile(value) if isinstance(value, Expr) else value
        right_is_ragged = right.is_ragged if isinstance(right, _AnnDataExpr) else False
        right_is_scalar = (
            not isinstance(right, _AnnDataExpr) or right.return_type == QueryCONST.SCALAR
        )
        #
        return replace(
            column,
            fn=_OperatorEvaluator.choose_evaluator(column, op, right, is_noop=is_noop),
            return_type=(
                QueryCONST.SCALAR
                if right_is_scalar and column.return_type == QueryCONST.SCALAR
                else QueryCONST.VALUES
            ),
            is_ragged=column.is_ragged or right_is_ragged,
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
        axes, column_key = _LogicalEvaluator.get_keys(operands)
        #
        return _AnnDataExpr(
            fn=lambda data: _LogicalEvaluator.evaluate(data, op, operands=operands),
            column_key=column_key,
            axis=axes,
            return_type=(
                QueryCONST.SCALAR
                if all(_op.return_type == QueryCONST.SCALAR for _op in operands)
                else QueryCONST.VALUES
            ),
            query_axis=self.axis,
            is_ragged=any(_op.is_ragged for _op in operands),
        )

    def compile_agg(self, expr: Agg) -> _AnnDataExpr:
        """Reduce an expression by one dimension.

        Three cases, distinguished by what the operand is aligned to:

        - **ragged** -- collapse the ragged dimension. This is the explicit
          ragged-to-flat boundary.
        - **unaligned** (``axis=None``, a layer or other 2-D representation) --
          collapse the *other* axis, leaving one value per entity on this
          compiler's join axis.
        - **flat** -- already one value per entity, so reduce to a scalar.

        ``ANY``/``ALL`` keep the result usable as a filter; ``MEAN`` marks it
        ``"computed"``, which :meth:`~.AnnDataCompiler.compile_select` then
        refuses as a mask.

        A flat or 2-D reduction clears the operand's ``instance_key``; a ragged
        reduction stays row-aligned, so it keeps it.

        Raises:
            CompileError: If the aggregation operator has no reducer.
        """
        subexpr = self.compile(expr.column)
        #
        args = subexpr.axis, subexpr.return_type, subexpr.query_axis
        return_type, return_axis = _AggEvaluator.return_type(expr.operator, subexpr)
        op = expr.operator
        #
        return replace(
            subexpr,
            fn=lambda data: _AggEvaluator.evaluate(subexpr(data), op, *args),
            is_ragged=False,
            axis=return_axis,
            return_type=return_type,
            instance_key=subexpr.instance_key if subexpr.is_ragged else None,
        )

    def compile_select(self, expr: Select) -> _AnnDataExpr:
        """Project columns, applying the filter when one is present.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``. The IR
                accepts the clause but this backend has no reduction for it.
            CompileError: If the filter does not produce a mask -- a ``mean``
                reduction, say; if a ragged filter is applied to a flat
                column, whose rows it has no per-element shape for; or if a
                mask spanning both table axes is applied to a column that
                does not, which has no per-axis shape to index with it.
        """
        #
        columns = tuple(self.compile(column) for column in expr.column)
        _SelectEvaluator.refuse_groupby(expr)
        #
        if expr.where is None and not columns:
            expr = Select(column=(Column(),))
            columns = tuple(self.compile(column) for column in expr.column)
            return _SelectEvaluator.project(columns, self.axis)
        #
        if expr.where is None:
            return _SelectEvaluator.project(columns, self.axis)
        #
        mask = self.compile(expr.where)
        _SelectEvaluator.validate_mask_query(expr, columns, mask, applying=True)
        if not columns:
            return mask
        #
        projected = _SelectEvaluator.project(columns, self.axis)
        if mask.axis is None and not mask.is_ragged:
            return replace(
                projected,
                fn=lambda data: np.ma.masked_array(
                    projected(data), mask=~np.asarray(mask(data), dtype=bool)
                ),
            )
        return replace(projected, fn=lambda data: projected(data)[mask(data)])


class AnnDataEngine(QueryEngine[AnnData, _AnnDataExpr]):
    """Executes query plans against one :class:`~anndata.AnnData` table.

    Owns an :class:`~.AnnDataCompiler` for lowering and the table for execution
    -- the split a SQL backend makes between statement compilation and the
    connection that runs statements. :meth:`compile` and :meth:`execute` are
    the general-purpose entry points; :meth:`select_masks` and :meth:`select_data`
    implement the :class:`~.QueryEngine` seam the front end is written against.

    Args:
        data: The table queries run against, needed to resolve columns at compile time.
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

        If a sampleid was passed along with the query to execute, then it is
        added as a where clause filter to the query's existing filter.
        """
        selectable = self._as_select(expr)
        sample_key = get_sidus_keys(self.data)[2]
        constrained = any(
            column.field == sample_key for column in selectable.walk_filtered(Column)
        )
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
        _SelectEvaluator.validate_mask_query(selectable, column, mask)
        return mask(self.data)

    def select_data(
        self, expr: Expr, mask: np.ndarray | pd.Series | ak.Array | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the data ``plan`` projects, restricted by the masks.

        Args:
            expr: The selection to evaluate. If nothing is projected the query
                falls back to the primary data matrix.
            mask: A mask aligned to the join axis restricting the selection.
                Scheduled for removal once shapes/points joins route through
                the engine.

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
            compiled.axis is None and not compiled.is_ragged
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
