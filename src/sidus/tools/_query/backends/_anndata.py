"""The AnnData backend: resolves and evaluates the query IR against AnnData.

Everything that knows about AnnData's storage layout lives here, so the IR in
:mod:`sidus.tools._query._expr` stays neutral.

Columns are resolved against a *schema* when the plan is compiled, and the resulting
:class:`~.CompiledExpr` is executed against data afterwards. Resolution is what determines
a column's axis and whether it is ragged, so it cannot be deferred to execution without
losing the compile-time checks that make ragged combination safe.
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
from anndata import AnnData, settings
from anndata import acc as ad
from scipy.sparse import csr_matrix, issparse
from spatialdata.models import TableModel

from sidus.logging.exceptions import (
    CompileError,
    CompileLookUpError,
    InvalidDtypeError,
    QueryMaskShapeError,
)
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools._query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools._query._expr import Agg, Alias, Column, Expr, Logical, Select, Where
from sidus.tools._query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools._query._utils import walk_filtered
from sidus.tools._query.backends._base import QueryEngine
from sidus.utils._tables import (
    _check_awkward_compatibility,
    _get_awkward_field_from_iter,
    _verify_table_key,
    get_sampleid,
    get_sidus_keys,
    is_table_dtype,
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

    Two fields gate the lookup before it happens, and both must pass, first ``element_id``
    against the column's ``table_name``, and the table's :term:`datatype_key`
    (``get_sidus_keys(table)[0]``) against the column's ``dtype``. Each gate is satisfied
    when either side is unset or the two match, so a column carrying neither field resolves
    against any table. A gate that fails means the column addresses a different table.

    Args:
        column: The column to resolve.
        table: Table to search for the column's ``field``.
        element_id: Table element key evaluated, matched to the column's ``table_name``.
        strict: Raise or return ``None`` if the table does not match the keys.

    Returns:
        Resolved table value location (e.g., ``A.obs``, ``A.var``) or ``None`` when the
        column does not apply to the table.

    Raises:
        CompileError: If ``strict`` and either fails, names the ``column``, ``table``,
            ``table_name`` and ``dtype`` that were asked for.
    """
    if (
        None in (element_id, column.table_name) or element_id == column.table_name
    ) and is_table_dtype(table, column.dtype):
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
    """Is the resolved key addressing a ragged ``obsm`` field.

    Defined as being an obsm field with a ``':'`` in the field name.

    Args:
        column_key: The column to get the ragged status for.
        table_key: The table key to check against.

    Returns:
        ``True`` if the column has a ragged specification, ``False`` otherwise.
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
        index: The position along the column's axis, or ``None`` when ragged, a layer
            expression, or aligned to the query axis.
        is_ragged: Whether the column is a ragged obsm field.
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

        Ensures a key resolves to the table and the correct axis before returning. Errors
        raised are described in the calling :meth:`~._AnnDataExpr.from_table` docstring.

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
            query_axis: The axis the result aligns to, which determines the output shape of
                the query. See :class:`~.CompiledExpr` for details on axes resolution.

        Returns:
            A resolved instance with keys defined and an identity ``fn`` for
            the caller to replace with the read.

        Raises:
            NotImplementedError: If the column resolves to ``obsp`` or ``varp``. Pairwise matrices
                over one axis which could be implemented in the future.
            CompileError: Multiple conditions raise. If the key is missing from the axis or
                returns a duplicate index for lookup (two row in the id column have the key);
                the key is a metadata column on its axis, but the query axis is the other;
                the key is an index value on its axis and the query is on the same axis.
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
            if table_key in (ad.A.obs, ad.A.var):
                column_key = cls._metadata_key(table, table_key, column_key, query_axis)
            elif not is_ragged:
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

    @staticmethod
    def _metadata_key(
        table: AnnData,
        table_key: ad.MetaAcc,
        column_key: str,
        query_axis: Literal["obs", "var"],
    ) -> ad.AdRef:
        """Address a column of the ``obs`` or ``var`` frame, or its index by name.

        A column wins over an index of the same name; an unnamed index cannot be addressed.

        Raises:
            CompileLookUpError: If the field is neither a column nor the index name.
        """
        frame = table[table_key]
        if column_key in frame:
            return table_key[column_key]
        if column_key == frame.index.name:
            return table_key.index
        raise CompileLookUpError(column_key, table_key, query_axis, table_key.dim)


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
        column_key: str | ad.AdRef,
        axis: Literal["obs", "var"],
        index: int | None,
        *,
        is_ragged: bool = False,
    ) -> pd.api.extensions.ExtensionArray | np.ndarray | ak.Array:
        """Return the data this selector's expression addresses in ``table``.

        Args:
            table: The table to read from.
            column_key: The resolved location to read, or the ragged field name.
            axis: The axis to read from.
            index: The index of the row or column to read.
            is_ragged: Whether the data is ragged.

        Returns:
            The uncopied values selected returned as a pandas extension array for
            metadata, a ``pd.Series`` named by the index for an axis index addressed by
            name, an array for a matrix read, or an ``ak.Array`` for a ragged obsm field.
        """
        if is_ragged:
            return _get_awkward_field_from_iter(column_key, table=table)
        if column_key in (ad.A.obs.index, ad.A.var.index):
            return pd.Series(table[column_key.acc].index)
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
            The first non-``None`` key, or None when no operand carries one.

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
            The reduced result as a numpy array with one value per row for a ragged operand,
            an array along ``query_axis`` for an unaligned mask, and a scalar for an operand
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

    REFUSE_GROUPBY: ClassVar[str] = (
        "'groupby' expressions are not yet supported (grouping on %s). "
        "Reduce with an aggregation instead, or group the projected data beforehand."
    )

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
        raise NotImplementedError(_SelectEvaluator.REFUSE_GROUPBY % fields)

    @staticmethod
    def validate_mask_query(
        plan: Select,
        columns: tuple[_AnnDataExpr, ...],
        mask: _AnnDataExpr,
        *,
        applying: bool = False,
    ) -> None:
        """Raise if the plan's filter cannot serve its use.

        Args:
            plan: The selection being compiled or executed.
            columns: A tuple of compiled columns.
            mask: The mask expression.
            applying: Whether the mask is being applied to ``columns``. A mask standing
                alone only has to be a mask; its shape matters once it is applied to a
                column that does not share it.

        Raises:
            CompileError: If ``mask`` is not a boolean mask
                (:attr:`~.CompileError.NOT_A_MASK`); or, when ``applying``, if it is
                ragged while a projected column is flat
                (:attr:`~.CompileError.RAGGED_FILTER`), or spans both axes while a
                projected column does not (:attr:`~.CompileError.SPANNING_FILTER`).
        """
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, (plan.where.kind, mask.return_type))
        if not applying:
            return
        #
        spanning = mask.axis is None and not mask.is_ragged
        for node, column in zip(plan.column, columns, strict=True):
            name = getattr(node, QueryCONST.FIELD, None) or node.kind
            if spanning and (column.axis is not None or column.is_ragged):
                raise CompileError(CompileError.SPANNING_FILTER, (name,))
            if mask.is_ragged and not column.is_ragged:
                raise CompileError(
                    CompileError.RAGGED_FILTER, (name, mask.column_key, mask.axis)
                )

    @staticmethod
    def _project_single_column(column: _AnnDataExpr) -> _AnnDataExpr:
        """Return a single column as its own projection, named when it carries an alias."""
        if column.is_ragged or column.label is None:
            return column
        return replace(column, fn=lambda data: pd.Series(column(data), name=column.name))

    @staticmethod
    def project(columns: tuple[_AnnDataExpr, ...]) -> _AnnDataExpr:
        """Return one artifact producing the whole projection.

        A single column is returned as the bare read, wrapped in a ``pd.Series`` named by
        its alias when it carries one. Several columns are compiled to one
        ``(n_entities, n_fields)`` frame built at execution time -- a frame because
        projections routinely mix dtypes, with an explicit one-row index when every column
        reduces to a scalar. Frame columns are named by precedence: alias column, then
        ``field``, then ``column_key``. Nothing labels the rows; a relation is aligned by
        the keys it projects.
        """
        if len(columns) == 1:
            return _SelectEvaluator._project_single_column(columns[0])
        names = [column.name for column in columns]

        def _frame(data: AnnData) -> pd.DataFrame:
            read = {at: column(data) for at, column in enumerate(columns)}
            frame = pd.DataFrame(
                read, index=[0] if all(np.ndim(v) == 0 for v in read.values()) else None
            )
            frame.columns = names
            return frame

        return _AnnDataExpr(fn=_frame, axis=next((c.axis for c in columns if c.axis), None))

    @staticmethod
    def restrict(data: AnnData, mask: _AnnDataExpr, axis: Literal["obs", "var"]) -> AnnData:
        """Return ``data`` subset along ``axis`` to the rows ``mask`` keeps.

        The subset is a view built with anndata's unused-category removal switched off, so
        a categorical read from it keeps every category of the source.
        """
        kept = np.asarray(mask(data), dtype=bool)
        with settings.override(remove_unused_categories=False):
            return data[kept] if axis == AnnDataCONST.OBS else data[:, kept]


class AnnDataCompiler(BaseQueryCompiler[_AnnDataExpr]):
    """Lowers the query IR into callables over an :class:`~anndata.AnnData`.

    Columns are compiled with ``table``. That determines a node's axis and raggedness. The
    compiled objects are reusable with schema's sharing the sharing schema.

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
        args, is_ragged = (ad_expr.column_key, ad_expr.axis, ad_expr.index), ad_expr.is_ragged
        return replace(
            ad_expr,
            fn=lambda data: _AnnDataSelector.data_from_table(data, *args, is_ragged=is_ragged),
        )

    def compile_alias(self, expr: Alias) -> _AnnDataExpr:
        """Compile the aliased expression, keeping the output name on the artifact."""
        return replace(self.compile(expr.expression), label=expr.label)

    def compile_where(self, expr: Where) -> _AnnDataExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op."""
        column = self.compile(expr.column)
        op, value, is_noop = expr.operator, expr.value, expr.is_noop()
        right = self.compile(value) if isinstance(value, Expr) else value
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
            is_ragged=column.is_ragged
            or (right.is_ragged if isinstance(right, _AnnDataExpr) else False),
        )

    def compile_logical(self, expr: Logical) -> _AnnDataExpr:
        """Combine predicates, broadcasting flat operands into ragged ones.

        Raises:
            CompileError: If operands resolve on different axes, or are incompatible
                ragged arrays.
        """
        operands = tuple(self.compile(operand) for operand in expr.operands)
        axes, column_key = _LogicalEvaluator.get_keys(operands)
        op = expr.operator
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

        Three cases axes distinguish the shapes, one of ragged, unaligned, or flat.
        Ragged shapes collapse the ragged dimension. The explicit ragged-to-flat boundary.
        Unaligned (``axis=None``, a 2-D repr) collapse the *other* axis, leaving one value
        per entity on this compiler's join axis. Finally, flat; an already one value per
        entity, so reduce to a scalar. ``ANY``/``ALL`` keep the result usable as a filter;
        ``MEAN`` sets it ``"computed"``, which :meth:`~.AnnDataCompiler.compile_select`
        refuses as a mask.

        A flat or 2-D reduction clears operand ``instance_key``; a ragged reduction stays
        row-aligned, so it keeps it.

        Raises:
            CompileError: If the aggregation operator has no reducer.
        """
        subexpr = self.compile(expr.column)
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

    def compile_clauses(
        self, expr: Select, *, applying: bool = False
    ) -> tuple[tuple[_AnnDataExpr, ...], _AnnDataExpr | None]:
        """Compile a plan's projections and filter together, validated for their use.

        The one place a plan's clauses are lowered, so the select lowering and the
        engine's mask and table selections cannot drift. ``applying`` says the filter
        will be applied to the projections; standing alone it only has to be a mask. The
        compiled filter is ``None`` when the plan has no filter.

        Raises:
            NotImplementedError: If the plan groups; see
                :meth:`~._SelectEvaluator.refuse_groupby`.
            CompileError: If the filter cannot serve its use; see
                :meth:`~._SelectEvaluator.validate_mask_query`.
        """
        _SelectEvaluator.refuse_groupby(expr)
        columns = tuple(self.compile(column) for column in expr.column)
        if expr.where is None:
            return columns, None
        #
        mask = self.compile(expr.where)
        _SelectEvaluator.validate_mask_query(expr, columns, mask, applying=applying)
        return columns, mask

    def compile_select(self, expr: Select) -> _AnnDataExpr:
        """Project columns, restricted by the filter when one is present.

        A plan projecting nothing projects the primary matrix. A flat filter restricts the
        relation along the query axis before the projection reads it, a filter spanning
        both axes masks a two-dimensional projection in place, and a ragged filter
        selects within a ragged projection. The clauses are compiled through
        :meth:`~.AnnDataCompiler.compile_clauses`, which raises for a plan this backend
        cannot apply.
        """
        if not expr.column:
            expr = expr.model_copy(update={"column": (Column(),)})
        columns, mask = self.compile_clauses(expr, applying=True)
        projected = _SelectEvaluator.project(columns)
        #
        if mask is None:
            return projected
        if mask.is_ragged:
            return replace(projected, fn=lambda data: projected(data)[mask(data)])
        if mask.axis is None:
            return replace(
                projected,
                fn=lambda data: np.ma.masked_array(
                    projected(data), mask=~np.asarray(mask(data), dtype=bool)
                ),
            )
        axis = self.axis
        return replace(
            projected,
            fn=lambda data: projected(_SelectEvaluator.restrict(data, mask, axis)),
        )


class AnnDataEngine(QueryEngine[AnnData, _AnnDataExpr]):
    """Executes query plans against one :class:`~anndata.AnnData` table.

    Owns an :class:`~.AnnDataCompiler` for lowering and the table for execution.
    :meth:`compile` and :meth:`execute` are the entry points; :meth:`select_masks`
    and :meth:`select_data` implement the :class:`~.QueryEngine` seam the front end is
    written against, :meth:`select_table` returns the subset table beside them, and
    :meth:`on_sampleid` and :meth:`on_region` restrict a query to the element's sample
    and region before it runs.

    Args:
        data: The table queries run against, needed to resolve columns at compile time.
        axis: The axis queries join on.
    """

    def __init__(self, data: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS) -> None:
        self.data = data
        self.axis = axis
        self._compiler = AnnDataCompiler(data, axis=axis)

    def _as_select(self, expr: Expr) -> Select:
        """Extract the select expression from a general expression.

        A plan carrying a relational join is refused here, so every selection form and
        the ``on_sampleid`` and ``on_region`` restrictions, which read the plan's clauses
        rather than lowering the whole tree, never run one.
        """
        selectable = expr if isinstance(expr, Select) else Select.model_validate(expr)
        self._compiler.refuse_join(selectable)
        return selectable

    def _append_filter(
        self, selectable: Select, column: str, value: str, possible_values: list[str]
    ) -> Select:
        """Return a new select expression with ``filter_`` added to ``expr.where``.

        Args:
            selectable: The select expression to add the filter to.
            column: The column to filter on.
            value: The value to filter for.
            possible_values: The values the column may take, used to skip a filter
                when ``value`` is not among them.

        Returns:
            A new select expression with the filter added.
        """
        if value is None or column is None or value not in possible_values:
            return selectable
        if selectable.where is not None and any(
            col.field == column for col in walk_filtered(selectable.where, Column)
        ):
            return selectable
        _filter = Where(column=column, value=value)
        filters = _filter if selectable.where is None else selectable.where & _filter
        return selectable.model_copy(update={"where": filters})

    def on_sampleid(self, expr: Expr, sampleid: str | None = None) -> Select:
        """Return ``expr`` constrained to ``sampleid``, when that is wanted.

        If a sampleid was passed along with the query to execute, then it is
        added as a where clause filter to the query's existing filter. The query is
        returned unchanged when no sample is given, the table does not carry it, or the
        query already constrains the sample column.
        """
        selectable = self._as_select(expr)
        if self.axis == AnnDataCONST.VAR:
            return selectable
        sample_key = get_sidus_keys(self.data)[2]
        #
        return self._append_filter(
            selectable, sample_key, sampleid, _as_list(get_sampleid(self.data))
        )

    def on_region(self, expr: Expr, region: str | None = None) -> Select:
        """Return ``expr`` constrained to the element ``region``, when the table annotates it.

        The restriction is a filter on the table's declared region key equal to
        ``region``, read live from the table's spatialdata attrs and anded onto the
        query's existing filter. The query is returned unchanged when the table declares
        no region key, when ``region`` is not among its declared regions, or when the
        query already filters the region column, whichever region that filter names.
        """
        selectable = self._as_select(expr)
        attrs = self.data.uns.get(TableModel.ATTRS_KEY) or {}
        region_key = attrs.get(TableModel.REGION_KEY_KEY)
        #
        return self._append_filter(
            selectable, region_key, region, _as_list(attrs.get(TableModel.REGION_KEY))
        )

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

    def select_masks(self, expr: Expr) -> pd.Series | ak.Array | np.ndarray | None:
        """Return the filter's mask in the shape it was read in, or ``None`` without one.

        The mask stands alone, so it may be ragged or span both axes whatever the plan
        projects; only applying it to a projection constrains its shape.
        """
        _, mask = self._compiler.compile_clauses(self._as_select(expr))
        return None if mask is None else mask(self.data)

    def select_data(self, expr: Expr) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the data ``plan`` projects, restricted by the masks.

        Args:
            expr: The selection to evaluate. If nothing is projected the query falls
                back to the primary data matrix.

        Returns:
            The projected values. One projection returns whatever it read; a pandas
            extension array for metadata, a ``pd.Series`` named by the index for an axis
            index addressed by name, an array for a matrix column, an ``ak.Array`` for a
            ragged field. Several return a ``(n_entities, n_fields)`` frame, so they sit
            side by side rather than stacking.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``, raised
                while compiling ``expr``.
        """
        return self.compile(self._as_select(expr))(self.data)

    def select_table(self, expr: Expr) -> AnnData:
        """Return a copy of the table restricted to the rows and fields ``expr`` selects.

        Rows on the engine's axis are kept by the filter's mask, or all kept without a
        filter. Each projected column is compiled to learn where it resolves: a feature
        indexed along ``var`` narrows ``var_names`` and a column of the ``obs`` frame
        narrows ``obs``. An axis no projected field resolves on keeps all of its fields,
        so a plan with no filter and no projection copies the whole table. The region,
        instance, and sampleid key columns are always kept, and the copy carries ``uns``
        unchanged.

        Raises:
            QueryMaskShapeError: If the filter's mask is ragged or spans both axes, so it
                holds no single boolean per row.
        """
        selectable = self._as_select(expr)
        _, mask_expr = self._compiler.compile_clauses(selectable)
        subset = self.data
        if mask_expr is not None:
            mask = mask_expr(self.data)
            if mask.ndim != 1:
                form = "ragged" if isinstance(mask, ak.Array) else f"{mask.ndim}-D"
                raise QueryMaskShapeError(self.axis, form)
            mask = np.asarray(mask, dtype=bool)
            subset = subset[mask] if self.axis == AnnDataCONST.OBS else subset[:, mask]
        #
        compiled = [
            self.compile(column)
            for node in selectable.column
            for column in walk_filtered(node, Column)
        ]
        var_names = {
            self.data.var_names[artifact.index]
            for artifact in compiled
            if artifact.axis == AnnDataCONST.VAR and artifact.index is not None
        }
        obs_columns = {
            artifact.column_key.idx
            for artifact in compiled
            if artifact.table_key == ad.A.obs and artifact.index is None
        }
        #
        if var_names:
            subset = subset[:, subset.var_names.isin(var_names)]
        subset = subset.copy()
        if obs_columns:
            attrs = subset.uns.get(TableModel.ATTRS_KEY) or {}
            keys = {
                attrs.get(TableModel.REGION_KEY_KEY),
                attrs.get(TableModel.INSTANCE_KEY),
                get_sidus_keys(subset)[2],
            }
            subset.obs = subset.obs.loc[:, subset.obs.columns.isin(obs_columns | keys)]
        return subset
