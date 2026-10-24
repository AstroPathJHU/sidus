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
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    Logical,
    Predicate,
    Select,
    Where,
)
from sidus.tools._query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools._query._utils import conjuncts, walk_filtered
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
        is_wide: Whether the column reads a dense multi-column ``obsm`` or ``varm`` store,
            whose ``column_key`` names the store.
        **kwargs: Passed to :class:`~.CompiledExpr`.
    """

    index: int | None = None
    is_ragged: bool = False
    is_wide: bool = False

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
            is_wide=table_key in (ad.A.obsm, ad.A.varm) and not is_ragged,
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


@dataclass(frozen=True)
class _KeptRows:
    """A table paired with the positions a flat filter keeps along the query axis.

    The select lowering hands it to a projection in place of the table. Only the leaf
    reads in :meth:`~._AnnDataSelector.data_from_table` consume ``positions``, so a
    filtered projection reads the kept rows of the fields it projects and nothing more.

    Args:
        table: The table the projection reads.
        positions: The increasing positions along the query axis the filter keeps.
    """

    table: AnnData
    positions: np.ndarray

    @classmethod
    def from_mask(cls, table: AnnData, mask: _AnnDataExpr) -> Self:
        """Pair ``table`` with the positions the flat ``mask``, read on all of it, keeps."""
        return cls(table, np.flatnonzero(np.asarray(mask(table), dtype=bool)))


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
        table: AnnData | _KeptRows,
        column_key: str | ad.AdRef,
        axis: Literal["obs", "var"] | None,
        index: int | None,
        *,
        is_ragged: bool = False,
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> pd.api.extensions.ExtensionArray | np.ndarray | ak.Array:
        """Return the data this selector's expression addresses in ``table``.

        Args:
            table: The table to read from, optionally paired with kept positions.
            column_key: The resolved location to read, or the ragged field name.
            axis: The axis the read is resolved on, ``None`` for a layer.
            index: The index of the row or column to read.
            is_ragged: Whether the data is ragged.
            query_axis: The axis kept positions index.

        Returns:
            The uncopied values selected returned as a pandas extension array for
            metadata, a ``pd.Series`` named by the index for an axis index addressed by
            name and keyed by the kept positions when there are any, an array for a matrix
            read, flat for a position-pinned feature, or an ``ak.Array`` for a ragged obsm
            field.
        """
        table, positions = (
            (table.table, table.positions) if isinstance(table, _KeptRows) else (table, None)
        )
        along = slice(None) if positions is None else positions
        if is_ragged:
            values = _get_awkward_field_from_iter(column_key, table=table)
            return values if positions is None or axis != query_axis else values[positions]
        if column_key in (ad.A.obs.index, ad.A.var.index):
            values = table[column_key.acc].index
            return pd.Series(
                values if positions is None else values[positions], index=positions
            )
        if index is None and positions is None:
            return _AnnDataSelector._to_dense(table[column_key])
        #
        values = table[column_key]
        dims = AnnDataCONST.AXES if axis is None or index is not None else (axis,)
        picks = {query_axis: along} if index is None else {query_axis: along, axis: index}
        indexer = tuple(picks.get(dim, slice(None)) for dim in dims)
        out = _AnnDataSelector._to_dense(values[indexer if len(indexer) > 1 else indexer[0]])
        return np.ravel(out) if index is not None and out.ndim > 1 else out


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

        Raises:
            CompileError: If the operands resolve on more than one axis.
        """
        axes = {operand.axis for operand in operands if operand.axis is not None}
        if len(axes) > 1:
            raise CompileError(CompileError.MIXED_AXIS, tuple(sorted(axes)))
        ordered = sorted(
            operands, key=lambda operand: (not operand.is_ragged, not operand.is_wide)
        )
        fields = [operand.column_key for operand in ordered if operand.column_key is not None]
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
            CompileError: If ``mask`` is not a boolean mask; or, when ``applying``, if it is
                ragged while a projected column is flat, spans both axes while a
                projected column does not, or is read from a wide store while a projected
                column does not read that store.
        """
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, (plan.where.kind, mask.return_type))
        if not applying:
            return
        #
        spanning = mask.axis is None and not mask.is_ragged
        for node, column in zip(plan.column, columns, strict=True):
            name = (
                AnnDataCONST.X
                if node == Column()
                else getattr(node, QueryCONST.FIELD, node.kind)
            )
            if spanning and (column.axis is not None or column.is_ragged):
                raise CompileError(CompileError.SPANNING_FILTER, (name,))
            if mask.is_ragged and not column.is_ragged:
                raise CompileError(
                    CompileError.RAGGED_FILTER, (name, mask.column_key, mask.axis)
                )
            if mask.is_wide and not (column.is_wide and column.column_key == mask.column_key):
                raise CompileError(CompileError.WIDE_FILTER, (name, mask.column_key))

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
        ``field``, then ``column_key``. Rows are keyed by their position in the source
        table, so a frame read under a flat filter is indexed by the kept positions.
        """
        if len(columns) == 1:
            return _SelectEvaluator._project_single_column(columns[0])
        names = [column.name for column in columns]

        def _frame(data: AnnData | _KeptRows) -> pd.DataFrame:
            read = {at: column(data) for at, column in enumerate(columns)}
            index = data.positions if isinstance(data, _KeptRows) else None
            frame = pd.DataFrame(
                read, index=[0] if all(np.ndim(v) == 0 for v in read.values()) else index
            )
            frame.columns = names
            return frame

        return _AnnDataExpr(fn=_frame, axis=next((c.axis for c in columns if c.axis), None))

    @staticmethod
    def narrowing(
        columns: tuple[_AnnDataExpr, ...], table: AnnData
    ) -> tuple[set[str], set[str]]:
        """Return the variables and ``obs`` columns the compiled projections read.

        A projection pinning a position on ``var`` reads that variable, and one reading a
        column of the ``obs`` frame reads that column. A read of an axis index by name, a
        logical combination, or a whole matrix reads no single field. The store and
        position an artifact reads survive aliasing and reduction, so both narrow by the
        field they read.

        Args:
            columns: The compiled projections.
            table: The table the projections were compiled against.

        Returns:
            The ``var_names`` and the ``obs`` column names read, each empty when no
            projection reads one.
        """
        var_names = {
            table.var_names[column.index]
            for column in columns
            if column.table_key == ad.A.var and column.index is not None
        }
        obs_columns = {
            column.column_key.idx
            for column in columns
            if column.table_key == ad.A.obs
            and column.index is None
            and column.column_key != ad.A.obs.index
        }
        return var_names, obs_columns

    @staticmethod
    def mask_matrices(table: AnnData, mask: np.ndarray) -> None:
        """Mask the primary matrix and every layer of ``table`` where ``mask`` is False.

        Each becomes a dense, shape-preserving masked array. ``table`` must be a copy: a
        view drops the mask.
        """

        def _masked(matrix: Any) -> np.ma.MaskedArray:
            return np.ma.masked_array(
                matrix.toarray() if issparse(matrix) else matrix,
                mask=~np.asarray(mask, dtype=bool),
            )

        if table.X is not None:
            table.X = _masked(table.X)
        for name in list(table.layers):
            table.layers[name] = _masked(table.layers[name])

    @staticmethod
    def keep_ragged(table: AnnData, mask: ak.Array, column_key: str) -> None:
        """Keep in the ragged store ``column_key`` reads only the elements ``mask`` keeps.

        A missing element of ``mask`` is not kept. Every row and every other store of
        ``table`` is unchanged.
        """
        store = column_key.split(AnnDataCONST.AWKWARD_ARRAY_ID_SEP, maxsplit=1)[0]
        table.obsm[store] = table.obsm[store][ak.fill_none(mask, value=False)]

    @staticmethod
    def mask_store(table: AnnData, mask: np.ndarray, store: ad.MultiAcc) -> None:
        """Mask the wide ``store`` of ``table`` where ``mask`` is False.

        The store becomes a shape-preserving masked array; every row and every other store
        of ``table`` is unchanged. ``table`` must be a copy: a view drops the mask.
        """
        stores = table.obsm if store.dim == AnnDataCONST.OBS else table.varm
        stores[store.k] = np.ma.masked_array(
            stores[store.k], mask=~np.asarray(mask, dtype=bool)
        )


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
        args = (ad_expr.column_key, ad_expr.axis, ad_expr.index)
        return replace(
            ad_expr,
            fn=lambda data: _AnnDataSelector.data_from_table(
                data, *args, is_ragged=ad_expr.is_ragged, query_axis=ad_expr.query_axis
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
            is_wide=column.is_wide
            or (right.is_wide if isinstance(right, _AnnDataExpr) else False),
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
            is_wide=any(_op.is_wide for _op in operands),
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
            is_wide=False,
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
        relation along the query axis before the projection reads it: its mask is read
        once on the whole table, and the projection runs on the table paired with the
        kept positions, which only the leaf reads consume (see
        :meth:`~._AnnDataSelector.data_from_table`). A filtered read so costs the kept
        rows of the fields projected, an indexed categorical keeps its categories, and a
        multi-column frame is indexed by the kept positions. A filter spanning both axes
        masks a two-dimensional projection in place, a ragged filter selects within a
        ragged projection, and a wide filter masks a projection of the store it was read
        from in place. The clauses are compiled through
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
        if mask.axis is None or mask.is_wide:
            return replace(
                projected,
                fn=lambda data: np.ma.masked_array(
                    projected(data), mask=~np.asarray(mask(data), dtype=bool)
                ),
            )
        return replace(projected, fn=lambda data: projected(_KeptRows.from_mask(data, mask)))


class AnnDataEngine(QueryEngine[AnnData, _AnnDataExpr]):
    """Executes query plans against one :class:`~anndata.AnnData` table.

    Owns an :class:`~.AnnDataCompiler` for lowering and the table for execution.
    :meth:`compile` and :meth:`execute` are the compile-once entry points;
    :meth:`select_masks` and :meth:`select_data` implement the :class:`~.QueryEngine` seam
    the front end is written against, :meth:`select_table` returns the subset table beside
    them, and :meth:`on_sampleid` and :meth:`on_region` restrict a query to the element's
    sample and region before it runs.

    The three selection forms prepare a plan the same way. Its filter is split into its
    top-level ``and`` conjuncts, and a conjunct whose every column is a column of the
    opposite axis's metadata frame, named directly rather than through an id column, is a
    relation restriction. The restriction conjuncts are compiled on the opposite axis into
    a mask that subsets the table along that axis, and the remaining plan is compiled
    against the restricted table, so a position pinned on the opposite axis addresses the
    rows the plan runs on. A conjunct that also reads the query axis, or names a value of
    the opposite axis's index, stays in the plan's filter. The sample and region
    restrictions are such conjuncts on a ``var``-axis engine and filters on an
    ``obs``-axis one, so they hold on both axes. A restriction that keeps every row leaves
    the table as it is; a partial one subsets it through an anndata view, so each store a
    form then reads is materialized at the kept rows. A restriction depends on the
    table's data, so :meth:`compile` and :meth:`execute` do not apply it.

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

    def _is_restriction(self, conjunct: Predicate) -> bool:
        """Whether ``conjunct`` has columns, each a column of the opposite axis's frame.

        A column qualifies when it is named directly, without an id column, and resolves
        to a column of the opposite axis's ``obs`` or ``var`` frame; a value of that
        frame's index does not qualify.
        """
        other = ad.A.var if self.axis == AnnDataCONST.OBS else ad.A.obs
        frame = self.data[other]
        columns = list(walk_filtered(conjunct, Column))
        return bool(columns) and all(
            column.id_column is None
            and column.field in frame.columns
            and get_query_keys(column, self.data) == other
            for column in columns
        )

    def _prepare(
        self, expr: Expr, *, remove_unused_categories: bool = False
    ) -> tuple[AnnDataCompiler, Select]:
        """Restrict the relation by the plan's opposite-axis conjuncts.

        Args:
            expr: The selection to prepare.
            remove_unused_categories: Whether the restricted table drops the categories
                its rows no longer use, as anndata does by default for a subset.

        Returns:
            The compiler to run the plan with, whose ``table`` is the relation it runs on,
            and the plan holding the remaining conjuncts. The compiler is over the table
            subset along the opposite axis, or is this engine's when no conjunct restricts
            the relation or the restriction keeps every row.

        Raises:
            CompileError: If the restriction conjuncts do not produce a mask
                (:attr:`~.CompileError.NOT_A_MASK`).
        """
        selectable = self._as_select(expr)
        restriction, remaining = [], []
        for conjunct in conjuncts(selectable.where):
            (restriction if self._is_restriction(conjunct) else remaining).append(conjunct)
        if not restriction:
            return self._compiler, selectable
        #
        other = AnnDataCONST.VAR if self.axis == AnnDataCONST.OBS else AnnDataCONST.OBS
        #
        restricting = Select(where=Logical.safe_join(restriction))
        _, mask = AnnDataCompiler(self.data, axis=other).compile_clauses(restricting)
        #
        kept = np.asarray(mask(self.data), dtype=bool)
        plan = selectable.model_copy(update={"where": Logical.safe_join(remaining)})
        #
        if kept.all():
            return self._compiler, plan
        with settings.override(remove_unused_categories=remove_unused_categories):
            table = self.data[kept] if other == AnnDataCONST.OBS else self.data[:, kept]
        return AnnDataCompiler(table, axis=self.axis), plan

    def on_sampleid(self, expr: Expr, sampleid: str | None = None) -> Select:
        """Return ``expr`` constrained to ``sampleid``, when that is wanted.

        A filter on the table's sample column equal to ``sampleid`` is anded onto the
        query's existing filter, on either axis. The query is returned unchanged when no
        sample is given, the table does not carry it, or the query already constrains the
        sample column.
        """
        selectable = self._as_select(expr)
        sample_key = get_sidus_keys(self.data)[2]
        #
        return self._append_filter(
            selectable, sample_key, sampleid, _as_list(get_sampleid(self.data))
        )

    def on_region(self, expr: Expr, region: str | None = None) -> Select:
        """Return ``expr`` constrained to the element ``region``, when the table annotates it.

        The restriction is a filter on the table's declared region key equal to
        ``region``, read live from the table's spatialdata attrs and anded onto the
        query's existing filter, on either axis. The query is returned unchanged when the
        table declares no region key, when ``region`` is not among its declared regions, or
        when the query already filters the region column, whichever region that filter
        names.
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
        projects; only applying it to a projection constrains its shape. It runs on the
        relation the plan's opposite-axis conjuncts restrict, so it aligns to the kept
        entries of the query axis.
        """
        compiler, selectable = self._prepare(expr)
        _, mask = compiler.compile_clauses(selectable)
        return None if mask is None else mask(compiler.table)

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
        compiler, selectable = self._prepare(expr)
        return compiler.compile(selectable)(compiler.table)

    def select_table(self, expr: Expr) -> AnnData:
        """Return a copy of the table restricted to the rows and fields ``expr`` selects.

        The filter's mask applies in the shape it was read in. A flat mask keeps the rows
        on the engine's axis it selects, and the copy drops categories no kept row uses. A
        mask spanning both axes keeps every row and masks the copy's primary matrix and
        every layer as shape-preserving masked arrays, matching the masked matrix
        :meth:`select_data` returns for the same plan. A ragged mask keeps every row and
        keeps in the ragged store it reads only the elements it keeps, a missing element
        counting as not kept; other stores are unchanged. A wide mask, read from a dense
        multi-column ``obsm`` or ``varm`` store, keeps every row and masks that store in the
        copy as a shape-preserving masked array when a projection reads the store; other
        stores are unchanged. Without a filter every row is kept.

        The copy is held in memory. A mask spanning both axes is an ``n_obs`` by ``n_var``
        boolean array, and masking densifies the primary matrix and every layer, computing
        a dask array and densifying a sparse one.

        Fields narrow to those the projections read: a projection pinning a feature on
        ``var`` keeps that variable, and one reading a column of the ``obs`` frame keeps
        that column, through an alias or an aggregation alike. A read of an axis index by
        name, a logical combination, or a whole matrix narrows nothing. An axis no
        projection narrows keeps all of its fields, so a plan with no filter and no
        projection copies the whole table. The region, instance, and sampleid key columns
        are always kept, and the copy carries ``uns`` unchanged.

        Raises:
            QueryMaskShapeError: If the mask is wide and no projection reads its store.
        """
        compiler, selectable = self._prepare(expr, remove_unused_categories=True)
        table = compiler.table
        columns, mask_expr = compiler.compile_clauses(selectable)
        #
        mask = None if mask_expr is None else mask_expr(table)
        ragged = mask is not None and mask_expr.is_ragged
        wide = mask is not None and not ragged and mask_expr.is_wide
        spanning = mask is not None and not (ragged or wide) and mask_expr.axis is None
        #
        if wide and not any(
            (column.is_wide and column.column_key == mask_expr.column_key)
            for column in columns
        ):
            raise QueryMaskShapeError(self.axis, str(mask_expr.column_key))
        var_names, obs_columns = _SelectEvaluator.narrowing(columns, table)
        var_kept = table.var_names.isin(var_names) if var_names else slice(None)
        #
        subset = table
        if mask is not None and not (ragged or spanning or wide):
            rows = np.asarray(mask, dtype=bool)
            subset = subset[rows] if self.axis == AnnDataCONST.OBS else subset[:, rows]
        if var_names:
            subset = subset[:, var_kept]
        subset = subset.copy()
        #
        if spanning:
            _SelectEvaluator.mask_matrices(subset, np.asarray(mask)[:, var_kept])
        elif ragged:
            _SelectEvaluator.keep_ragged(subset, mask, mask_expr.column_key)
        elif wide:
            store = mask_expr.column_key
            kept = mask if store.dim == AnnDataCONST.OBS else np.asarray(mask)[var_kept]
            _SelectEvaluator.mask_store(subset, kept, store)
        if obs_columns:
            attrs = subset.uns.get(TableModel.ATTRS_KEY) or {}
            keys = {
                attrs.get(TableModel.REGION_KEY_KEY),
                attrs.get(TableModel.INSTANCE_KEY),
                get_sidus_keys(subset)[2],
            }
            subset.obs = subset.obs.loc[:, subset.obs.columns.isin(obs_columns | keys)]
        return subset
