"""The AnnData backend: lowers and evaluates the query IR against AnnData.

Columns resolve and read through :mod:`~._anndata_store`; this module gives the IR its
meaning over those reads. The evaluators apply operators, connectives, and reductions in
the shape a read was made in, :class:`~.AnnDataCompiler` lowers each IR node to a
callable, and :class:`~.AnnDataEngine` runs plans against one table.
"""

import operator
import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import reduce
from numbers import Number
from typing import Any, ClassVar, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData, settings
from anndata import acc as ad
from spatialdata.models import TableModel

from sidus.logging.exceptions import CompileError
from sidus.logging.warnings import WARN, sidus_warning
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools._query._compiler import BaseQueryCompiler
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
from sidus.tools._query._types import AggregateOperator, LogicalOperator, Operator, ReadShape
from sidus.tools._query._utils import conjuncts, walk_filtered
from sidus.tools._query.backends._anndata_store import (
    _AnnDataExpr,
    _AnnDataSelector,
    _KeptRows,
    _TableSelector,
    fill_mask,
    get_query_keys,
)
from sidus.tools._query.backends._base import QueryEngine
from sidus.utils._tables import _check_awkward_compatibility, get_sampleid, get_sidus_keys
from sidus.utils._utils import _as_list


class _OperatorEvaluator:
    """Applies a comparison operator to selected data.

    A flat or two-dimensional comparison yields a boolean ``np.ma.MaskedArray`` that is
    masked where an operand is missing (a null, a ``NaN``, or an entry an earlier subset
    hid), so it satisfies no comparison and ``not`` cannot select it. A ragged comparison
    yields an ``ak.Array`` that keeps a missing element ``None``.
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
    """Element-wise callables for pandas containers."""

    @staticmethod
    def _all_true(data: Any) -> Any:
        """Return an all-True mask shaped like ``data``."""
        return (
            ak.ones_like(data, dtype=bool)
            if isinstance(data, ak.Array)
            else np.ones(np.shape(data), dtype=bool)
        )

    @staticmethod
    def _awk_is_in(values: ak.Array, value: list[str | Number]) -> ak.Array:
        """Apply an ``in`` filter to a ragged array, keeping missing elements missing.

        A list of strings goes through ``ak.str.is_in``; any other list, the
        empty one included, ORs element-wise equality against each filter value.
        """
        if value and isinstance(value[0], str):
            # pylint: disable=no-member, invalid-unary-operand-type
            return ak.mask(ak.str.is_in(values, value), ~ak.is_none(values, axis=1))
        mask = ak.zeros_like(values, dtype=bool)
        for val in value:
            mask = mask | (values == val)
        return mask

    @staticmethod
    def _eval_awkward(array: ak.Array, op: Operator, value: Any) -> ak.Array:
        """Apply the operator to a ragged array, returning a ragged mask."""
        if op == Operator.IN:
            return _OperatorEvaluator._awk_is_in(array, value)
        if op == Operator.NOT_IN:
            return ~_OperatorEvaluator._awk_is_in(array, value)
        return _OperatorEvaluator._eval_numpy(array, op, value)

    @staticmethod
    def _eval_pandas(
        array: pd.api.extensions.ExtensionArray, op: Operator, value: Any
    ) -> pd.api.extensions.ExtensionArray | np.ndarray:
        """Apply the operator with Pandas semantics; a bitwise result is tested nonzero."""
        result = _OperatorEvaluator.PANDAS_OPERATORS[op](array, value)
        if op in (Operator.BITWISE_OR, Operator.BITWISE_AND):
            return np.not_equal(
                _OperatorEvaluator.PANDAS_OPERATORS[op](array, value), 0, dtype=bool
            )
        return result

    @staticmethod
    def _eval_numpy(
        array: np.ndarray | ak.Array, op: Operator, value: Any
    ) -> np.ndarray | ak.Array:
        """Apply the operator with NumPy semantics; a bitwise result is tested nonzero."""
        if op in (Operator.BITWISE_OR, Operator.BITWISE_AND):
            return np.not_equal(_OperatorEvaluator.NUMPY_OPERATORS[op](array, value), 0)
        return _OperatorEvaluator.NUMPY_OPERATORS[op](array, value)

    @staticmethod
    def _missing(data: Any) -> np.ndarray:
        """Return where ``data`` is missing: a null or ``NaN`` value, or a masked entry."""
        return (
            np.asarray(pd.isna(data))
            if isinstance(data, pd.api.extensions.ExtensionArray)
            else np.ma.getmaskarray(data) | pd.isna(np.ma.getdata(data))
        )

    @staticmethod
    def _mask_missing(result: Any, missing: np.ndarray) -> np.ma.MaskedArray:
        """Return ``result`` as a boolean mask, masked and ``False`` where ``missing``."""
        if isinstance(result, pd.api.extensions.ExtensionArray):  # may hold ``NA``
            result = result.to_numpy(dtype=bool, na_value=False)
        values = np.array(np.ma.getdata(result))
        values[missing] = False
        return np.ma.masked_array(values.astype(bool, copy=False), mask=missing)

    @staticmethod
    def evaluate(
        data: Any, op: Operator, value: Any, *, is_noop: bool
    ) -> np.ndarray | ak.Array:
        """Return the mask ``op`` against ``value`` gives on ``data``, all-True for a no-op.

        An axis index read by name compares by its values, like any flat column.
        """
        if is_noop:
            return _OperatorEvaluator._all_true(data)
        if isinstance(data, ak.Array):
            return _OperatorEvaluator._eval_awkward(data, op, value)
        if isinstance(data, pd.Series):
            data = data.array
        result = (
            _OperatorEvaluator._eval_pandas(data, op, value)
            if isinstance(data, pd.api.extensions.ExtensionArray)
            else _OperatorEvaluator._eval_numpy(data, op, value)
        )
        return _OperatorEvaluator._mask_missing(result, _OperatorEvaluator._missing(data))

    @staticmethod
    def _check_pair(
        left: ak.Array | np.ndarray,
        left_type: type,
        right: ak.Array | np.ndarray,
        right_type: type,
    ) -> bool:
        """Return whether the two evaluated outputs can broadcast together."""
        if left_type is np.ndarray and right_type is np.ndarray:
            try:
                np.broadcast_shapes(np.shape(left), np.shape(right))
            except ValueError:
                return False
            return True
        #
        if left_type is ak.Array and right_type is ak.Array:
            return _check_awkward_compatibility([left, right])
        #
        ragged_side, flat = (left, right) if left_type is ak.Array else (right, left)
        return (np.ndim(flat) == 1 and len(flat) == len(ragged_side)) or (
            np.isscalar(flat) or flat.ndim == 0
        )

    @staticmethod
    def _evaluate_pairwise(
        left: ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Categorical,
        op: Operator,
        right: ak.Array | np.ndarray | pd.api.extensions.ExtensionArray | pd.Categorical,
        *,
        at: int | None = None,
    ) -> ak.Array | np.ma.MaskedArray:
        """Compare two evaluated operands element-wise.

        A pair with a ragged side compares through awkward; any other pair is masked where
        either side is missing.
        """
        (left, left_type), (right, right_type) = (
            (
                (_op, ak.Array)
                if isinstance(_op, ak.Array)
                else (np.ma.asanyarray(_op), np.ndarray)
            )
            for _op in (left, right)
        )
        if at is not None:
            left, right = (
                np.expand_dims(d, at) if t is np.ndarray and d.ndim == 1 else d
                for d, t in ((left, left_type), (right, right_type))
            )
        if not _OperatorEvaluator._check_pair(left, left_type, right, right_type):
            shapes = tuple(
                f"ragged[{len(d)}]" if isinstance(d, ak.Array) else f"shape {np.shape(d)}"
                for d in (left, right)
            )
            raise CompileError(CompileError.INCOMPATIBLE_COMPARISON, shapes)
        #
        left_data, right_data = (
            d if isinstance(d, ak.Array) else np.ma.getdata(d) for d in (left, right)
        )
        result = _OperatorEvaluator._eval_numpy(left_data, op, right_data)
        if ak.Array in (left_type, right_type):
            return result
        missing = _OperatorEvaluator._missing(left) | _OperatorEvaluator._missing(right)
        return _OperatorEvaluator._mask_missing(result, missing)

    @classmethod
    def choose_evaluator(
        cls, column: _AnnDataExpr, op: Operator, value: Any, *, is_noop: bool
    ) -> Callable[[AnnData | _KeptRows], ak.Array | np.ndarray]:
        """Return the callable comparing ``column`` with ``value`` on a table."""
        if not isinstance(value, _AnnDataExpr):
            return lambda data: _OperatorEvaluator.evaluate(
                column(data), op, value, is_noop=is_noop
            )
        shape = max(column.shape, value.shape)
        if shape not in (ReadShape.SPANNING, ReadShape.WIDE):
            return lambda data: _OperatorEvaluator._evaluate_pairwise(
                column(data), op, value(data)
            )
        flat = column if column.shape is ReadShape.FLAT else value
        at = 1 if shape is ReadShape.WIDE or flat.query_axis == AnnDataCONST.OBS else 0
        return lambda data: _OperatorEvaluator._evaluate_pairwise(
            column(data), op, value(data), at=at
        )

    @staticmethod
    def _field_kind(dtype: np.dtype | pd.api.extensions.ExtensionDtype | None) -> str | None:
        """Return ``"numeric"`` or ``"string"`` for a field's dtype, a category's by its own.

        Any other dtype, or none, has no kind and is not checked.
        """
        if isinstance(dtype, pd.CategoricalDtype):
            dtype = dtype.categories.dtype
        if dtype is None:
            return None
        if pd.api.types.is_numeric_dtype(dtype):  # booleans included
            return "numeric"
        return "string" if pd.api.types.is_string_dtype(dtype) else None

    @staticmethod
    def _value_kind(value: Any) -> str | None:
        """Return ``"numeric"`` (a boolean included) or ``"string"`` for a literal value."""
        if isinstance(value, str):
            return "string"
        return "numeric" if isinstance(value, (Number, np.bool_)) else None

    @staticmethod
    def check_kind(
        field: str | None,
        dtype: np.dtype | pd.api.extensions.ExtensionDtype | None,
        value: Any,
    ) -> None:
        """Refuse a literal, or any value of a literal list, whose kind is not the field's.

        Args:
            field: The name the compared column addresses.
            dtype: The dtype of the column's read.
            value: The literal compared against, or a list of literals.

        Raises:
            CompileError: If a value is a string and the field numeric, or the reverse.
        """
        field_kind = _OperatorEvaluator._field_kind(dtype)
        if field_kind is None:
            return
        for item in _as_list(value):
            value_kind = _OperatorEvaluator._value_kind(item)
            if value_kind not in (None, field_kind):
                raise CompileError(
                    CompileError.KIND_MISMATCH, (field, field_kind, value_kind, item)
                )


class _LogicalEvaluator:
    """Evaluate logical expressions in the context of an AnnData object."""

    BINARY: ClassVar[
        dict[
            LogicalOperator,
            Callable[[np.ndarray | ak.Array, np.ndarray | ak.Array], np.ndarray | ak.Array],
        ]
    ] = {LogicalOperator.AND: operator.and_, LogicalOperator.OR: operator.or_}
    """Element-wise combiners for the binary logical operators."""

    @staticmethod
    def _is_option_typed(data: np.ndarray | ak.Array) -> bool:
        """Return whether ``data`` is an awkward mask that can hold a missing value."""
        if not isinstance(data, ak.Array):
            return False
        layout = data.layout
        while not layout.is_option and layout.is_list:
            layout = layout.content
        return layout.is_option

    @staticmethod
    def _as_awkward(data: Any) -> Any:
        """Return a flat mask ready to broadcast across ragged rows, a masked entry ``None``.

        A mask with no masked entry passes as plain data, so it combines two-valued unless
        a ragged operand carries an option type.
        """
        if not np.ma.isMaskedArray(data):
            return data
        if not np.ma.is_masked(data):
            return np.ma.getdata(data)
        return ak.mask(np.ma.getdata(data), ~np.ma.getmaskarray(data))

    @staticmethod
    def _kleene_awkward(
        op: LogicalOperator, left: np.ndarray | ak.Array, right: np.ndarray | ak.Array
    ) -> ak.Array:
        """Combine two masks, one or both ragged, under three-valued (Kleene) logic.

        A flat mask broadcasts across the other operand's ragged rows. The deciding value
        (``True`` for ``or``, ``False`` for ``and``) wins over a missing operand; the result
        is missing only where it is undecided and an operand is missing.
        """
        out = _LogicalEvaluator.BINARY[op](
            ak.fill_none(left, op is not LogicalOperator.OR),
            ak.fill_none(right, op is not LogicalOperator.OR),
        )
        return ak.mask(
            out,
            (out == (op is LogicalOperator.OR))
            | (~ak.is_none(left, axis=-1) & ~ak.is_none(right, axis=-1)),
        )

    @staticmethod
    def _kleene_numpy(op: LogicalOperator, left: Any, right: Any) -> np.ma.MaskedArray:
        """Combine two flat or two-dimensional masks under three-valued (Kleene) logic."""
        out = _LogicalEvaluator.BINARY[op](
            np.ma.filled(left, op is not LogicalOperator.OR),
            np.ma.filled(right, op is not LogicalOperator.OR),
        )
        return np.ma.masked_array(
            out,
            mask=(np.ma.getmaskarray(left) | np.ma.getmaskarray(right))
            & (out != (op is LogicalOperator.OR)),
        )

    @staticmethod
    def get_keys(
        operands: tuple[_AnnDataExpr, ...],
    ) -> tuple[Literal["obs", "var"] | None, str | None, ReadShape]:
        """Return the axis, the key, and the shape the operands combine to."""
        axes = {o.query_axis if o.shape is ReadShape.FLAT else o.axis for o in operands}
        if len(axes - {None}) > 1:
            raise CompileError(CompileError.MIXED_AXIS, tuple(sorted(axes - {None})))
        #
        ordered = sorted(operands, key=lambda operand: operand.shape, reverse=True)
        shapes = [operand.shape for operand in ordered]
        #
        if ReadShape.RAGGED in shapes and ReadShape.WIDE in shapes:
            wide = ordered[shapes.index(ReadShape.WIDE)]
            raise CompileError(
                CompileError.MIXED_SOURCE, (ordered[0].column_key, wide.column_key)
            )
        #
        fields = [operand.column_key for operand in ordered if operand.column_key is not None]
        return ordered[0].axis, next(iter(fields), None), shapes[0]

    @staticmethod
    def evaluate(data: Any, op: LogicalOperator, operands: tuple[_AnnDataExpr, ...]) -> Any:
        """Apply the operator to operands under three-valued logic, dispatching on container.

        ``not`` keeps a missing entry missing.
        """
        if op is LogicalOperator.NOT:
            return ~operands[0](data)
        #
        datas = [operand(data) for operand in operands]
        shape = max(operand.shape for operand in operands)
        if shape in (ReadShape.SPANNING, ReadShape.WIDE):
            datas = [
                (
                    np.expand_dims(
                        d,
                        (
                            1
                            if shape is ReadShape.WIDE or o.query_axis == AnnDataCONST.OBS
                            else 0
                        ),
                    )
                    if np.ndim(d) == 1
                    else d
                )
                for o, d in zip(operands, datas, strict=True)
            ]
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
        if not ragged:
            return reduce(lambda a, b: _LogicalEvaluator._kleene_numpy(op, a, b), datas)
        #
        # Beside a ragged operand, every operand combines three-valued once any carries an
        # option type; a flat one broadcasts across the ragged rows.
        datas = [_LogicalEvaluator._as_awkward(d) for d in datas]
        if any(map(_LogicalEvaluator._is_option_typed, datas)):
            return reduce(lambda a, b: _LogicalEvaluator._kleene_awkward(op, a, b), datas)
        return reduce(_LogicalEvaluator.BINARY[op], datas)


def _count_present(data: Any, axis: int | None = None) -> np.ndarray | np.integer:
    """Count the entries of a dense read that are neither masked nor missing along ``axis``."""
    data = np.ma.asanyarray(data)
    present = pd.notna(data.data) & ~np.ma.getmaskarray(data)
    return np.count_nonzero(present, axis=axis)


class _AggEvaluator:
    """Evaluate aggregation expressions in the context of an AnnData object."""

    AWK_AGG: ClassVar[dict[AggregateOperator, Callable[..., ak.Array]]] = {
        AggregateOperator.ANY: ak.any,
        AggregateOperator.ALL: ak.all,
        AggregateOperator.MEAN: ak.mean,
        AggregateOperator.SUM: ak.sum,
        AggregateOperator.COUNT: ak.count,
        AggregateOperator.MIN: ak.min,
        AggregateOperator.MAX: ak.max,
    }
    """Reducers over the ragged dimension of a ragged read."""
    AWK_IDENTITY: ClassVar[dict[AggregateOperator, bool | int | float]] = {
        AggregateOperator.ANY: False,
        AggregateOperator.ALL: False,
        AggregateOperator.MEAN: np.nan,
        AggregateOperator.SUM: 0,
        AggregateOperator.COUNT: 0,
        AggregateOperator.MIN: np.nan,
        AggregateOperator.MAX: np.nan,
    }
    """The value a row with no present values reduces to, per reducer.

    A ragged row with no present values and a dense row a masked read hides throughout
    both reduce to missing until filled; ``NaN`` fill promotes an integer result to float.
    """
    NUMPY_AGG: ClassVar[dict[AggregateOperator, Callable[..., np.ndarray]]] = {
        AggregateOperator.ANY: np.any,
        AggregateOperator.ALL: np.all,
        AggregateOperator.MEAN: np.mean,
        AggregateOperator.SUM: np.sum,
        AggregateOperator.COUNT: _count_present,
        AggregateOperator.MIN: np.min,
        AggregateOperator.MAX: np.max,
    }
    """Reducers for dense reads."""

    @staticmethod
    def return_type(
        op: AggregateOperator, operand: _AnnDataExpr
    ) -> tuple[Literal["values", "computed", "scalar"], Literal["obs", "var"] | None]:
        """Return the type of result an aggregation produces, and the axis it aligns to.

        A ragged or wide read reduces onto its store's axis and a whole-matrix read onto
        the query axis; a flat read collapses to a scalar with no axis.
        """
        reduces_to_mask = op in (AggregateOperator.ANY, AggregateOperator.ALL)
        return_type = QueryCONST.VALUES if reduces_to_mask else QueryCONST.COMPUTED
        if operand.shape in (ReadShape.RAGGED, ReadShape.WIDE):
            return return_type, operand.axis
        if operand.shape is ReadShape.SPANNING and operand.return_type == QueryCONST.VALUES:
            return return_type, operand.query_axis
        return QueryCONST.SCALAR, None

    @staticmethod
    def evaluate(
        data: Any,
        op: AggregateOperator,
        operand_shape: ReadShape,
        operand_return_type: Literal["values", "computed", "scalar"],
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> np.ndarray | np.generic:
        """Reduce ``data`` with ``op``, dispatching on the operand's alignment.

        A ragged or wide read reduces along its store's columns, one value per row of the
        store; a whole-matrix read reduces onto ``query_axis``; anything else collapses.
        A masked entry is skipped, and a row with none present takes the
        operator's identity, so the result is never masked. The result takes the dtype the
        reducer gives the operand's values, promoted by the identity, so ``min`` and ``max``
        over a masked read are float whether or not a row is hidden.
        """
        identity = _AggEvaluator.AWK_IDENTITY[op]
        if isinstance(data, ak.Array):
            out = _AggEvaluator.AWK_AGG[op](data, axis=1, mask_identity=True)
            return ak.to_numpy(ak.fill_none(out, value=identity))
        #
        over = None
        if operand_shape is ReadShape.WIDE:
            over = 1
        elif operand_shape is ReadShape.SPANNING and operand_return_type == QueryCONST.VALUES:
            over = 1 if query_axis == AnnDataCONST.OBS else 0
        out = _AggEvaluator.NUMPY_AGG[op](data, axis=over)
        if not np.ma.isMaskedArray(out):
            return out
        # `out` is the float64 `masked` constant when a flat read is hidden throughout, so
        # the dtype comes from reducing a probe of the operand's values instead
        probe = np.zeros(1, dtype=np.ma.getdata(data).dtype)
        dtype = np.result_type(_AggEvaluator.NUMPY_AGG[op](probe), identity)
        return np.ma.filled(out.astype(dtype), identity)[()]


class _SelectEvaluator:
    """Evaluate select expressions in the context of an AnnData object."""

    REFUSE_GROUPBY: ClassVar[str] = (
        "'groupby' expressions are not yet supported (grouping on %s). "
        "Reduce with an aggregation instead, or group the projected data beforehand."
    )
    """Message raised when a plan groups."""

    @staticmethod
    def refuse_groupby(plan: Select | None) -> None:
        """Reject a plan that groups, which no AnnData lowering implements."""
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

        Applied, a flat filter must reach every projection: a read bound to the filter's
        axis, pinned to a position on the other axis, or spanning both. A ragged or wide
        store bound to the other axis, or a reduction over one, is not reached unless the
        filter is the no-op predicate, which filters nothing.
        """
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, (plan.where.kind, mask.return_type))
        if not applying:
            return
        #
        filters = not all(
            isinstance(conjunct, Where) and conjunct.is_noop()
            for conjunct in conjuncts(plan.where)
        )
        for node, column in zip(plan.column, columns, strict=True):
            name = (
                AnnDataCONST.X
                if node == Column()
                else getattr(node, QueryCONST.FIELD, node.kind)
            )
            if mask.shape is ReadShape.SPANNING and column.shape is not ReadShape.SPANNING:
                raise CompileError(CompileError.SPANNING_FILTER, (name,))
            if mask.shape is ReadShape.RAGGED and column.shape is not ReadShape.RAGGED:
                raise CompileError(
                    CompileError.RAGGED_FILTER, (name, mask.column_key, mask.axis)
                )
            if mask.shape is ReadShape.WIDE and not (
                column.shape is ReadShape.WIDE and column.column_key == mask.column_key
            ):
                raise CompileError(CompileError.WIDE_FILTER, (name, mask.column_key))
            if (
                filters
                and mask.shape is ReadShape.FLAT
                and column.index is None
                and column.axis not in (None, mask.query_axis)
            ):
                raise CompileError(
                    CompileError.UNREACHED_PROJECTION,
                    (mask.query_axis, column.name, column.axis, column.axis),
                )

    @staticmethod
    def _project_single_column(column: _AnnDataExpr) -> _AnnDataExpr:
        """Return a single column as its own projection, named when it carries an alias."""
        if column.shape is ReadShape.RAGGED or column.label is None:
            return column
        return replace(column, fn=lambda data: pd.Series(column(data), name=column.name))

    @staticmethod
    def project(columns: tuple[_AnnDataExpr, ...]) -> _AnnDataExpr:
        """Return one artifact producing the whole projection."""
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


class AnnDataCompiler(BaseQueryCompiler[_AnnDataExpr]):
    """Lowers the query IR into callables over an :class:`~anndata.AnnData`.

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
                data, *args, shape=ad_expr.shape, query_axis=ad_expr.query_axis
            ),
        )

    def compile_alias(self, expr: Alias) -> _AnnDataExpr:
        """Compile the aliased expression, keeping the output name on the artifact."""
        return replace(self.compile(expr.expression), label=expr.label)

    def compile_where(self, expr: Where) -> _AnnDataExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op.

        Raises:
            CompileError: If the operands align to different axes, or a literal value's
                kind, string or numeric, is not the compared column's.
        """
        column = self.compile(expr.column)
        op, value, is_noop = expr.operator, expr.value, expr.is_noop()
        right = self.compile(value) if isinstance(value, Expr) else value
        operands = (column, right) if isinstance(right, _AnnDataExpr) else (column,)
        axes = {o.query_axis if o.shape is ReadShape.FLAT else o.axis for o in operands} - {
            None
        }
        if len(axes) > 1:
            raise CompileError(CompileError.MIXED_AXIS, tuple(sorted(axes)))
        #
        field = expr.column
        while isinstance(field, Alias):
            field = field.expression
        if isinstance(field, Column) and not (is_noop or isinstance(value, Expr)):
            dtype = _AnnDataSelector.dtype_from_table(
                self.table, column.column_key, shape=column.shape
            )
            _OperatorEvaluator.check_kind(column.field, dtype, value)
        broadest = max(operands, key=lambda operand: operand.shape)
        #
        return replace(
            column,
            fn=_OperatorEvaluator.choose_evaluator(column, op, right, is_noop=is_noop),
            return_type=(
                QueryCONST.SCALAR
                if all(o.return_type == QueryCONST.SCALAR for o in operands)
                else QueryCONST.VALUES
            ),
            shape=broadest.shape,
            axis=broadest.axis,
            column_key=broadest.column_key,
        )

    def compile_logical(self, expr: Logical) -> _AnnDataExpr:
        """Combine predicates, broadcasting flat operands into ragged and 2-D ones.

        Raises:
            CompileError: If operands align to different axes, a ragged operand meets a
                wide one, or two ragged layouts cannot be combined.
        """
        operands = tuple(self.compile(operand) for operand in expr.operands)
        axes, column_key, shape = _LogicalEvaluator.get_keys(operands)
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
            query_axis=operands[0].query_axis if shape is ReadShape.FLAT else self.axis,
            shape=shape,
        )

    def compile_agg(self, expr: Agg) -> _AnnDataExpr:
        """Reduce an expression by one dimension to a ``FLAT`` result.

        A reduction that keeps an axis aligns to it, so its ``axis`` and ``query_axis``
        are both that axis: the store's for a ragged or wide read, which may be the axis
        opposite the plan's, and the query axis for a whole-matrix read.
        """
        subexpr = self.compile(expr.column)
        args = subexpr.shape, subexpr.return_type, subexpr.query_axis
        return_type, return_axis = _AggEvaluator.return_type(expr.operator, subexpr)
        op = expr.operator
        #
        return replace(
            subexpr,
            fn=lambda data: _AggEvaluator.evaluate(subexpr(data), op, *args),
            shape=ReadShape.FLAT,
            axis=return_axis,
            query_axis=return_axis or subexpr.query_axis,
            return_type=return_type,
            instance_key=subexpr.instance_key if subexpr.shape is ReadShape.RAGGED else None,
        )

    def compile_clauses(
        self, expr: Select, *, applying: bool = False
    ) -> tuple[tuple[_AnnDataExpr, ...], _AnnDataExpr | None]:
        """Compile a plan's projections and filter together, validated for their use.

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
        """Project columns, restricted by the filter when one is present."""
        if not expr.column:
            expr = expr.model_copy(update={"column": (Column(),)})
        columns, mask = self.compile_clauses(expr, applying=True)
        projected = _SelectEvaluator.project(columns)
        #
        if mask is None:
            return projected
        if mask.shape is ReadShape.RAGGED:
            return replace(projected, fn=lambda data: projected(data)[fill_mask(mask(data))])
        if mask.shape in (ReadShape.SPANNING, ReadShape.WIDE):
            return replace(
                projected,
                fn=lambda data: np.ma.masked_array(
                    projected(data), mask=~fill_mask(mask(data))
                ),
            )
        return replace(projected, fn=lambda data: projected(_KeptRows.from_mask(data, mask)))


class AnnDataEngine(QueryEngine[AnnData, _AnnDataExpr]):
    """Executes query plans against one :class:`~anndata.AnnData` table.

    Args:
        data: The table queries run against, needed to resolve columns at compile time.
        axis: The axis queries join on.
    """

    def __init__(self, data: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS) -> None:
        self.data = data
        self.axis = axis
        self._compiler = AnnDataCompiler(data, axis=axis)

    @staticmethod
    def _filters(selectable: Select, column: str) -> bool:
        """Whether the filter of ``selectable`` reads ``column``."""
        return selectable.where is not None and any(
            col.field == column for col in walk_filtered(selectable.where, Column)
        )

    @staticmethod
    def _append_filter(selectable: Select, column: str, value: str) -> Select:
        """Return ``selectable`` with ``column`` equal to ``value`` anded onto its filter."""
        _filter = Where(column=column, value=value)
        filters = _filter if selectable.where is None else selectable.where & _filter
        return selectable.model_copy(update={"where": filters})

    def _is_restriction(self, conjunct: Predicate) -> bool:
        """Whether ``conjunct`` aligns to the axis opposite the plan's.

        A conjunct aligns there when each of its columns is a column of the opposite
        axis's ``obs`` or ``var`` frame, named directly without an id column, which the
        plan's axis cannot compile; a value of that frame's index does not qualify.
        Otherwise it aligns there when its compiled mask is flat on the opposite axis,
        such as a reduction over a ``varm`` store on an ``obs`` plan or over a ragged
        field on a ``var`` plan.
        """
        other = ad.A.var if self.axis == AnnDataCONST.OBS else ad.A.obs
        frame = self.data[other]
        columns = list(walk_filtered(conjunct, Column))
        if columns and all(
            column.id_column is None
            and column.field in frame.columns
            and get_query_keys(column, self.data) == other
            for column in columns
        ):
            return True
        mask = self._compiler.compile(conjunct)
        return mask.shape is ReadShape.FLAT and mask.query_axis == other.dim

    def _prepare(
        self, expr: Select, *, remove_unused_categories: bool = False
    ) -> tuple[AnnDataCompiler, Select]:
        """Restrict the relation by the plan's opposite-axis conjuncts.

        Args:
            expr: The plan to prepare.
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
        kept = fill_mask(mask(self.data))
        plan = selectable.model_copy(update={"where": Logical.safe_join(remaining)})
        #
        if kept.all():
            return self._compiler, plan
        with settings.override(remove_unused_categories=remove_unused_categories):
            table = self.data[kept] if other == AnnDataCONST.OBS else self.data[:, kept]
        return AnnDataCompiler(table, axis=self.axis), plan

    def on_sampleid(self, expr: Select, sampleid: str | None = None) -> Select:
        """Return ``expr`` constrained to ``sampleid`` through the table's sample column.

        The restriction stands down, returning the plan unchanged, when no sample is
        given, the table has no sample column, or the plan already filters that column.
        A sample the column does not carry also stands down, and logs a warning.
        """
        selectable = self._as_select(expr)
        sample_key = get_sidus_keys(self.data)[2]
        samples = get_sampleid(self.data)
        #
        if sampleid is None or samples is None or self._filters(selectable, sample_key):
            return selectable
        if sampleid not in samples:
            with sidus_warning():
                warnings.warn(
                    WARN.QUERY_SAMPLE_NOT_CARRIED % (sampleid,), UserWarning, stacklevel=2
                )
            return selectable
        return self._append_filter(selectable, sample_key, sampleid)

    def on_region(self, expr: Select, region: str | None = None) -> Select:
        """Return ``expr`` constrained to the element ``region`` through the region key.

        The restriction stands down silently, returning the plan unchanged, when no
        region is given, the table declares no region key or does not declare the
        region, or the plan already filters the region key.
        """
        selectable = self._as_select(expr)
        attrs = self.data.uns.get(TableModel.ATTRS_KEY) or {}
        region_key = attrs.get(TableModel.REGION_KEY_KEY)
        #
        if (
            region is None
            or region_key is None
            or self._filters(selectable, region_key)
            or region not in _as_list(attrs.get(TableModel.REGION_KEY))
        ):
            return selectable
        return self._append_filter(selectable, region_key, region)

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
        """Return the filter's mask over the relation the plan runs on.

        A restriction cuts that relation before the filter reads it, so the mask has the
        shape of the matrix :meth:`~.AnnDataEngine.select_data` returns for the same plan.
        A flat mask runs along the query axis. A spanning mask keeps the matrix's
        orientation, so an ``obs`` plan loses the ``var`` columns a restriction cut and a
        ``var`` plan loses the ``obs`` rows. A ``varm``-wide mask on an ``obs`` plan has the
        store's shape over the restricted ``var`` axis.

        Args:
            expr: The plan whose filter is masked.

        Returns:
            A plain boolean numpy array, each missing entry ``False``, or an ``ak.Array``
            for a ragged filter, which keeps a missing element ``None``. ``None`` when no
            filter remains along the query axis, as when the filter is consumed whole as a
            restriction.
        """
        compiler, selectable = self._prepare(expr)
        _, mask = compiler.compile_clauses(selectable)
        if mask is None:
            return None
        out = mask(compiler.table)
        return out if mask.shape is ReadShape.RAGGED else fill_mask(out)

    def select_data(
        self, expr: Select
    ) -> pd.api.extensions.ExtensionArray | pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the data ``expr`` projects, restricted by its filter.

        No projection returns the primary matrix.

        Returns:
            One projection returns its read as a pandas extension array for metadata, a
            ``pd.Series`` for an axis index addressed by name or an aliased read, an array
            for a matrix read, masked where a spanning or wide filter excludes it, or an
            ``ak.Array`` for a ragged field. Several projections return an
            ``(n_entities, n_fields)`` frame.

        Raises:
            NotImplementedError: If the plan carries a ``groupby`` or a join.
            CompileError: If the filter cannot apply to the projections, or a filter on
                the query axis does not reach a projected store bound to the other axis
                (:attr:`~.CompileError.UNREACHED_PROJECTION`).
        """
        compiler, selectable = self._prepare(expr)
        return compiler.compile(selectable)(compiler.table)

    def select_table(self, expr: Select) -> AnnData:
        """Return a copy of the table restricted to the rows and fields ``expr`` selects.

        The filter's mask applies in the shape it was read in and a flat mask keeps the rows
        it selects, while a spanning, ragged, or wide mask keeps every row and masks the
        store it reads, matching :meth:`~.AnnDataEngine.select_data`. A flat filter cuts the
        table along the query axis only, so a projected ``obsm`` or ``varm`` store bound to
        the other axis rides along whole, where the data form refuses it. Fields narrow to the
        ``var`` features and ``obs`` columns the projections read; the region, instance,
        and sampleid key columns and ``uns`` are always kept. The copy is held in memory,
        and a spanning mask densifies the primary matrix and every layer.

        Raises:
            QueryMaskShapeError: If the mask is wide and no projection reads its store.
        """
        compiler, selectable = self._prepare(
            self._as_select(expr), remove_unused_categories=True
        )
        columns, mask_expr = compiler.compile_clauses(selectable)
        return _TableSelector.select_table(compiler.table, columns, mask_expr, self.axis)
