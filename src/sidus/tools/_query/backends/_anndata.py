"""The AnnData backend: lowers and evaluates the query IR against AnnData.

Columns resolve and read through :mod:`~._anndata_store`; this module gives the IR its
meaning over those reads. The evaluators apply operators, connectives, and reductions in
the shape a read was made in, :class:`~.AnnDataCompiler` lowers each IR node to a
callable, and :class:`~.AnnDataEngine` runs plans against one table.
"""

import operator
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
    get_query_keys,
)
from sidus.tools._query.backends._base import QueryEngine
from sidus.utils._tables import _check_awkward_compatibility, get_sampleid, get_sidus_keys
from sidus.utils._utils import _as_list


class _OperatorEvaluator:
    """Applies a comparison operator to selected data."""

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
    def _eval_numpy(
        array: np.ndarray | ak.Array, op: Operator, value: Any
    ) -> np.ndarray | ak.Array:
        """Apply the operator with NumPy semantics; a bitwise result is tested nonzero."""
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
        """Apply the operator to a ragged array, returning a ragged mask."""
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

    @staticmethod
    def evaluate(
        data: Any, op: Operator, value: Any, *, is_noop: bool
    ) -> np.ndarray | ak.Array:
        """Return the mask ``op`` against ``value`` gives on ``data``, all-True for a no-op."""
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
    ) -> ak.Array | np.ndarray:
        """Compare two evaluated operands element-wise."""
        (left, left_type), (right, right_type) = (
            (_op, ak.Array) if isinstance(_op, ak.Array) else (np.asarray(_op), np.ndarray)
            for _op in (left, right)
        )
        if at is not None:
            left, right = (
                np.expand_dims(d, at) if t is np.ndarray and d.ndim == 1 else d
                for d, t in ((left, left_type), (right, right_type))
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
        at = 1 if shape is ReadShape.WIDE or column.query_axis == AnnDataCONST.OBS else 0
        return lambda data: _OperatorEvaluator._evaluate_pairwise(
            column(data), op, value(data), at=at
        )


class _LogicalEvaluator:
    """Evaluate logical expressions in the context of an AnnData object."""

    BINARY: ClassVar[
        dict[
            LogicalOperator,
            Callable[[np.ndarray | ak.Array, np.ndarray | ak.Array], np.ndarray | ak.Array],
        ]
    ] = {
        LogicalOperator.AND: operator.and_,
        LogicalOperator.OR: operator.or_,
    }
    """Element-wise combiners for the binary logical operators."""

    @staticmethod
    def _is_option_typed(data: np.ndarray | ak.Array) -> bool:
        """Return whether ``data`` is a ragged mask that can hold a missing value."""
        if not isinstance(data, ak.Array):
            return False
        layout = data.layout
        while not layout.is_option and layout.is_list:
            layout = layout.content
        return layout.is_option

    @staticmethod
    def _kleene(
        op: LogicalOperator, left: np.ndarray | ak.Array, right: np.ndarray | ak.Array
    ) -> ak.Array:
        """Combine two masks under three-valued (Kleene) logic.

        A flat mask is never missing and broadcasts across the other operand's ragged rows.
        The deciding value (``True`` for ``or``, ``False`` for ``and``) wins over a missing
        operand; the result is missing only where it is undecided and an operand is missing.
        """
        decider = op is LogicalOperator.OR
        combine = _LogicalEvaluator.BINARY[op]
        out = combine(ak.fill_none(left, not decider), ak.fill_none(right, not decider))
        known = ~ak.is_none(left, axis=-1) & ~ak.is_none(right, axis=-1)
        return ak.mask(out, (out == decider) | known)

    @staticmethod
    def get_keys(
        operands: tuple[_AnnDataExpr, ...],
    ) -> tuple[Literal["obs", "var"] | None, str | None, ReadShape]:
        """Return the axis, the key, and the shape the operands combine to."""
        axes = {o.query_axis if o.shape is ReadShape.FLAT else o.axis for o in operands} - {
            None
        }
        if len(axes) > 1:
            raise CompileError(CompileError.MIXED_AXIS, tuple(sorted(axes)))
        ordered = sorted(operands, key=lambda operand: operand.shape, reverse=True)
        shapes = [operand.shape for operand in ordered]
        if ReadShape.RAGGED in shapes and ReadShape.WIDE in shapes:
            wide = ordered[shapes.index(ReadShape.WIDE)]
            raise CompileError(
                CompileError.MIXED_SOURCE, (ordered[0].column_key, wide.column_key)
            )
        fields = [operand.column_key for operand in ordered if operand.column_key is not None]
        return ordered[0].axis, next(iter(fields), None), shapes[0]

    @staticmethod
    def evaluate(data: Any, op: LogicalOperator, operands: tuple[_AnnDataExpr, ...]) -> Any:
        """Apply the operator to operands, dispatching on the container type."""
        if op is LogicalOperator.NOT:
            return ~operands[0](data)
        #
        datas = [operand(data) for operand in operands]
        shape = max(operand.shape for operand in operands)
        if shape in (ReadShape.SPANNING, ReadShape.WIDE):
            _check = shape is ReadShape.WIDE or operands[0].query_axis == AnnDataCONST.OBS
            at = 1 if _check else 0
            datas = [np.expand_dims(d, at) if np.ndim(d) == 1 else d for d in datas]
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
        # Every operand combines three-valued once a ragged one carries an option type; a
        # flat one takes part as a never-missing operand broadcast across the ragged rows.
        if any(map(_LogicalEvaluator._is_option_typed, ragged)):
            return reduce(lambda a, b: _LogicalEvaluator._kleene(op, a, b), datas)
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
    #
    AWK_IDENTITY: ClassVar[dict[AggregateOperator, bool | int | float]] = {
        AggregateOperator.ANY: False,
        AggregateOperator.ALL: False,
        AggregateOperator.MEAN: np.nan,
        AggregateOperator.SUM: 0,
        AggregateOperator.COUNT: 0,
        AggregateOperator.MIN: np.nan,
        AggregateOperator.MAX: np.nan,
    }
    """The value a ragged row with no present values reduces to, per reducer.

    The reducers run identity-masked, so such a row is ``None`` until filled with this;
    a ``NaN`` fill promotes an integer result to float.
    """
    #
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
        """Return the type of result an aggregation produces, and its axis."""
        reduces_to_mask = op in (AggregateOperator.ANY, AggregateOperator.ALL)
        return_type = QueryCONST.VALUES if reduces_to_mask else QueryCONST.COMPUTED
        if operand.shape is ReadShape.RAGGED:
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
    ) -> np.ndarray | np.ma.MaskedArray | np.generic:
        """Reduce ``data`` with ``op``, dispatching on the operand's alignment."""
        if isinstance(data, ak.Array):
            out = _AggEvaluator.AWK_AGG[op](data, axis=1, mask_identity=True)
            return ak.to_numpy(ak.fill_none(out, value=_AggEvaluator.AWK_IDENTITY[op]))
        if operand_shape is ReadShape.SPANNING and operand_return_type == QueryCONST.VALUES:
            over = 1 if query_axis == AnnDataCONST.OBS else 0
            return _AggEvaluator.NUMPY_AGG[op](data, axis=over)
        return _AggEvaluator.NUMPY_AGG[op](data)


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
        """Raise if the plan's filter cannot serve its use."""
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, (plan.where.kind, mask.return_type))
        if not applying:
            return
        #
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
            query_axis=self.axis,
            shape=shape,
        )

    def compile_agg(self, expr: Agg) -> _AnnDataExpr:
        """Reduce an expression by one dimension to a ``FLAT`` result."""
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
            return replace(projected, fn=lambda data: projected(data)[mask(data)])
        if mask.shape in (ReadShape.SPANNING, ReadShape.WIDE):
            return replace(
                projected,
                fn=lambda data: np.ma.masked_array(
                    projected(data), mask=~np.asarray(mask(data), dtype=bool)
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

    def _as_select(self, expr: Expr) -> Select:
        """Return ``expr`` as a :class:`~.Select`, refusing a relational join."""
        selectable = expr if isinstance(expr, Select) else Select.model_validate(expr)
        self._compiler.refuse_join(selectable)
        return selectable

    def _append_filter(
        self,
        selectable: Select,
        column: str | None,
        value: str | None,
        possible_values: list[str],
    ) -> Select:
        """Return ``selectable`` with ``column`` equal to ``value`` anded onto its filter."""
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
        """Return ``expr`` constrained to ``sampleid`` through the table's sample column."""
        selectable = self._as_select(expr)
        sample_key = get_sidus_keys(self.data)[2]
        #
        return self._append_filter(
            selectable, sample_key, sampleid, _as_list(get_sampleid(self.data))
        )

    def on_region(self, expr: Expr, region: str | None = None) -> Select:
        """Return ``expr`` constrained to the element ``region`` through the region key."""
        selectable = self._as_select(expr)
        attrs = self.data.uns.get(TableModel.ATTRS_KEY) or {}
        region_key = attrs.get(TableModel.REGION_KEY_KEY)
        #
        return self._append_filter(
            selectable, region_key, region, _as_list(attrs.get(TableModel.REGION_KEY))
        )

    def compile(self, expr: Expr) -> _AnnDataExpr:
        """Lower ``expr`` against this engine's table into a reusable artifact."""
        return self._compiler.compile(expr)

    def execute(
        self, expr: Expr | _AnnDataExpr, data: AnnData | None = None
    ) -> pd.api.extensions.ExtensionArray | pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Compile ``expr`` and run it against ``data``, defaulting to this table."""
        compiled = self._compiler.compile(expr) if isinstance(expr, Expr) else expr
        return compiled(self.data if data is None else data)

    def select_masks(self, expr: Expr) -> pd.Series | ak.Array | np.ndarray | None:
        """Return the filter's mask in the shape it was read in, or ``None`` without one."""
        compiler, selectable = self._prepare(expr)
        _, mask = compiler.compile_clauses(selectable)
        return None if mask is None else mask(compiler.table)

    def select_data(
        self, expr: Expr
    ) -> pd.api.extensions.ExtensionArray | pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the data ``expr`` projects, restricted by its filter.

        Args:
            expr: The selection to evaluate, No projection returns the primary matrix.

        Returns:
            One projection returns its read as a pandas extension array for metadata, a
            ``pd.Series`` for an axis index addressed by name or an aliased read, an array
            for a matrix read, masked where a spanning or wide filter excludes it, or an
            ``ak.Array`` for a ragged field. Several projections return an
            ``(n_entities, n_fields)`` frame.

        Raises:
            NotImplementedError: If the plan carries a ``groupby`` or a join.
            CompileError: If the filter cannot apply to the projections.
        """
        compiler, selectable = self._prepare(expr)
        return compiler.compile(selectable)(compiler.table)

    def select_table(self, expr: Expr) -> AnnData:
        """Return a copy of the table restricted to the rows and fields ``expr`` selects.

        The filter's mask applies in the shape it was read in and a flat mask keeps the rows
        it selects, while a spanning, ragged, or wide mask keeps every row and masks the
        store it reads, matching :meth:`~.AnnDataEngine.select_data`. Fields narrow to the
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
