"""The AnnData backend: lowers and evaluates the query IR against one table.

Columns resolve and read through :mod:`~._anndata_store`. The evaluators here give
operators, connectives, and reductions their meaning over those reads,
:class:`~.AnnDataCompiler` lowers each node to a callable, and :class:`~.AnnDataEngine`
runs plans.
"""

import operator
import warnings
from collections.abc import Callable, Sequence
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

from sidus.logging.exceptions import (
    CompileError,
    CompileIncompatibleComparisonError,
    CompileIncompatibleFilterError,
    CompileKindMismatchError,
)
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
    CompiledValidator,
    _AnnDataExpr,
    _AnnDataSelector,
    _KeptRows,
    _TableSelector,
    broadcast_operands,
    fill_mask,
    fill_missing,
    get_query_keys,
    is_missing,
    mask_missing,
)
from sidus.tools._query.backends._base import QueryEngine
from sidus.utils._tables import _check_awkward_compatibility, get_sampleid, get_sidus_keys
from sidus.utils._utils import _as_list


def _operands_align(left: ak.Array | np.ndarray, right: ak.Array | np.ndarray) -> bool:
    """Return whether two evaluated reads can combine element-wise.

    A comparison and a connective share this rule so they refuse the same pairs.
    """
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        try:
            np.broadcast_shapes(np.shape(left), np.shape(right))
        except ValueError:
            return False
        return True
    #
    if isinstance(left, ak.Array) and isinstance(right, ak.Array):
        return _check_awkward_compatibility([left, right])
    #
    ragged, flat = (left, right) if isinstance(left, ak.Array) else (right, left)
    return np.ndim(flat) == 0 or (np.ndim(flat) == 1 and len(flat) == len(ragged))


class _OperatorEvaluator:
    """Applies a comparison operator to a read, yielding a mask in the read's shape.

    A missing operand stays missing in the mask, masked when dense and ``None`` when
    ragged, so it satisfies no comparison and ``not`` cannot select it.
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
        """Apply an ``in`` filter to a ragged array, keeping a ``None`` element ``None``."""
        if value and isinstance(value[0], str):
            # pylint: disable=no-member, invalid-unary-operand-type
            return ak.mask(ak.str.is_in(values, value), ~ak.is_none(values, axis=1))
        mask = ak.zeros_like(values, dtype=bool)
        for val in value:
            mask = mask | (values == val)
        return mask

    @staticmethod
    def _eval_awkward(array: ak.Array, op: Operator, value: Any) -> ak.Array:
        """Apply the operator to a ragged array, returning a ragged mask.

        A stored ``NaN`` is made missing first so the mask keeps it ``None``.
        """
        array = mask_missing(array, is_missing(array))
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
        if op in (Operator.BITWISE_OR, Operator.BITWISE_AND):
            return np.not_equal(
                _OperatorEvaluator.PANDAS_OPERATORS[op](array, value), 0, dtype=bool
            )
        return _OperatorEvaluator.PANDAS_OPERATORS[op](array, value)

    @staticmethod
    def _eval_numpy(
        array: np.ndarray | ak.Array, op: Operator, value: Any
    ) -> np.ndarray | ak.Array:
        """Apply the operator with NumPy semantics; a bitwise result is tested nonzero."""
        if op in (Operator.BITWISE_OR, Operator.BITWISE_AND):
            return np.not_equal(_OperatorEvaluator.NUMPY_OPERATORS[op](array, value), 0)
        return _OperatorEvaluator.NUMPY_OPERATORS[op](array, value)

    @staticmethod
    def _mask_missing(result: Any, missing: np.ndarray) -> np.ma.MaskedArray:
        """Return ``result`` as a boolean mask, masked and ``False`` where ``missing``."""
        if isinstance(result, pd.api.extensions.ExtensionArray):  # may hold ``NA``
            result = result.to_numpy(dtype=bool, na_value=False)
        values = np.array(np.ma.getdata(result))
        values[missing] = False
        return np.ma.masked_array(values.astype(bool, copy=False), mask=missing)

    @staticmethod
    def _evaluate_singleton(
        data: Any, op: Operator, value: Any, *, is_noop: bool
    ) -> np.ndarray | ak.Array:
        """Return the mask comparing ``data`` with ``value`` under ``op``.

        An axis index read by name, a :class:`~pandas.Series`, compares by its values.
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
        return _OperatorEvaluator._mask_missing(result, is_missing(data))

    @staticmethod
    def _evaluate_pairwise(
        op: Operator, left: ak.Array | np.ndarray, right: ak.Array | np.ndarray
    ) -> ak.Array | np.ma.MaskedArray:
        """Compare two operands element-wise, missing where either side is missing."""
        if not _operands_align(left, right):
            raise CompileIncompatibleComparisonError(left, right)
        #
        left_data, right_data = (
            d if isinstance(d, ak.Array) else np.ma.getdata(d) for d in (left, right)
        )
        result = _OperatorEvaluator._eval_numpy(left_data, op, right_data)
        missing = is_missing(left) | is_missing(right)
        if any(isinstance(d, ak.Array) for d in (left, right)):
            return mask_missing(result, missing)
        return _OperatorEvaluator._mask_missing(result, missing)

    @classmethod
    def evaluate(
        cls, column: _AnnDataExpr, op: Operator, value: Any, *, is_noop: bool
    ) -> Callable[[AnnData | _KeptRows], ak.Array | np.ndarray]:
        """Return the callable comparing ``column`` with ``value`` on a table."""
        if not isinstance(value, _AnnDataExpr):
            return lambda data: _OperatorEvaluator._evaluate_singleton(
                column(data), op, value, is_noop=is_noop
            )
        return lambda data: _OperatorEvaluator._evaluate_pairwise(
            op, *broadcast_operands((column, value), (column(data), value(data)))
        )

    @staticmethod
    def check_kind(table: AnnData, expr: Where, column: _AnnDataExpr) -> None:
        """Refuse a literal, or any value of a literal list, whose kind is not the field's."""
        field = expr.column
        while isinstance(field, Alias):
            field = field.expression
        if not isinstance(field, Column) or expr.is_noop() or isinstance(expr.value, Expr):
            return
        dtype = _AnnDataSelector.dtype_from_table(table, column.column_key, shape=column.shape)
        if isinstance(dtype, pd.CategoricalDtype):
            dtype = dtype.categories.dtype
        if not (pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_string_dtype(dtype)):
            return
        refused = str if pd.api.types.is_numeric_dtype(dtype) else (Number, np.bool_)
        for item in _as_list(expr.value):
            if isinstance(item, refused):
                raise CompileKindMismatchError(column.field, refused, item)


class _LogicalEvaluator:
    """Combines compiled predicates under ``and``, ``or``, and ``not``."""

    BINARY: ClassVar[
        dict[
            LogicalOperator,
            Callable[[np.ndarray | ak.Array, np.ndarray | ak.Array], np.ndarray | ak.Array],
        ]
    ] = {LogicalOperator.AND: operator.and_, LogicalOperator.OR: operator.or_}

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
        """Return a dense mask ready to combine with a ragged one, a masked entry ``None``.

        A mask with no masked entry passes as plain data so the combination stays
        two-valued.
        """
        if not np.ma.isMaskedArray(data):
            return data
        if not np.ma.is_masked(data):
            return np.ma.getdata(data)
        return ak.mask(np.ma.getdata(data), ~np.ma.getmaskarray(data))

    @staticmethod
    def _kleene(
        op: LogicalOperator, left: np.ndarray | ak.Array, right: np.ndarray | ak.Array
    ) -> np.ma.MaskedArray | ak.Array:
        """Combine two masks under three-valued (Kleene) logic.

        The deciding value, ``True`` for ``or`` and ``False`` for ``and``, wins over a
        missing operand; the result is missing only where undecided beside a missing one.
        """
        out = _LogicalEvaluator.BINARY[op](
            fill_missing(left, value=op is not LogicalOperator.OR),
            fill_missing(right, value=op is not LogicalOperator.OR),
        )
        return mask_missing(
            out, (is_missing(left) | is_missing(right)) & (out != (op is LogicalOperator.OR))
        )

    @staticmethod
    def get_keys(
        operands: tuple[_AnnDataExpr, ...],
    ) -> tuple[Literal["obs", "var"] | None, str | None, ReadShape]:
        """Return the broadest operand's axis and shape, and the first column key found."""
        CompiledValidator.check_mixed_axis(operands)
        #
        ordered = sorted(operands, key=lambda operand: operand.shape, reverse=True)
        shapes = [operand.shape for operand in ordered]
        #
        if ReadShape.RAGGED in shapes and ReadShape.WIDE in shapes:
            raise CompileError(
                CompileError.MIXED_SOURCE,
                (ordered[0].column_key, ordered[shapes.index(ReadShape.WIDE)].column_key),
            )
        #
        fields = [operand.column_key for operand in ordered if operand.column_key is not None]
        return ordered[0].axis, next(iter(fields), None), shapes[0]

    @staticmethod
    def check_alignment(operands: tuple[_AnnDataExpr, ...], datas: Sequence[Any]) -> None:
        """Refuse an operand whose broadcast read cannot align with the broadest operand's.

        Every operand aligns to the broadest, so that is the pair that must combine.
        """
        pairs = list(zip(operands, datas, strict=True))
        broadest, anchor = max(pairs, key=lambda pair: pair[0].shape)
        for operand, out in pairs:
            if operand is not broadest and not _operands_align(anchor, out):
                names = (
                    _LogicalEvaluator._name(broadest, anchor),
                    _LogicalEvaluator._name(operand, out),
                )
                raise CompileError(CompileError.MIXED_SOURCE, names)

    @staticmethod
    def _name(operand: _AnnDataExpr, out: Any) -> str:
        """Return the operand's column key, or its evaluated layout when it has none."""
        return (
            CompileError.layout_of(out) if operand.column_key is None else operand.column_key
        )

    @staticmethod
    def evaluate(data: Any, op: LogicalOperator, operands: tuple[_AnnDataExpr, ...]) -> Any:
        """Combine the operands' masks on ``data``, three-valued where any can be missing."""
        if op is LogicalOperator.NOT:
            return ~operands[0](data)
        #
        datas = broadcast_operands(operands, [operand(data) for operand in operands])
        _LogicalEvaluator.check_alignment(operands, datas)
        ragged = [d for d in datas if isinstance(d, ak.Array)]
        #
        if not ragged:
            return reduce(lambda a, b: _LogicalEvaluator._kleene(op, a, b), datas)
        #
        # Beside a ragged operand, every operand combines three-valued once any carries an
        # option type; a flat one broadcasts across the ragged rows.
        datas = [_LogicalEvaluator._as_awkward(d) for d in datas]
        if any(map(_LogicalEvaluator._is_option_typed, datas)):
            return reduce(lambda a, b: _LogicalEvaluator._kleene(op, a, b), datas)
        return reduce(_LogicalEvaluator.BINARY[op], datas)


class _AggEvaluator:
    """Reduces a compiled read with an aggregate operator."""

    AWK_AGG: ClassVar[dict[AggregateOperator, Callable[..., ak.Array]]] = {
        AggregateOperator.ANY: ak.any,
        AggregateOperator.ALL: ak.all,
        AggregateOperator.MEAN: ak.mean,
        AggregateOperator.SUM: ak.sum,
        AggregateOperator.COUNT: ak.count,
        AggregateOperator.MIN: ak.min,
        AggregateOperator.MAX: ak.max,
    }
    AWK_IDENTITY: ClassVar[dict[AggregateOperator, bool | int | float]] = {
        AggregateOperator.ANY: False,
        AggregateOperator.ALL: False,
        AggregateOperator.MEAN: np.nan,
        AggregateOperator.SUM: 0,
        AggregateOperator.COUNT: 0,
        AggregateOperator.MIN: np.nan,
        AggregateOperator.MAX: np.nan,
    }
    """The value a row with no present value takes.

    A ``NaN`` identity promotes an integer result to float.
    """
    NUMPY_AGG: ClassVar[dict[AggregateOperator, Callable[..., np.ndarray]]] = {
        AggregateOperator.ANY: np.any,
        AggregateOperator.ALL: np.all,
        AggregateOperator.MEAN: np.mean,
        AggregateOperator.SUM: np.sum,
        AggregateOperator.COUNT: lambda data, axis=None: np.count_nonzero(
            ~is_missing(data), axis=axis
        ),
        AggregateOperator.MIN: np.min,
        AggregateOperator.MAX: np.max,
    }

    @staticmethod
    def return_type(
        op: AggregateOperator, operand: _AnnDataExpr
    ) -> tuple[Literal["values", "computed", "scalar"], Literal["obs", "var"] | None]:
        """Return the return type an aggregation produces and the axis it aligns to."""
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
        """Reduce ``data`` with ``op`` along the operand's alignment, never masked.

        A result numpy returns masked, from a masked wide or whole-matrix read or a flat
        read hidden throughout, takes the dtype the identity promotes the reducer's to; a
        plain read keeps the reducer's dtype.
        """
        identity = _AggEvaluator.AWK_IDENTITY[op]
        missing = is_missing(data)
        if isinstance(data, ak.Array):
            data = mask_missing(data, missing)
            out = _AggEvaluator.AWK_AGG[op](data, axis=1, mask_identity=True)
            return ak.to_numpy(ak.fill_none(out, value=identity))
        if missing.any():
            data = mask_missing(data, missing)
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
    """Validates a plan's filter against its projections and builds the projection."""

    REFUSE_GROUPBY: ClassVar[str] = (
        "'groupby' expressions are not yet supported (grouping on %s). "
        "Reduce with an aggregation instead, or group the projected data beforehand."
    )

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
        """Refuse a filter that is no mask or, when ``applying``, misses a projection.

        A spanning, ragged, or wide filter reaches only a projection of its own shape, and
        a wide one only its own store; a flat filter reaches a read on its axis, pinned on
        the other axis, or spanning both, and reaches everything when it is all no-ops.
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
            if mask.shape is not ReadShape.FLAT and not (
                column.shape is mask.shape
                and (mask.shape is not ReadShape.WIDE or column.column_key == mask.column_key)
            ):
                raise CompileIncompatibleFilterError(
                    name, column.shape, column.column_key, mask.shape, mask.column_key
                )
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
        """Return a single column as its own projection.

        A flat read with an alias becomes a :class:`~pandas.Series` named by it.
        """
        if column.shape is not ReadShape.FLAT or column.label is None:
            return column
        return replace(column, fn=lambda data: pd.Series(column(data), name=column.name))

    @staticmethod
    def project(columns: tuple[_AnnDataExpr, ...]) -> _AnnDataExpr:
        """Return one artifact producing the projection, a frame when there are several."""
        if len(columns) == 1:
            return _SelectEvaluator._project_single_column(columns[0])
        names = [column.name for column in columns]

        def _frame(data: AnnData | _KeptRows) -> pd.DataFrame:
            """Read every column into a frame, indexed by the positions a filter kept."""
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
        """Lower a column to a callable reading the data it addresses from a table."""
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
        """Apply a comparison, or an all-True mask when the value is a no-op."""
        column = self.compile(expr.column)
        op, value, is_noop = expr.operator, expr.value, expr.is_noop()
        right = self.compile(value) if isinstance(value, Expr) else value
        operands = (column, right) if isinstance(right, _AnnDataExpr) else (column,)
        #
        CompiledValidator.check_mixed_axis(operands)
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
        )

    def compile_logical(self, expr: Logical) -> _AnnDataExpr:
        """Combine predicates, broadcasting flat operands into ragged and 2-D ones."""
        operands = tuple(self.compile(operand) for operand in expr.operands)
        axes, column_key, shape = _LogicalEvaluator.get_keys(operands)
        op = expr.operator
        #
        return _AnnDataExpr(
            fn=lambda data: _LogicalEvaluator.evaluate(data, op, operands=operands),
            column_key=column_key,
            axis=axes,
            return_type=CompiledValidator.compiled_return_type(operands),
            query_axis=operands[0].query_axis if shape is ReadShape.FLAT else self.axis,
            shape=shape,
        )

    def compile_agg(self, expr: Agg) -> _AnnDataExpr:
        """Reduce an expression by one dimension to a :attr:`~.ReadShape.FLAT` result.

        A reduction that keeps an axis aligns to it, which for a ragged or wide read may be
        the axis opposite the plan's.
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
        """Compile a plan's projections and filter together.

        ``applying`` means the filter will restrict the projections, so it must reach them.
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
        """Project the plan's columns, filtered, or the primary matrix when it names none."""
        if not expr.column:
            expr = expr.model_copy(update={"column": (Column(),)})
        columns, mask = self.compile_clauses(expr, applying=True)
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
        return replace(
            projected,
            fn=lambda data: np.ma.masked_array(projected(data), mask=~fill_mask(mask(data))),
        )


class AnnDataEngine(QueryEngine[AnnData, _AnnDataExpr]):
    """Executes query plans against one :class:`~anndata.AnnData` table."""

    def __init__(self, data: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS) -> None:
        self.data = data
        self.axis = axis
        self._compiler = AnnDataCompiler(data, axis=axis)

    @staticmethod
    def _filters(selectable: Select, column: str) -> bool:
        """Return whether the filter of ``selectable`` reads ``column``."""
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
        """Return whether ``conjunct`` aligns to the axis opposite the plan's.

        A column of the opposite frame is detected by name, since compiling it on the
        plan's axis is refused; any other conjunct is judged by its compiled mask.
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

        Returns the compiler over the restricted table, or this engine's when nothing is
        cut, and the plan holding the remaining conjuncts.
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
        """Return ``expr`` constrained to ``sampleid`` by the sample column, when it can."""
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
        """Return ``expr`` constrained to the element ``region`` through the region key."""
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
        """Return the filter's mask over the relation the plan runs on, or ``None``.

        A restriction cuts that relation first, so the mask has the shape of the matrix
        :meth:`~.AnnDataEngine.select_data` returns for the same plan. A dense mask is
        filled, a missing entry ``False``; a ragged one keeps a missing element ``None``.
        ``None`` when the restriction consumed the whole filter.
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

        One projection returns its read as the store holds it; several return a frame.
        """
        compiler, selectable = self._prepare(expr)
        return compiler.compile(selectable)(compiler.table)

    def select_table(self, expr: Select) -> AnnData:
        """Return an in-memory copy of the table restricted to what ``expr`` selects.

        The filter need not reach every projection, since a store bound to the other axis
        is copied unfiltered; see :meth:`~._TableSelector.select_table`.
        """
        compiler, selectable = self._prepare(
            self._as_select(expr), remove_unused_categories=True
        )
        columns, mask_expr = compiler.compile_clauses(selectable)
        return _TableSelector.select_table(compiler.table, columns, mask_expr, self.axis)
