"""The AnnData backend: lowers and evaluates the query IR against AnnData.

Columns resolve and read through :mod:`~._anndata_store`; this module gives the IR its
meaning over those reads. The evaluators apply operators, connectives, and reductions in
the shape a read was made in, :class:`~.AnnDataCompiler` lowers each IR node to a
callable, and :class:`~.AnnDataEngine` runs plans against one table.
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

    Two dense reads align when their shapes broadcast; two ragged reads when their jagged
    layouts match; a ragged read beside a dense one when the dense read is a scalar or a
    flat read with one entry per ragged row. A comparison and a connective both read this
    rule, so they refuse the same pairs.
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
    """Applies a comparison operator to selected data.

    A flat or two-dimensional comparison yields a boolean ``np.ma.MaskedArray`` that is
    masked where an operand is missing (a null, a ``NaN``, or an entry an earlier subset
    hid), so it satisfies no comparison and ``not`` cannot select it. A ragged comparison
    yields an ``ak.Array`` that keeps a missing element, ``None`` or ``NaN``, ``None``. A
    no-op yields an unmasked all-True mask.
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
        """Apply an ``in`` filter to a ragged array, keeping a ``None`` element ``None``.

        An empty list matches no present element.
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
        """Apply the operator to a ragged array, returning a ragged mask.

        A stored ``NaN`` is made missing before comparing, so it stays ``None`` in the mask.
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

        A no-op gives an all-True mask. An axis index read by name compares by its values,
        like any flat column.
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
        """Compare two operands element-wise, missing where either side is missing.

        A pair with a ragged side compares through awkward and keeps a missing element
        ``None``; any other pair is masked there.

        Raises:
            CompileIncompatibleComparisonError: If the operands cannot align.
        """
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
        """Refuse a literal, or any value of a literal list, whose kind is not the field's.

        Args:
            table: The AnnData object being queried.
            expr: The Where expression being evaluated.
            column: The compiled column being compared.

        Raises:
            CompileKindMismatchError: If a value is a string and the field numeric, or the
                reverse.
        """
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
    def _kleene(
        op: LogicalOperator, left: np.ndarray | ak.Array, right: np.ndarray | ak.Array
    ) -> np.ma.MaskedArray | ak.Array:
        """Combine two masks, dense or ragged, under three-valued (Kleene) logic.

        A flat mask broadcasts across the other operand's ragged rows. The deciding value
        (``True`` for ``or``, ``False`` for ``and``) wins over a missing operand; the result
        is missing only where it is undecided and an operand is missing.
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
        """Return the axis, the column key, and the shape the operands combine to.

        The axis and shape are the broadest operand's, and the key the first column key
        found from the broadest operand down.

        Raises:
            CompileError: If the operands align to different axes, or a ragged operand
                meets a wide one.
        """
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
        """Refuse an operand whose read cannot align with the broadest operand's.

        The broadcast aligns every operand to the broadest, so that is the pair that must
        combine. The message names each operand by its column key, or by its evaluated
        layout when it has none.

        Args:
            operands: The compiled operands of a connective.
            datas: Their reads, as :func:`~.broadcast_operands` aligned them.

        Raises:
            CompileError: If a read cannot align with the broadest operand's read.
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
        """Combine the operands' masks on ``data`` under three-valued logic.

        A flat operand broadcasts across a ragged or two-dimensional one, and ``not`` keeps
        a missing entry missing.

        Raises:
            CompileError: If an operand's read cannot align with the broadest operand's.
        """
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
    """The value each reducer gives a ragged or dense row with no present value.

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
    """Reducers for dense reads."""

    @staticmethod
    def return_type(
        op: AggregateOperator, operand: _AnnDataExpr
    ) -> tuple[Literal["values", "computed", "scalar"], Literal["obs", "var"] | None]:
        """Return the type of result an aggregation produces, and the axis it aligns to.

        ``any`` and ``all`` produce a mask and every other operator a computed value. A
        ragged or wide read reduces onto its store's axis and a whole-matrix read onto the
        query axis; any other read collapses to a scalar with no axis.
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
        """Reduce ``data`` with ``op`` along the operand's alignment.

        A ragged or wide read reduces to one value per row of its store, a whole-matrix
        read to one value per entry of ``query_axis``, and any other read to a scalar. A
        missing entry (masked, a ragged ``None``, or a stored ``NaN``) is skipped, and a row
        with none present takes :attr:`~._AggEvaluator.AWK_IDENTITY`, so the result is
        never masked. A masked wide or whole-matrix read, and a flat read hidden
        throughout, take the dtype the identity promotes the reducer's to, so ``min``
        over a masked integer layer is float whether or not a row is hidden; a plain read
        keeps the reducer's dtype.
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
    """Message raised when a plan groups."""

    @staticmethod
    def refuse_groupby(plan: Select | None) -> None:
        """Reject a plan that groups, which no AnnData lowering implements.

        Raises:
            NotImplementedError: If ``plan`` carries a ``groupby``.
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
        """Refuse a filter that cannot serve the plan.

        The filter must read as a mask. When ``applying``, it must also reach every
        projection: a spanning, ragged, or wide filter reaches only projections of its own
        shape, and a wide one only its own store; a flat filter reaches a read bound to its
        axis, pinned to a position on the other axis, or spanning both. A flat filter made
        only of no-op predicates reaches every projection.

        Raises:
            CompileError: If the filter is not a mask
                (:attr:`~.CompileError.NOT_A_MASK`), or a flat filter does not reach a
                projection (:attr:`~.CompileError.UNREACHED_PROJECTION`).
            CompileIncompatibleFilterError: If a spanning, ragged, or wide filter meets a
                projection of another shape or store.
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

        A flat read carrying an alias returns as a ``pd.Series`` under that name.
        """
        if column.shape is ReadShape.RAGGED or column.label is None:
            return column
        return replace(column, fn=lambda data: pd.Series(column(data), name=column.name))

    @staticmethod
    def project(columns: tuple[_AnnDataExpr, ...]) -> _AnnDataExpr:
        """Return one artifact producing the whole projection.

        Several columns produce a frame with one column per projection, indexed by the
        positions a flat filter keeps, or a one-row frame when every projection is a scalar.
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
        """Apply a comparison, or an all-True mask when the value is a no-op.

        Raises:
            CompileError: If the operands align to different axes, or a literal value's
                kind, string or numeric, is not the compared column's; at evaluation, if
                two compared reads cannot align.
        """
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
        """Combine predicates, broadcasting flat operands into ragged and 2-D ones.

        Raises:
            CompileError: If operands align to different axes or a ragged operand meets a
                wide one; at evaluation, if an operand's read cannot align with the
                broadest operand's.
        """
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

        Args:
            expr: The plan to compile.
            applying: Whether the filter will restrict the projections, which it must then
                reach.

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
        """Project the plan's columns, or the primary matrix when it names none.

        A flat filter keeps the rows it selects and a ragged one the elements; a spanning
        or wide filter masks the entries it does not select. A missing filter entry
        selects nothing.
        """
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
    """Executes query plans against one :class:`~anndata.AnnData` table.

    Each ``select_*`` and ``on_*`` method takes a plan, refusing a bare node with
    :class:`~.QueryPlanTypeError` and a join with ``NotImplementedError``.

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

        It does when every column it reads is a column of the opposite axis's frame, named
        directly without an id column, or when its compiled mask is flat on the opposite
        axis, as a reduction over a ``varm`` store on an ``obs`` plan is.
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
        A sample the column does not carry also stands down, with a ``UserWarning``.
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

        Raises:
            NotImplementedError: If the plan carries a ``groupby``.
            CompileError: If the filter is not a mask (:attr:`~.CompileError.NOT_A_MASK`).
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
            NotImplementedError: If the plan carries a ``groupby``.
            CompileError: If the filter cannot apply to the projections, or a filter on
                the query axis does not reach a projected store bound to the other axis
                (:attr:`~.CompileError.UNREACHED_PROJECTION`).
        """
        compiler, selectable = self._prepare(expr)
        return compiler.compile(selectable)(compiler.table)

    def select_table(self, expr: Select) -> AnnData:
        """Return an in-memory copy of the table restricted to what ``expr`` selects.

        A flat filter keeps the rows it selects along the query axis, and a projected
        ``obsm`` or ``varm`` store bound to the other axis is not filtered by it, which
        :meth:`~.AnnDataEngine.select_data` refuses. A ragged filter keeps the elements it
        selects, and a spanning or wide filter masks the entries it does not select in the
        store it reads; a spanning one densifies the primary matrix and every layer. Fields
        narrow to the ``var`` features and ``obs`` columns the projections read, which also
        narrows a ``varm`` store; when ``obs`` columns narrow, the region, instance, and
        sampleid key columns are kept too, and ``uns`` is always kept.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``.
            CompileError: If the filter is not a mask (:attr:`~.CompileError.NOT_A_MASK`).
            QueryMaskShapeError: If the mask is wide and no projection reads its store.
        """
        compiler, selectable = self._prepare(
            self._as_select(expr), remove_unused_categories=True
        )
        columns, mask_expr = compiler.compile_clauses(selectable)
        return _TableSelector.select_table(compiler.table, columns, mask_expr, self.axis)
