"""The AnnData backend: lowers and evaluates the query IR against one table.

Columns resolve and read through :mod:`~._anndata_store`. The evaluators here give
operators, connectives, and reductions their meaning over those reads, and a grouped plan
nests each read by group so the same reducer serves it. :class:`~.AnnDataCompiler` lowers
each node to a callable, and :class:`~.AnnDataEngine` runs plans.
"""

import operator
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import replace
from functools import reduce
from numbers import Number
from typing import Any, ClassVar, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData, settings
from anndata import acc as ad
from scipy.sparse import coo_array, csr_array, issparse, sparray, spmatrix

from sidus.logging.exceptions import (
    CompileError,
    CompileIncompatibleComparisonError,
    CompileIncompatibleFilterError,
    CompileKindMismatchError,
)
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools._query._compiler import BaseQueryCompiler
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    Logical,
    Predicate,
    Select,
    Where,
)
from sidus.tools._query._types import AggregateOperator, LogicalOperator, Operator, ReadShape
from sidus.tools._query._utils import conjuncts, grouped_projections, walk_filtered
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
from sidus.tools._query.backends._groupby_utils import (
    compile_keys,
    finish_groups,
    refuse_key,
)
from sidus.utils._tables import (
    _check_awkward_compatibility,
    _get_table_keys,
    get_sampleid,
    get_sidus_keys,
)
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
                ordered[0].column_key,
                ordered[shapes.index(ReadShape.WIDE)].column_key,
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
                raise CompileError(
                    CompileError.MIXED_SOURCE,
                    _LogicalEvaluator._name(broadest, anchor),
                    _LogicalEvaluator._name(operand, out),
                )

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
    def reduce_lists(data: ak.Array, op: AggregateOperator) -> np.ndarray:
        """Reduce each list of ``data`` with ``op``, a list with no present value the identity.

        The one reducer of a list axis: the ragged axis of an ungrouped read and the group
        axis the group step nests. A ``NaN`` element is missing.
        """
        out = _AggEvaluator.AWK_AGG[op](
            mask_missing(data, is_missing(data)), axis=1, mask_identity=True
        )
        return ak.to_numpy(ak.fill_none(out, value=AggregateOperator.ident(op)))

    @staticmethod
    def evaluate(
        data: Any,
        op: AggregateOperator,
        operand_shape: ReadShape,
        operand_return_type: Literal["values", "computed", "scalar"],
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> np.ndarray | np.generic:
        """Reduce ``data`` with ``op`` along the operand's alignment, never masked.

        A ragged read reduces per list through :meth:`~._AggEvaluator.reduce_lists`. A
        result numpy returns masked, from a masked wide or whole-matrix read or a flat read
        hidden throughout, takes the dtype the identity promotes the reducer's to; a plain
        read keeps the reducer's dtype.
        """
        if isinstance(data, ak.Array):
            return _AggEvaluator.reduce_lists(data, op)
        identity = AggregateOperator.ident(op)
        missing = is_missing(data)
        data = mask_missing(data, missing) if missing.any() else data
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

    @staticmethod
    def validate_mask_query(
        plan: Select,
        columns: tuple[_AnnDataExpr, ...],
        mask: _AnnDataExpr,
        *,
        applying: bool = False,
    ) -> None:
        """Refuse a filter that is no mask or, when ``applying``, misses a column.

        A spanning, ragged, or wide filter reaches only a column of its own shape, and a
        wide one only its own store; a flat filter reaches a read on its axis, pinned on the
        other axis, or spanning both, and reaches everything when it is all no-ops.
        """
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, plan.where.kind, mask.return_type)
        if not applying:
            return
        #
        filters = not all(
            isinstance(conjunct, Where) and conjunct.is_noop()
            for conjunct in conjuncts(plan.where)
        )
        for column in columns:
            if mask.shape is not ReadShape.FLAT and not (
                column.shape is mask.shape
                and (mask.shape is not ReadShape.WIDE or column.column_key == mask.column_key)
            ):
                raise CompileIncompatibleFilterError(
                    column.display_name,
                    column.shape,
                    column.column_key,
                    mask.shape,
                    mask.column_key,
                )
            if (
                filters
                and mask.shape is ReadShape.FLAT
                and column.index is None
                and column.axis not in (None, mask.query_axis)
            ):
                raise CompileError(
                    CompileError.UNREACHED_PROJECTION,
                    mask.query_axis,
                    column.display_name,
                    column.axis,
                    column.axis,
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
        for at, column in enumerate(columns):
            if column.shape is not ReadShape.FLAT:
                beside = columns[1] if at == 0 else columns[0]
                raise CompileError(
                    CompileError.NON_FLAT_BESIDE,
                    column.display_name,
                    column.shape,
                    beside.display_name,
                )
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


class _GroupEvaluator:
    """Judges one grouped plan's compiled reads and reduces each operand per group.

    A grouped reduction is a segmented reduction, and a ragged list axis is one: the group
    step re-nests the kept rows so axis 0 is the group and axis 1 its members, then
    :meth:`~._AggEvaluator.reduce_lists` gives every reducer its grouped meaning. A sparse
    block cannot nest without densifying, so it reduces from its stored triplets instead.
    The key reads number the groups first (:meth:`~._GroupEvaluator.flat_key_codes`).

    Args:
        keys: The grouping clause's artifact, returning each key's values by key column and
            carrying each key's compiled read in ``reads``.
        operands: Each reduction's operand read, carrying its operator and output label, in
            projection order.
        mask: The compiled filter, or ``None`` for an unfiltered plan.
        block_names: The block operand's column names in store order, ``None`` when every
            operand is flat or ragged.
        hides: What the filter hides of the block, as a mask over the table for a dense
            block's entries or over a sparse block's stored values. ``None`` when the filter
            drops rows instead, or reads a sparse block by anything other than its own
            values against literals.
    """

    def __init__(
        self,
        keys: _AnnDataExpr,
        operands: tuple[_AnnDataExpr, ...],
        mask: _AnnDataExpr | None,
        block_names: list[Any] | None = None,
        hides: Callable[[Any], np.ndarray] | None = None,
    ) -> None:
        self.keys = keys
        self.operands = operands
        self.mask = mask
        self.block_at = _GroupEvaluator.block_position(operands)
        self.block_names = block_names
        self.hides = hides

    @property
    def reducers(self) -> dict[Hashable, AggregateOperator]:
        """Each reduced column's operator by label, a block's for each of its columns."""
        reducers = {}
        for at, read in enumerate(self.operands):
            names = self.block_names if at == self.block_at else [read.label]
            reducers.update(dict.fromkeys(names, read.operator))
        return reducers

    @staticmethod
    def block_position(operands: Sequence[_AnnDataExpr]) -> int | None:
        """Return the position of the first spanning or wide read in ``operands``, if any."""
        return next(
            (at for at, read in enumerate(operands) if read.shape.is_block),
            None,
        )

    @staticmethod
    def flat_key_codes(reads: Mapping[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
        """Return each row's group code and the key relation of the observed groups.

        Codes number the groups in first-seen order; a row with any key missing takes
        ``-1`` and names no group. The key relation holds one row per group, in code
        order, each key column in its source dtype.

        Args:
            reads: Each key's read over the kept rows, by output label, in key order.
        """
        columns = {
            label: pd.Series(read.array if isinstance(read, pd.Series) else read)
            for label, read in reads.items()
        }
        codes = None
        for column in columns.values():
            own, uniques = pd.factorize(column, use_na_sentinel=True)
            if codes is None:
                codes = own
                continue
            # a composite key is one group per observed tuple, missing when any part is
            pairs = np.where((codes < 0) | (own < 0), -1, codes * len(uniques) + own)
            codes = np.full(len(pairs), -1)
            codes[pairs >= 0] = pd.factorize(pairs[pairs >= 0])[0]
        #
        kept = np.flatnonzero(codes >= 0)
        rows = kept[np.unique(codes[kept], return_index=True)[1]]
        relation = pd.DataFrame(
            {
                label: column.iloc[rows].reset_index(drop=True)
                for label, column in columns.items()
            }
        )
        return codes, relation

    @staticmethod
    def record_counts(values: ak.Array) -> np.ndarray:
        """Return each row's record count, ``0`` for a row that is missing as a whole."""
        return ak.to_numpy(ak.fill_none(ak.num(values, axis=1), 0))

    @staticmethod
    def records(values: Any, counts: np.ndarray) -> Any:
        """Return a read at record grain, repeating a flat read over its row's ``counts`` records.

        A ragged read flattens into a nullable array, a ``None`` record missing.
        """
        if not isinstance(values, ak.Array):
            return values.repeat(counts)
        flat = ak.to_numpy(ak.flatten(values, axis=1), allow_missing=True)
        out = pd.array(np.ma.getdata(flat))
        out[np.ma.getmaskarray(flat)] = pd.NA
        return out

    @staticmethod
    def _members(values: Any) -> np.ma.MaskedArray:
        """Return a read as the members it contributes, masked where missing.

        A floating read is ``float64``, so a large group's sum does not round. A read that
        is not numeric or boolean, a string or categorical column, contributes its presence
        alone, since ``count`` is the one reducer that reads it.
        """
        if isinstance(values, ak.Array):
            values = ak.to_numpy(values, allow_missing=True)
        elif isinstance(values, pd.api.extensions.ExtensionArray):
            dtype = getattr(values.dtype, "numpy_dtype", None)
            data = (
                np.zeros(len(values), dtype=np.int8)
                if dtype is None
                else values.to_numpy(dtype=dtype, na_value=0)
            )
            values = np.ma.masked_array(data, mask=is_missing(values))
        members = mask_missing(values, is_missing(values))
        dtype = np.ma.getdata(members).dtype
        if np.issubdtype(dtype, np.floating):
            return members.astype(np.float64)
        if dtype.kind not in "biu":
            zeros = np.zeros(members.shape, dtype=np.int8)
            return np.ma.masked_array(zeros, mask=np.ma.getmaskarray(members))
        return members

    @staticmethod
    def regroup(values: Any, codes: np.ndarray, n_groups: int) -> ak.Array:
        """Re-nest a read so axis 0 is the group and axis 1 its members, in code order.

        A row naming no group (code ``-1``) is dropped. A ragged read pools its records as
        members; a flat read, a record-grain read, or a dense block contributes one member
        per row, a block's member being its row of columns. A missing entry is ``None``.
        """
        if isinstance(values, pd.Series):
            values = values.array
        rows = np.flatnonzero(codes >= 0)
        rows = rows[np.argsort(codes[rows], kind="stable")]
        values, weights = values[rows], None
        if isinstance(values, ak.Array) and values.ndim > 1:
            weights = _GroupEvaluator.record_counts(values)
            values = ak.flatten(values, axis=1)
        counts = np.bincount(codes[rows], weights=weights, minlength=n_groups)
        members = ak.from_numpy(_GroupEvaluator._members(values))
        return ak.unflatten(members, counts.astype(np.int64), axis=0)

    @staticmethod
    def _sparse_sums(
        kept: coo_array, groups: np.ndarray, present: np.ndarray, op: AggregateOperator
    ) -> np.ndarray:
        """Return each cell's ``sum`` through a group-indicator matmul, or its ``mean``.

        The matmul accumulates in its output dtype, so a floating block sums in ``float64``
        and a narrow float does not round. A cell with no present entry has no ``mean``.
        """
        dtype = np.float64 if np.issubdtype(kept.dtype, np.floating) else np.int64
        indicator = coo_array(
            (np.ones(len(groups), dtype=dtype), (groups, np.arange(len(groups)))),
            shape=(present.shape[0], len(groups)),
        )
        reduced = (indicator.tocsr() @ kept.astype(dtype).tocsr()).tocoo()
        sums = np.zeros(present.shape, dtype=dtype)
        sums[reduced.row, reduced.col] = reduced.data
        if op is AggregateOperator.SUM:
            return sums
        return np.divide(sums, present, out=np.full(present.shape, np.nan), where=present > 0)

    @staticmethod
    def _sparse_truths(
        kept: coo_array, groups: np.ndarray, present: np.ndarray, op: AggregateOperator
    ) -> np.ndarray:
        """Return each cell's ``any`` or ``all`` from its scattered true entries.

        An implicit zero is false, so a cell is ``all`` when its true entries number its
        present count, and is neither ``any`` nor ``all`` with no present entry.
        """
        trues = np.zeros(present.shape, dtype=np.int64)
        np.add.at(trues, (groups[kept.row], kept.col), kept.data.astype(bool))
        if op is AggregateOperator.ANY:
            return trues > 0
        return (trues == present) & (present > 0)

    @staticmethod
    def _sparse_extremes(
        kept: coo_array, groups: np.ndarray, zeros: np.ndarray, op: AggregateOperator
    ) -> np.ndarray:
        """Return each cell's ``min`` or ``max`` from its scattered kept entries.

        A cell with a present implicit zero counts zero among its values; a cell with no
        present entry is ``NaN``.
        """
        out = np.full(zeros.shape, np.nan)
        ufunc = np.fmin if op is AggregateOperator.MIN else np.fmax
        ufunc.at(out, (groups[kept.row], kept.col), kept.data.astype(float))
        return np.where(zeros > 0, ufunc(out, 0.0), out)

    @staticmethod
    def row_route(
        values: Any,
        counts: np.ndarray | None,
        codes: np.ndarray,
        op: AggregateOperator,
        n_groups: int,
    ) -> np.ndarray:
        """Return a flat or ragged operand's reduced column.

        ``counts`` are each row's records under a ragged key, over which the operand is
        repeated, and ``None`` without one.
        """
        if counts is not None:
            values = _GroupEvaluator.records(values, counts)
        nested = _GroupEvaluator.regroup(values, codes, n_groups)
        return _AggEvaluator.reduce_lists(nested, op)

    def _sparse_accounts(
        self, values: spmatrix | sparray, codes: np.ndarray, n_groups: int
    ) -> tuple[coo_array, np.ndarray, np.ndarray, np.ndarray]:
        """Account for a sparse block per group and column from its stored triplets.

        Returns the kept triplets over the rows naming a group, each such row's group, and
        each cell's present count and present implicit zeros. A stored ``NaN`` is hidden, as
        is each stored value the hiding rule marks, and every implicit zero when it marks
        zero. A cell's present count, its stored entries and implicit zeros the filter does
        not hide, is its ``count``.
        """
        rows = np.flatnonzero(codes >= 0)
        groups = codes[rows]
        triplets = csr_array(values)[rows].tocoo()
        cells = (groups[triplets.row], triplets.col)
        stored = np.zeros((n_groups, triplets.shape[1]), dtype=np.int64)
        np.add.at(stored, cells, 1)
        # a cell's implicit zeros are its group's rows that store nothing in its column
        zeros = np.bincount(groups, minlength=n_groups)[:, None] - stored
        hidden = pd.isna(triplets.data)
        if self.hides is not None:
            hidden |= self.hides(triplets.data)
            if self.hides(np.zeros(1, dtype=triplets.data.dtype))[0]:
                zeros = np.zeros_like(zeros)
        present = stored + zeros
        np.subtract.at(present, cells, hidden)
        keep = ~hidden
        kept = coo_array(
            (triplets.data[keep], (triplets.row[keep], triplets.col[keep])),
            shape=triplets.shape,
        )
        return kept, groups, present, zeros

    def _accepts_block(self, plan: Select, axis: Literal["obs", "var"]) -> bool:
        """Return whether the block operand has the one shape the group step reduces.

        A block is accepted when it is the plan's one block, reduced without an alias under
        flat keys, on the plan's ``axis``, its column names repeating no key or reduced
        label.
        """
        block = self.operands[self.block_at]
        reduction = [c for c in plan.column if isinstance(c.bare, Agg)][self.block_at]
        blocks = [r for r in self.operands if r.shape.is_block]
        labels = list(grouped_projections(plan))
        for at, read in enumerate(self.operands):
            labels.extend(self.block_names if at == self.block_at else [read.label])
        return (
            len(blocks) == 1
            and all(key.shape is ReadShape.FLAT for key in self.keys.reads.values())
            and reduction.output_label == reduction.bare.column.output_label
            and (block.shape is not ReadShape.WIDE or block.axis == axis)
            and len(set(labels)) == len(labels)
        )

    def validate(self, plan: Select, axis: Literal["obs", "var"]) -> None:
        """Refuse ``plan`` by the first rule its compiled reads break.

        The block's shape is judged first, then the filter's reach, then what it hides of
        the block. The key refusals run earlier, where the grouping clause lowers; the
        ragged structures are judged later, over the group step's first read.
        """
        if self.block_at is not None and not self._accepts_block(plan, axis):
            block = self.operands[self.block_at]
            raise CompileError(CompileError.BLOCK_SHAPE, block.display_name, block.shape)
        mask = self.mask
        if mask is None:
            return
        # a spanning or wide filter hides entries of its own block and drops no row
        hides_entries = mask.shape.is_block
        reads = self.operands
        columns = reads if hides_entries and reads else (*self.keys.reads.values(), *reads)
        _SelectEvaluator.validate_mask_query(plan, columns, mask, applying=True)
        if hides_entries and self.block_at is not None and self.hides is None:
            name = reads[self.block_at].display_name
            raise CompileError(CompileError.SPARSE_BLOCK_FILTER, name)

    def check_ragged_structures(self, values: Sequence[Any]) -> None:
        """Refuse ragged reads whose read ``values``, keys then operands, differ in structure."""
        reads = (*self.keys.reads.values(), *self.operands)
        ragged = [
            (r, v) for r, v in zip(reads, values, strict=True) if r.shape is ReadShape.RAGGED
        ]
        for read, value in ragged[1:]:
            if not _check_awkward_compatibility([ragged[0][1], value]):
                raise CompileError(
                    CompileError.RAGGED_STRUCTURE, ragged[0][0].display_name, read.display_name
                )

    def block_route(
        self,
        values: Any,
        data: AnnData,
        codes: np.ndarray,
        op: AggregateOperator,
        n_groups: int,
    ) -> np.ndarray:
        """Return the block's reduced columns, a sparse block's from its stored triplets.

        A dense block's hiding rule reads the table ``data`` and the block re-nests by group.
        A sparse block is never densified: ``count`` is its accounting, and every other
        reducer reads that accounting by its family.
        """
        if not issparse(values):
            if self.hides is not None:
                values = mask_missing(values, self.hides(data))
            nested = _GroupEvaluator.regroup(values, codes, n_groups)
            return _AggEvaluator.reduce_lists(nested, op)
        #
        kept, groups, present, zeros = self._sparse_accounts(values, codes, n_groups)
        if op is AggregateOperator.COUNT:
            return present
        if op in (AggregateOperator.SUM, AggregateOperator.MEAN):
            return _GroupEvaluator._sparse_sums(kept, groups, present, op)
        if op in (AggregateOperator.ANY, AggregateOperator.ALL):
            return _GroupEvaluator._sparse_truths(kept, groups, present, op)
        return _GroupEvaluator._sparse_extremes(kept, groups, zeros, op)

    def reduce_operands(
        self,
        relation: pd.DataFrame,
        values: Sequence[Any],
        data: AnnData,
        codes: np.ndarray,
        counts: np.ndarray | None,
    ) -> pd.DataFrame:
        """Return the key ``relation`` joined to each operand's reduced columns, by its route.

        ``values`` are the operands' reads, ``codes`` each row's group, and ``counts`` each
        row's records under a ragged key. The block takes the block route, every other
        operand the row route.
        """
        n_groups = len(relation)
        reduced = {}
        for at, (read, value) in enumerate(zip(self.operands, values, strict=True)):
            if at == self.block_at:
                block = self.block_route(value, data, codes, read.operator, n_groups)
                reduced.update(zip(self.block_names, block.T, strict=True))
            else:
                reduced[read.label] = _GroupEvaluator.row_route(
                    value, counts, codes, read.operator, n_groups
                )
        # one construction, so a block wider than pandas' block limit does not fragment it
        return relation.join(pd.DataFrame(reduced, index=relation.index))


class AnnDataCompiler(BaseQueryCompiler[_AnnDataExpr]):
    """Lowers the query IR into callables over an :class:`~anndata.AnnData`.

    Args:
        table: A representative table used to resolve columns. A compiled plan runs against
            this table or a subset of it stored the same way.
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
        columns = tuple(self.compile(column) for column in expr.column)
        if expr.where is None:
            return columns, None
        #
        mask = self.compile(expr.where)
        _SelectEvaluator.validate_mask_query(expr, columns, mask, applying=applying)
        return columns, mask

    def _compile_key(self, key: Column, listed: Sequence[Any]) -> _AnnDataExpr:
        """Compile a grouping key, refusing one that cannot name a group.

        ``listed`` are the values the plan's explicit group sequence lists for this key. A
        metadata column of the opposite axis is judged by name, since compiling it on the
        plan's axis is refused.
        """
        other = ad.A.var if self.axis == AnnDataCONST.OBS else ad.A.obs
        on_other_axis = (
            key.id_column is None
            and key.field in self.table[other].columns
            and get_query_keys(key, self.table) == other
        )
        if on_other_axis:
            refuse_key(key.field, None, listed, shaped=False)
        compiled = self.compile(key)
        shaped = not compiled.shape.is_block
        dtype = (
            _AnnDataSelector.dtype_from_table(
                self.table, compiled.column_key, shape=compiled.shape
            )
            if shaped
            else None
        )
        refuse_key(compiled.display_name, dtype, listed, shaped=shaped)
        return compiled

    def compile_groupby(self, expr: GroupBy) -> _AnnDataExpr:
        """Compile the grouping keys into one read of every key, by key column.

        The artifact carries each key's compiled read in ``reads``.
        """
        reads = compile_keys(expr, self._compile_key)
        return _AnnDataExpr(
            fn=lambda data: {key: read(data) for key, read in reads.items()},
            axis=self.axis,
            query_axis=self.axis,
            reads=reads,
        )

    def _compile_operand(self, reduction: Agg) -> _AnnDataExpr:
        """Compile a reduction's operand, carrying its operator and output label.

        A block operand reads one row per query row. A column's block, under any alias, is
        read by its address, so a sparse store stays sparse; any other block operand runs
        its own read.
        """
        compiled = replace(
            self.compile(reduction.bare.column),
            label=reduction.output_label,
            operator=reduction.bare.operator,
        )
        shape = compiled.shape
        if not shape.is_block:
            return compiled
        column_key, axis = compiled.column_key, self.axis
        if isinstance(reduction.bare.column.bare, Column):
            return replace(
                compiled,
                fn=lambda data: _AnnDataSelector.block_from_table(
                    data, column_key, shape=shape, query_axis=axis
                ),
            )
        if shape is ReadShape.SPANNING and axis == AnnDataCONST.VAR:
            return replace(compiled, fn=lambda data: compiled(data).T)
        return compiled

    def _value_predicate(
        self, expr: Expr, block: _AnnDataExpr
    ) -> Callable[[np.ndarray], Any] | None:
        """Return the filter ``expr`` as a mask over a 1-D array of ``block``'s values.

        Only comparisons of the block's own values with literals, under any connective,
        read this way; ``None`` when ``expr`` reads anything else.
        """
        if isinstance(expr, Logical):
            parts = [self._value_predicate(operand, block) for operand in expr.operands]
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
        # the comparison reads the values it is handed in place of the block
        values = _AnnDataExpr(fn=lambda values: values)
        return _OperatorEvaluator.evaluate(
            values, expr.operator, expr.value, is_noop=expr.is_noop()
        )

    def _hiding_rule(
        self, expr: Select, mask: _AnnDataExpr | None, reduction: Agg, read: _AnnDataExpr
    ) -> Callable[[Any], np.ndarray] | None:
        """Return what the plan's filter hides of the block ``read``.

        A sparse block hides each stored value the filter does not keep or is missing at;
        a dense one hides the complement of the mask, which a spanning mask on a var plan
        reads transposed. ``None`` when the filter drops rows instead, or reads a sparse
        block by anything other than its own values against literals.
        """
        if mask is None or not mask.shape.is_block:
            return None
        if isinstance(reduction.bare.column.bare, Column) and issparse(
            _AnnDataSelector.block_from_table(
                self.table, read.column_key, shape=read.shape, query_axis=self.axis
            )
        ):
            keep = self._value_predicate(expr.where, read)
            return None if keep is None else lambda values: ~fill_mask(keep(values))
        if mask.shape is ReadShape.SPANNING and self.axis == AnnDataCONST.VAR:
            return lambda data: ~fill_mask(mask(data)).T
        return lambda data: ~fill_mask(mask(data))

    def _group_evaluator(self, expr: Select) -> _GroupEvaluator:
        """Compile a grouped plan's key reads, operand reads, and filter into its evaluator."""
        keys = self.compile(expr.groupby)
        reductions = [c for c in expr.column if isinstance(c.bare, Agg)]
        operands = tuple(self._compile_operand(reduction) for reduction in reductions)
        mask = None if expr.where is None else self.compile(expr.where)
        at = _GroupEvaluator.block_position(operands)
        if at is None:
            return _GroupEvaluator(keys, operands, mask)
        block = operands[at]
        names = _AnnDataSelector.block_names(
            self.table, block.column_key, shape=block.shape, query_axis=self.axis
        )
        hides = self._hiding_rule(expr, mask, reductions[at], block)
        return _GroupEvaluator(keys, operands, mask, names, hides)

    def _compile_grouped(self, expr: Select) -> _AnnDataExpr:
        """Lower a grouped plan into its group step over the rows the filter keeps.

        The keys, the operands, and the filter compile into the plan's evaluator, which
        judges them once. The step cuts the rows or records the filter drops, broadcasts
        every read to record grain under a ragged key, numbers the groups, and has the
        evaluator reduce each operand by its route.
        """
        evaluator = self._group_evaluator(expr)
        evaluator.validate(expr, self.axis)
        mask = evaluator.mask
        #
        groupby = expr.groupby
        labels = {key: label for label, key in grouped_projections(expr).items()}
        grain = next(
            (
                labels[key]
                for key, read in evaluator.keys.reads.items()
                if read.shape is ReadShape.RAGGED
            ),
            None,
        )
        cuts_records = mask is not None and mask.shape is ReadShape.RAGGED
        drops_rows = mask is not None and mask.shape is ReadShape.FLAT
        reducers = evaluator.reducers

        def _group_step(data: AnnData) -> pd.DataFrame:
            """Group the records or rows the filter keeps and reduce each operand per group."""
            kept = _KeptRows.from_mask(data, mask) if drops_rows else data
            keys = {labels[key]: values for key, values in evaluator.keys(kept).items()}
            values = [read(kept) for read in evaluator.operands]
            evaluator.check_ragged_structures((*keys.values(), *values))
            #
            if cuts_records:
                selection = fill_mask(mask(data))
                keys = {label: read[selection] for label, read in keys.items()}
                values = [read[selection] for read in values]
            counts = None if grain is None else _GroupEvaluator.record_counts(keys[grain])
            if counts is not None:
                keys = {
                    label: _GroupEvaluator.records(read, counts)
                    for label, read in keys.items()
                }
            codes, relation = _GroupEvaluator.flat_key_codes(keys)
            relation = evaluator.reduce_operands(relation, values, data, codes, counts)
            return finish_groups(relation, groupby, reducers)

        return _AnnDataExpr(fn=_group_step, axis=self.axis, query_axis=self.axis)

    def compile_select(self, expr: Select) -> _AnnDataExpr:
        """Project the plan's columns, filtered, or the primary matrix when it names none."""
        if expr.groupby is not None:
            return self._compile_grouped(expr)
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
    def _append_filter(
        selectable: Select, column: str, value: str, value_set: list[str] | None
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
        self, selectable: Select, *, remove_unused_categories: bool = False
    ) -> tuple[AnnDataCompiler, Select]:
        """Restrict the relation by the plan's opposite-axis conjuncts.

        Returns the compiler over the restricted table, or this engine's when nothing is
        cut, and the plan holding the remaining conjuncts.
        """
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
        # selection occurs earlier, a missing sampleid is a no-op, and
        # a filter already on the sample column is respected
        return self._append_filter(
            selectable, get_sidus_keys(self.data)[2], sampleid, get_sampleid(self.data)
        )

    def on_region(self, expr: Select, region: str | None = None) -> Select:
        """Return ``expr`` constrained to the element ``region`` through the region key."""
        selectable = self._as_select(expr)
        regions, region_key, _ = _get_table_keys(self.data)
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

        A restriction cuts that relation first, so the mask has the shape of the matrix
        :meth:`~.AnnDataEngine.select_data` returns for the same plan. A dense mask is
        filled, a missing entry ``False``; a ragged one keeps a missing element ``None``.
        ``None`` when the restriction consumed the whole filter.
        """
        compiler, selectable = self._prepare(self._as_select(expr, "masks"))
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
        compiler, selectable = self._prepare(self._as_select(expr))
        return compiler.compile(selectable)(compiler.table)

    def select_table(self, expr: Select) -> AnnData:
        """Return an in-memory copy of the table restricted to what ``expr`` selects.

        The filter need not reach every projection, since a store bound to the other axis
        is copied unfiltered; see :meth:`~._TableSelector.select_table`.
        """
        compiler, selectable = self._prepare(
            self._as_select(expr, "subset-table"), remove_unused_categories=True
        )
        columns, mask_expr = compiler.compile_clauses(selectable)
        return _TableSelector.select_table(compiler.table, columns, mask_expr, self.axis)
