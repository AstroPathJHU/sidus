"""The per-node rules behind the AnnData backend's compile layers.

One evaluator answers for one node kind, so :class:`~.AnnDataCompiler` can lower a tree
without holding the rules any single node obeys, among them how a comparison treats a
missing value or a literal of the wrong kind, how a connective combines masks that may be
missing entries, what an aggregate reduces to and along which axis, how a projection of
several reads is assembled, and how a grouped plan reads, validates, and reduces its
operands. Each entry point takes compiled artifacts and returns the callable or the derived
metadata its compile layer puts on the artifact, so a node's rules stay in one place instead
of spreading across the layers that reach it. A rule two compile layers both apply is
:class:`~.CompiledValidator`'s instead.
"""

import operator
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import replace
from functools import reduce
from numbers import Number
from typing import Any, ClassVar, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData

from sidus.logging.exceptions import (
    CompileError,
    CompileIncompatibleComparisonError,
    CompileIncompatibleFilterError,
    CompileKindMismatchError,
)
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools._query._expr import Agg, Alias, Column, Expr, Select, Where
from sidus.tools._query._types import AggregateOperator, LogicalOperator, Operator, ReadShape
from sidus.tools._query._utils import conjuncts
from sidus.tools._query.backends._anndata_store import (
    CompiledValidator,
    _AnnDataExpr,
    _AnnDataSelector,
    _KeptRows,
    broadcast_operands,
)
from sidus.tools._query.backends._groupby_utils import finish_groups, project_groups
from sidus.utils._array_utils import (
    _check_awkward_compatibility,
    _operands_align,
    explode,
    fill_mask,
    fill_missing,
    is_missing,
    list_lengths,
    mask_missing,
    to_codes,
    to_masked_numeric,
)
from sidus.utils._math import reduce_groups
from sidus.utils._utils import _as_list, number_groups


def _refuse_unpaired_index(reads: Sequence[_AnnDataExpr]) -> None:
    """Refuse ragged ``reads`` taken through different index fields, or one through none.

    Their records are in different orders, so equal list lengths would pair them wrongly.
    """
    ragged = [read for read in reads if read.shape is ReadShape.RAGGED]
    unpaired = [r.output_label for r in ragged[1:] if r.index_keys != ragged[0].index_keys]
    if unpaired:
        raise CompileError(CompileError.RAGGED_STRUCTURE, ragged[0].output_label, unpaired)


class _OperatorEvaluator:
    """Applies a comparison operator to a read; a missing operand stays missing."""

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
        """Apply the operator to a ragged array, a stored ``NaN`` missing."""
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
        """Return the mask comparing ``data`` with ``value`` under ``op``."""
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
        dtype = _AnnDataSelector.dtype_from_table(table, column.column_key)
        if isinstance(dtype, pd.CategoricalDtype):
            dtype = dtype.categories.dtype
        if not (pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_string_dtype(dtype)):
            return
        refused = str if pd.api.types.is_numeric_dtype(dtype) else (Number, np.bool_)
        for item in _as_list(expr.value):
            if isinstance(item, refused):
                raise CompileKindMismatchError(column.output_label, refused, item)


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
        """Return a dense mask ready to combine with a ragged one, a masked entry ``None``."""
        if not np.ma.isMaskedArray(data):
            return data
        if not np.ma.is_masked(data):
            return np.ma.getdata(data)
        return ak.mask(np.ma.getdata(data), ~np.ma.getmaskarray(data))

    @staticmethod
    def _kleene(
        op: LogicalOperator, left: np.ndarray | ak.Array, right: np.ndarray | ak.Array
    ) -> np.ma.MaskedArray | ak.Array:
        """Combine two masks under three-valued (Kleene) logic."""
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
        _refuse_unpaired_index(operands)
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
        """Refuse an operand whose broadcast read cannot align with the broadest operand's."""
        pairs = list(zip(operands, datas, strict=True))
        broadest, anchor = max(pairs, key=lambda pair: pair[0].shape)
        for operand, out in pairs:
            if operand is not broadest and not _operands_align(anchor, out):
                broad_key = broadest.column_key
                op_key = operand.column_key
                raise CompileError(
                    CompileError.MIXED_SOURCE,
                    CompileError.layout_of(anchor) if broad_key is None else broad_key,
                    CompileError.layout_of(out) if op_key is None else op_key,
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
    def _count_distinct(data: Any) -> np.ndarray | np.integer:
        """Count the distinct present values of each row of a ragged read, else of the read."""
        codes = _AggEvaluator.as_members(AggregateOperator.NUNIQUE, data)
        per_row = isinstance(codes, ak.Array)
        # each ragged row's records are a group of their own; a flat read is one group
        groups = np.arange(len(codes)) if per_row else np.zeros(len(codes), dtype=np.intp)
        n_groups = len(codes) if per_row else 1
        counts = reduce_groups(AggregateOperator.NUNIQUE, codes, groups, n_groups)[:, 0]
        return counts if per_row else counts[0]

    @staticmethod
    def return_type(
        op: AggregateOperator, operand: _AnnDataExpr
    ) -> tuple[Literal["values", "computed", "scalar"], Literal["obs", "var"] | None]:
        """Return the kind of result an aggregation produces and the axis it aligns to."""
        reduces_to_mask = op in (AggregateOperator.ANY, AggregateOperator.ALL)
        return_type = QueryCONST.VALUES if reduces_to_mask else QueryCONST.COMPUTED
        if operand.shape in (ReadShape.RAGGED, ReadShape.WIDE):
            return return_type, operand.axis
        if operand.shape is ReadShape.SPANNING and operand.return_type == QueryCONST.VALUES:
            return return_type, operand.query_axis
        return QueryCONST.SCALAR, None

    @staticmethod
    def check_operand(
        table: AnnData, expr: Agg, operand: _AnnDataExpr, *, grouped: bool = False
    ) -> None:
        """Refuse an ``operand`` the reduction ``expr`` cannot take.

        ``nunique`` takes a flat read, a pinned feature, or a ragged field. A grouped or
        ragged ``min`` or ``max`` takes a numeric column.
        """
        if expr.operator is AggregateOperator.NUNIQUE and operand.shape.is_block:
            raise CompileError(
                CompileError.DISTINCT_BLOCK, operand.output_label, operand.shape
            )
        if (grouped or operand.shape is ReadShape.RAGGED) and isinstance(
            expr.column.bare, Column
        ):
            dtype = _AnnDataSelector.dtype_from_table(table, operand.column_key)
            if not AggregateOperator.takes_dtype_per_list(expr.operator, dtype):
                raise CompileError(
                    CompileError.NON_NUMERIC_EXTREME, expr.operator.value, operand.output_label
                )

    @staticmethod
    def reduce_lists(data: ak.Array, op: AggregateOperator) -> np.ndarray:
        """Reduce each list of ``data`` with ``op``, an all-missing list the identity."""
        out = _AggEvaluator.AWK_AGG[op](
            mask_missing(data, is_missing(data)), axis=1, mask_identity=True
        )
        return ak.to_numpy(ak.fill_none(out, value=AggregateOperator.ident(op)))

    @staticmethod
    def as_members(op: AggregateOperator, values: Any) -> Any:
        """Return ``values`` as the members ``op`` reduces, integer codes for ``nunique``."""
        return (
            to_codes(values) if op is AggregateOperator.NUNIQUE else to_masked_numeric(values)
        )

    @staticmethod
    def evaluate(
        data: Any,
        op: AggregateOperator,
        operand_shape: ReadShape,
        operand_return_type: Literal["values", "computed", "scalar"],
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> np.ndarray | np.generic:
        """Reduce ``data`` with ``op`` along the operand's alignment, never masked.

        A ``min`` or ``max`` of a non-numeric read reduced to one value reduces its present
        values, and gives the identity, ``NaN``, when none is present.
        """
        if op is AggregateOperator.NUNIQUE:
            return _AggEvaluator._count_distinct(data)
        if isinstance(data, ak.Array):
            return _AggEvaluator.reduce_lists(data, op)
        over = None
        if operand_shape is ReadShape.WIDE:
            over = 1
        elif operand_shape is ReadShape.SPANNING and operand_return_type == QueryCONST.VALUES:
            over = 1 if query_axis == AnnDataCONST.OBS else 0
        #
        identity = AggregateOperator.ident(op)
        missing = is_missing(data)
        if (
            op in (AggregateOperator.MIN, AggregateOperator.MAX)
            and over is None
            and not pd.api.types.is_numeric_dtype(data.dtype)
        ):
            present = data[~missing]
            return (
                _AggEvaluator.NUMPY_AGG[op](present) if present.size else np.float64(identity)
            )
        data = mask_missing(data, missing) if missing.any() else data
        out = _AggEvaluator.NUMPY_AGG[op](data, axis=over)
        if not np.ma.isMaskedArray(out):
            return out
        # `out` is the float64 `masked` constant when a flat read is hidden throughout, so
        # the dtype comes from reducing a probe of the operand's values instead
        probe = np.zeros(1, dtype=np.ma.getdata(data).dtype)
        dtype = np.result_type(_AggEvaluator.NUMPY_AGG[op](probe), identity)
        return np.ma.filled(out.astype(dtype), identity)[()]


class _SelectEvaluator:
    """Validates a plan's filter against its projections; builds and masks the projection."""

    @staticmethod
    def check_reach(
        plan: Select, columns: tuple[_AnnDataExpr, ...], mask: _AnnDataExpr
    ) -> None:
        """Refuse the applied filter ``mask`` when it misses any of ``columns``."""
        filters = not all(
            isinstance(conjunct, Where) and conjunct.is_noop()
            for conjunct in conjuncts(plan.where)
        )
        unreached = []
        for column in columns:
            if mask.shape is not ReadShape.FLAT and not (
                column.shape is mask.shape
                and (mask.shape is not ReadShape.WIDE or column.column_key == mask.column_key)
            ):
                raise CompileIncompatibleFilterError(
                    column.output_label,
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
                unreached.append(column)
        if unreached:
            # each is bound to the one axis opposite the filter's
            bound = unreached[0].axis
            labels = [column.output_label for column in unreached]
            raise CompileError(
                CompileError.UNREACHED_PROJECTION, mask.query_axis, labels, bound, bound
            )

    @staticmethod
    def validate_mask_query(
        plan: Select,
        columns: tuple[_AnnDataExpr, ...],
        mask: _AnnDataExpr,
        *,
        applying: bool = False,
        paired: tuple[_AnnDataExpr, ...] | None = None,
    ) -> None:
        """Refuse a filter that is no mask or, when ``applying``, misses or mispairs a read.

        The filter is paired with ``paired`` when given, else with ``columns``.
        """
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, plan.where.kind, mask.return_type)
        if applying:
            _refuse_unpaired_index((mask, *(columns if paired is None else paired)))
            _SelectEvaluator.check_reach(plan, columns, mask)

    @staticmethod
    def _project_single_column(column: _AnnDataExpr) -> _AnnDataExpr:
        """Return a single column as its projection, an aliased flat read a named Series."""
        if column.shape is not ReadShape.FLAT or column.label is None:
            return column
        return replace(
            column, fn=lambda data: pd.Series(column(data), name=column.output_label)
        )

    @staticmethod
    def project(columns: tuple[_AnnDataExpr, ...]) -> _AnnDataExpr:
        """Return one artifact producing the projection, a frame when there are several."""
        if len(columns) == 1:
            return _SelectEvaluator._project_single_column(columns[0])
        if any(c.shape is not ReadShape.FLAT for c in columns):
            raise CompileError(
                CompileError.INVALID_2D_QUERY, [(c.output_label, c.shape) for c in columns]
            )
        names = [column.output_label for column in columns]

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

    @staticmethod
    def keep_rows(read: _AnnDataExpr, mask: _AnnDataExpr) -> _AnnDataExpr:
        """Return the flat ``read`` at the rows the flat ``mask`` keeps.

        The kept rows stay as stored, so a categorical keeps its categories. When no row
        is kept the read is hidden throughout, which its reduction takes as the identity.
        """

        def _kept(data: Any) -> Any:
            """Read the values the mask keeps, or hide them all when it keeps none."""
            values, kept = read(data), fill_mask(mask(data))
            return values[kept] if kept.any() else mask_missing(values, ~kept)

        return replace(read, fn=_kept)

    @staticmethod
    def hide_entries(
        read: _AnnDataExpr,
        mask: _AnnDataExpr,
        keep: Callable[[np.ndarray], Any] | None = None,
    ) -> _AnnDataExpr:
        """Return ``read`` missing at each entry ``mask`` does not keep.

        A flat mask hides whole rows; a ragged one hides the records of its list structure.
        A sparse block, which takes ``keep``, is left as stored. Its ``keeps`` becomes
        ``keep`` anded with the ``keeps`` it already had.
        """
        if read.sparse:
            earlier = read.keeps
            if earlier is None:
                return replace(read, keeps=lambda values: fill_mask(keep(values)))
            return replace(
                read, keeps=lambda values: earlier(values) & fill_mask(keep(values))
            )

        def _hidden(data: Any) -> np.ma.MaskedArray | ak.Array:
            """Read the values with the entries the mask rejects hidden."""
            values, kept = broadcast_operands(
                (read, mask), [read(data), fill_mask(mask(data))]
            )
            if not isinstance(values, ak.Array):
                return np.ma.masked_array(
                    values, mask=~np.broadcast_to(kept, np.shape(values))
                )
            if isinstance(kept, ak.Array) and not _check_awkward_compatibility([values, kept]):
                raise CompileError(
                    CompileError.RAGGED_STRUCTURE, read.output_label, [mask.output_label]
                )
            return ak.mask(values, kept)

        return replace(read, fn=_hidden)


class _GroupByEvaluator:
    """Lowers one grouped plan's reads, validates them, and runs its group step."""

    def __init__(
        self,
        expr: Select,
        keys: tuple[_AnnDataExpr, ...],
        mask: _AnnDataExpr | None,
        operands: tuple[_AnnDataExpr, ...],
        names: tuple[Sequence[Hashable], ...],
    ) -> None:
        self.expr = expr
        self.keys = keys
        self.mask = mask
        self.operands = operands
        self.names = names
        #
        self.block_at = next(
            (at for at, read in enumerate(self.operands) if read.shape.is_block), None
        )

    @property
    def block(self) -> _AnnDataExpr | None:
        """The block operand, ``None`` when every operand is flat or ragged."""
        return None if self.block_at is None else self.operands[self.block_at]

    def validate(self, axis: Literal["obs", "var"]) -> None:
        """Refuse the plan by the first rule its compiled reads break."""
        reads = (*self.keys.reads.values(), *self.operands)
        if self.mask is None:
            _refuse_unpaired_index(reads)
        else:
            # a spanning or wide filter hides entries of its own block and drops no row
            columns = self.operands if self.mask.shape.is_block and self.operands else reads
            _SelectEvaluator.validate_mask_query(
                self.expr, columns, self.mask, applying=True, paired=reads
            )
        if self.block is not None:
            #
            # a block's columns may shadow no projected label and no omitted key
            sources = self.expr.grouped_sources()
            labels = Counter(label for names in self.names for label in names)
            labels.update(
                read.output_label
                for key, read in self.keys.reads.items()
                if key not in sources
            )
            repeated = [label for label, count in labels.items() if count > 1]
            #
            if repeated or not (
                sum(read.shape.is_block for read in self.operands) == 1
                and all(key.shape is ReadShape.FLAT for key in self.keys.reads.values())
                and self.block.output_label == self.block.column_label
                and (self.block.shape is not ReadShape.WIDE or self.block.axis == axis)
            ):
                raise CompileError(
                    CompileError.BLOCK_SHAPE,
                    self.block.output_label,
                    self.block.shape,
                    f" (repeated: {repeated})" if repeated else "",
                )

    def check_ragged_structures(self, values: Sequence[Any]) -> None:
        """Refuse ragged reads whose ``values``, keys then operands, differ in structure."""
        reads = (*self.keys.reads.values(), *self.operands)
        ragged = [
            (r, v) for r, v in zip(reads, values, strict=True) if r.shape is ReadShape.RAGGED
        ]
        differ = [
            read.output_label
            for read, value in ragged[1:]
            if not _check_awkward_compatibility([ragged[0][1], value])
        ]
        if differ:
            raise CompileError(
                CompileError.RAGGED_STRUCTURE, ragged[0][0].output_label, differ
            )

    def _read(
        self, data: AnnData
    ) -> tuple[dict[int, Any], list[tuple[Any, np.ndarray | None]]]:
        """Return the key values by key position and each operand's members over ``data``."""
        drops_rows = self.mask is not None and self.mask.shape is ReadShape.FLAT
        kept = _KeptRows.from_mask(data, self.mask) if drops_rows else data
        keys = dict(enumerate(self.keys(kept).values()))
        values = [read(kept) for read in self.operands]
        rows = [
            None if read.row_filter is None else fill_mask(read.row_filter(kept))
            for read in self.operands
        ]
        self.check_ragged_structures((*keys.values(), *values))
        #
        if self.mask is not None and self.mask.shape is ReadShape.RAGGED:
            selection = fill_mask(self.mask(data))
            keys = {at: column[selection] for at, column in keys.items()}
            values = [read[selection] for read in values]
        grain = next(
            (
                at
                for at, read in enumerate(self.keys.reads.values())
                if read.shape is ReadShape.RAGGED
            ),
            None,
        )
        if grain is not None:
            counts = list_lengths(keys[grain])
            keys = {at: explode(column, counts) for at, column in keys.items()}
            values = [explode(read, counts) for read in values]
            rows = [None if row is None else explode(row, counts) for row in rows]
        members = [
            _AggEvaluator.as_members(read.operator, value)
            for read, value in zip(self.operands, values, strict=True)
        ]
        return keys, list(zip(members, rows, strict=True))

    def _join_reduced(
        self, relation: pd.DataFrame, reduced: list[np.ndarray], dtypes: list[Any]
    ) -> tuple[pd.DataFrame, dict[int, tuple[AggregateOperator, Any]]]:
        """Return the relation with the ``reduced`` columns joined after the keys.

        Also return each reduced column's operator and its operand's dtype, from ``dtypes``
        by operand, keyed by position. Each operand reduces to as many columns as it has names.
        """
        first = len(relation.columns)
        keys = self.expr.groupby.keys
        named = (
            names
            for source, names in zip(self.expr.grouped_sources(), self.names, strict=True)
            if source not in keys
        )
        # a flat reduction is one column; a block's are the rows of its transpose, which
        # share its dtype
        operated = [
            (column, (read.operator, dtype))
            for read, out, names, dtype in zip(
                self.operands, reduced, named, dtypes, strict=True
            )
            for column, _ in zip(np.atleast_2d(out.T), names, strict=True)
        ]
        columns = {at: column for at, (column, _) in enumerate(operated, first)}
        joined = relation.join(pd.DataFrame(columns, index=relation.index))
        return joined, {at: reducer for at, (_, reducer) in enumerate(operated, first)}

    def evaluate(self, data: AnnData) -> pd.DataFrame:
        """Return the plan's projection of its groups over the table ``data``."""
        keys, members = self._read(data)
        codes, relation = number_groups(keys)
        reduced = [
            reduce_groups(
                read.operator,
                m,
                codes if kept is None else np.where(kept, codes, -1),
                len(relation),
                present=read.keeps,
            )
            for read, (m, kept) in zip(self.operands, members, strict=True)
        ]
        dtypes = [
            _AnnDataSelector.ragged_dtype(m) if isinstance(m, ak.Array) else m.dtype
            for m, _ in members
        ]
        relation, reducers = self._join_reduced(relation, reduced, dtypes)
        finished = finish_groups(relation, self.expr.groupby, reducers)
        sources = self.expr.grouped_sources()
        return project_groups(finished, self.expr.groupby, sources, self.names)
