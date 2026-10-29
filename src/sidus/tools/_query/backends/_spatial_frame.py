"""The spatial frame backend: evaluates the query IR against a GeoDataFrame or a dask frame.

One engine spans both frame types through the pandas API they share, so every
compiled closure is single-path and stays lazy on dask input: a mask, a projection,
and a merged frame come back as dask collections for a dask frame, and materializing
them is the caller's choice. The engine touches no geometry; the geometry column
passes through a projection as data, and a filter addressing it is refused because
bounding-box filtering is handler-side.

Join execution is the engine's second role (:class:`~.SupportsMerge`). The
coordinator hands it the annotation relation and the binding keys, and the frame is
merged column-to-column: in memory for a GeoDataFrame, per partition for a dask frame
with the relation broadcast as one graph key, so the frame is never shuffled,
re-indexed, or computed (ADR 0008).
"""

import operator
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import reduce
from typing import Any, ClassVar, Literal

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask.dataframe.utils import UNKNOWN_CATEGORIES, make_meta, meta_nonempty

from sidus.logging.exceptions import (
    CompileError,
    CompileLookUpError,
    MergeKeyTypeError,
    SidusValueError,
)
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools._query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools._query._expr import Agg, Alias, Column, Expr, Logical, Select, Where
from sidus.tools._query._types import AggregateOperator, JoinType, LogicalOperator, Operator
from sidus.tools._query.backends._base import QueryEngine, SupportsMerge
from sidus.utils._utils import _as_list


@dataclass(frozen=True)
class _SpatialFrameExpr(CompiledExpr):
    """A compiled closure over a spatial frame.

    ``axis`` and ``query_axis`` are the row axis. ``return_type`` denotes a scalar
    reduction from a per-row result, which broadcasts in a comparison or may serve as a mask
    respectively.
    """


def _merge_chunk(
    frame: pd.DataFrame,
    other: pd.DataFrame,
    left_on: list[str],
    right_on: list[str],
    how: str,
) -> pd.DataFrame:
    """Merge the annotation relation ``other`` onto one in-memory frame, column-to-column.

    Every named index level of the frame is promoted to a column for the merge (unless
    a column of that name exists), so ``left_on`` may name one, and set back as the
    index afterwards; frame columns the relation also carries are dropped so the
    annotation wins; each frame key is cast to its annotation key's dtype, which the
    engine has already promoted; and ``merge`` runs in method form so a GeoDataFrame
    keeps its class. The frame's ``attrs`` (a GeoDataFrame's ``transform``) are carried
    onto the result, which ``merge`` would drop. Frame-side duplicate keys are allowed
    (many-to-one). An unnamed index is not kept: the result carries a fresh
    ``RangeIndex``, and a dask partition carries no divisions either way.
    """
    attrs = dict(frame.attrs)
    levels = [name for name in frame.index.names if name and name not in frame.columns]
    if levels:
        frame = frame.reset_index(levels)
    collisions = [
        name for name in other.columns if name in frame.columns and name not in left_on
    ]
    casts = {
        left: other[right].dtype
        for left, right in zip(left_on, right_on, strict=True)
        if frame[left].dtype != other[right].dtype
    }
    frame = frame.drop(columns=collisions).astype(casts)
    merged = frame.merge(other, left_on=left_on, right_on=right_on, how=how)
    if levels:
        merged = merged.set_index(levels)
    merged.attrs.update(attrs)
    return merged


class SpatialFrameCompiler(BaseQueryCompiler[_SpatialFrameExpr]):
    """Lowers the query IR into closures over a spatial frame.

    Columns are resolved against ``frame``'s schema -- its columns and the name of its
    index -- when the plan is compiled, and the frozen closures run against any frame
    sharing that schema. Every closure uses only pandas API that dask evaluates lazily.

    Supported nodes are :class:`~.Column`, :class:`~.Alias`, :class:`~.Where` with every
    operator, :class:`~.Logical`, :class:`~.Agg`, and :class:`~.Select`; a ``groupby``
    and a :class:`~.Join` are refused. The error posture is strict: anything the frame
    cannot resolve raises rather than being skipped.

    Args:
        frame: A representative frame used to resolve columns.
    """

    OPERATORS: ClassVar[dict[Operator, Callable[[Any, Any], Any]]] = {
        Operator.EQ: operator.eq,
        Operator.NE: operator.ne,
        Operator.GT: operator.gt,
        Operator.LT: operator.lt,
        Operator.GE: operator.ge,
        Operator.LE: operator.le,
        Operator.IN: lambda column, value: column.isin(value),
        Operator.NOT_IN: lambda column, value: ~column.isin(value),
        Operator.BETWEEN: lambda column, value: column.between(value[0], value[1]),
        Operator.BITWISE_AND: lambda column, value: (column & value) != 0,
        Operator.BITWISE_OR: lambda column, value: (column | value) != 0,
    }
    """Comparison callables over a column and a literal or an evaluated expression.

    The raw result is pandas' per-dtype answer at a missing value; :meth:`~.compile_where`
    replaces the raw result with a missing value.
    """

    CONNECTIVES: ClassVar[dict[LogicalOperator, Callable[[Any, Any], Any]]] = {
        LogicalOperator.AND: operator.and_,
        LogicalOperator.OR: operator.or_,
    }
    """Binary connectives, Kleene over a nullable mask; ``not`` inverts its one operand."""

    REDUCERS: ClassVar[dict[AggregateOperator, Callable[[Any], Any]]] = {
        AggregateOperator.ANY: lambda column: column.fillna(value=False).any(),
        AggregateOperator.ALL: lambda column: column.fillna(value=False).all(),
        AggregateOperator.MEAN: lambda column: column.mean(),
        AggregateOperator.SUM: lambda column: column.sum(),
        AggregateOperator.COUNT: lambda column: column.count(),
        AggregateOperator.MIN: lambda column: column.min(),
        AggregateOperator.MAX: lambda column: column.max(),
    }
    """Reductions over the row axis; each yields a scalar, lazy on dask.

    ``any`` and ``all`` read a missing entry as ``False``, similar to the AnnData engine.
    """

    REFUSE_GROUPBY: ClassVar[str] = (
        "'groupby' expressions are not yet supported (grouping on %s). "
        "Reduce with an aggregation instead, or group the projected data beforehand."
    )

    def __init__(self, frame: pd.DataFrame | dd.DataFrame) -> None:
        self.frame = frame
        self.axis: Literal["obs"] = AnnDataCONST.OBS

    @staticmethod
    def _all_true(column: pd.Series) -> pd.Series:
        """An all-True mask aligned to ``column``; both halves are lazy on dask."""
        return ~column.isna() | column.isna()

    @staticmethod
    def _one_row(names: list[str], values: list[Any]) -> pd.DataFrame:
        """A one-row frame of scalars; a dask scalar stays lazy through ``to_series``."""
        first, *rest = values
        base = first.to_series() if isinstance(first, dd.Scalar) else pd.Series([first])
        return base.to_frame(names[0]).assign(**dict(zip(names[1:], rest, strict=True)))

    @classmethod
    def _project(cls, columns: tuple[_SpatialFrameExpr, ...]) -> Callable[[Any], Any]:
        """Return the closure producing the projection.

        Nothing projected is the frame itself. One column is the bare read, renamed by
        its alias when it carries one. Several are a frame of the reads, built on the
        source frame so a scalar broadcasts and the geometry column keeps its frame's
        class; when every column reduces to a scalar the frame has one row.
        """
        if not columns:
            return lambda data: data
        names = [column.name for column in columns]
        if len(columns) == 1:
            column = columns[0]
            if column.label is None or column.return_type == QueryCONST.SCALAR:
                return column
            return lambda data: column(data).rename(column.name)
        if all(column.return_type == QueryCONST.SCALAR for column in columns):
            return lambda data: cls._one_row(names, [column(data) for column in columns])
        reads = dict(zip(names, columns, strict=True))
        return lambda data: data.assign(**{name: read(data) for name, read in reads.items()})[
            names
        ]

    def refuse_groupby(self, plan: Select) -> None:
        """Reject a plan that groups, which no frame lowering implements.

        Raises:
            NotImplementedError: If ``plan`` carries a ``groupby``. The IR accepts
                the clause but this backend has no reduction for it.
        """
        if plan.groupby:
            fields = tuple(column.field for column in plan.groupby)
            raise NotImplementedError(self.REFUSE_GROUPBY % (fields,))

    def compile_column(self, expr: Column) -> _SpatialFrameExpr:
        """Read a frame column, or the index when ``field`` names it and no column does.

        Raises:
            CompileError: If the column is addressed at a table (``table_name``) or
                carries an AnnData-only facet: ``layer_name``, ``id_column``, or a
                ``table_key`` other than the row axis.
            CompileLookUpError: If ``field`` names neither a column nor the index.
        """
        if expr.table_name is not None:
            raise CompileError(CompileError.TABLE_ADDRESSED, (expr.field, expr.table_name))
        facets = {
            "layer_name": expr.layer_name,
            "id_column": expr.id_column,
            "table_key": None if expr.table_key == self.axis else expr.table_key,
        }
        for facet, value in facets.items():
            if value is not None:
                raise CompileError(CompileError.FRAME_FACET, (expr.field, facet, value))
        #
        key = expr.column_key
        from_index = key not in self.frame.columns
        if from_index and (key is None or key != self.frame.index.name):
            raise CompileLookUpError(key, expr.table_key, self.axis, self.axis, exists=False)

        def read(data: pd.DataFrame | dd.DataFrame) -> pd.Series:
            return data.index.to_series() if from_index else data[key]

        return _SpatialFrameExpr(
            fn=read,
            table_key=expr.table_key,
            column_key=key,
            axis=self.axis,
            query_axis=self.axis,
            field=expr.field,
            instance_key=expr.instance_key,
        )

    def compile_alias(self, expr: Alias) -> _SpatialFrameExpr:
        """Compile the aliased expression, keeping the output name on the artifact."""
        return replace(self.compile(expr.expression), label=expr.label)

    def compile_where(self, expr: Where) -> _SpatialFrameExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op.

        A literal value is wrapped as a scalar artifact so both sides evaluate alike; an
        expression value is compiled, and a scalar reduction broadcasts against the column.
        A per-row comparison is a nullable boolean mask, missing wherever a per-row side
        is missing, so no operator matches a missing value and ``not`` keeps it missing.

        Raises:
            CompileError: If the column is the geometry column.
        """
        column = self.compile(expr.column)
        if column.column_key == getattr(self.frame, "active_geometry_name", None):
            raise CompileError(
                CompileError.GEOMETRY_PREDICATE,
                (getattr(self.frame, "active_geometry_name", None),),
            )
        value = expr.value
        right = (
            self.compile(value)
            if isinstance(value, Expr)
            else _SpatialFrameExpr(fn=lambda _: value, return_type=QueryCONST.SCALAR)
        )
        per_row = [side for side in (column, right) if side.return_type != QueryCONST.SCALAR]
        compare = self.OPERATORS[expr.operator]

        def apply(data: pd.DataFrame | dd.DataFrame) -> pd.Series:
            out = compare(column(data), right(data))
            if not per_row:
                return out
            # pandas answers a missing value per dtype; the comparison makes it missing
            missing = reduce(operator.or_, (side(data).isna() for side in per_row))
            return out.astype("boolean").mask(missing)

        #
        return replace(
            column,
            fn=(lambda data: self._all_true(column(data))) if expr.is_noop() else apply,
            return_type=QueryCONST.VALUES if per_row else QueryCONST.SCALAR,
        )

    def compile_logical(self, expr: Logical) -> _SpatialFrameExpr:
        """Combine predicates with a connective, or invert the one operand of ``not``.

        A missing operand combines under Kleene logic, and ``not`` keeps it missing.
        """
        operands = tuple(self.compile(operand) for operand in expr.operands)
        connective = self.CONNECTIVES.get(expr.operator)

        def combine(data: pd.DataFrame | dd.DataFrame) -> pd.Series:
            masks = (operand(data) for operand in operands)
            return ~next(masks) if connective is None else reduce(connective, masks)

        return _SpatialFrameExpr(
            fn=combine,
            axis=self.axis,
            query_axis=self.axis,
            return_type=(
                QueryCONST.SCALAR
                if all(operand.return_type == QueryCONST.SCALAR for operand in operands)
                else QueryCONST.VALUES
            ),
        )

    def compile_agg(self, expr: Agg) -> _SpatialFrameExpr:
        """Reduce a column over the row axis to a scalar.

        Frame columns are never ragged, so every reduction collapses the one axis there
        is: the result is a scalar, lazy on dask, that broadcasts in comparisons and
        mixed projections. The reduction clears the operand's ``instance_key``.
        """
        operand = self.compile(expr.column)
        reduce_ = self.REDUCERS[expr.operator]
        return replace(
            operand,
            fn=lambda data: reduce_(operand(data)),
            axis=None,
            return_type=QueryCONST.SCALAR,
            instance_key=None,
        )

    def compile_filter(self, expr: Expr) -> _SpatialFrameExpr:
        """Compile a plan's filter, refusing one that reduces to a scalar.

        The filter is a plain boolean mask, lazy on dask; missing entries are ``False``
        so they are never selected.

        Raises:
            CompileError: If ``expr`` produces a scalar rather than a row mask.
        """
        mask = self.compile(expr)
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, (expr.kind, mask.return_type))
        # a dask filter keyed by a bare `astype` returns the key instead of the rows
        # (dask's AsType rewrites its parent Filter even as the predicate), so the cast
        # is not the mask's last operation; observed in dask 2026.7.1
        return replace(
            mask, fn=lambda data: mask(data).fillna(value=False).astype(bool) & True
        )

    def compile_select(self, expr: Select) -> _SpatialFrameExpr:
        """Filter the frame, then project.

        The filter applies to the frame first, so a projected reduction summarizes the
        selected rows; nothing projected returns the whole filtered frame.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``.
            CompileError: If the filter reduces to a scalar rather than a mask.
        """
        self.refuse_groupby(expr)
        columns = tuple(self.compile(column) for column in expr.column)
        project = self._project(columns)
        if expr.where is None:
            return _SpatialFrameExpr(fn=project, axis=self.axis, query_axis=self.axis)
        #
        mask = self.compile_filter(expr.where)
        return _SpatialFrameExpr(
            fn=lambda data: project(data[mask(data)]), axis=self.axis, query_axis=self.axis
        )


class SpatialFrameEngine(
    QueryEngine[pd.DataFrame | dd.DataFrame, _SpatialFrameExpr], SupportsMerge
):
    """Executes query plans against one spatial frame and merges annotations onto it.

    Owns a :class:`~.SpatialFrameCompiler` for lowering and the frame for execution.
    The :meth:`~.merge` method implements the :class:`~.SupportsMerge` capability.
    Results are lazy for a dask frame: a mask is a dask Series, a projection a dask
    collection, and a merge a dask frame with its partitions preserved.

    Args:
        data: The frame queries run against, a GeoDataFrame or a dask frame; needed to
            resolve columns at compile time.
        axis: The axis queries join on. This must be ``"obs"``.

    Raises:
        SidusValueError: If ``axis`` is not the row axis.
    """

    AXIS_PINNED: ClassVar[str] = (
        "A spatial frame has rows only; queries join on axis %r, got %r."
    )

    def __init__(
        self, data: pd.DataFrame | dd.DataFrame, axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> None:
        if axis != AnnDataCONST.OBS:
            raise SidusValueError(self.AXIS_PINNED, (AnnDataCONST.OBS, axis))
        self.data = data
        self.axis = axis
        self._compiler = SpatialFrameCompiler(data)

    @classmethod
    def _key_kind(cls, dtype: Any) -> str | None:
        """The promotion family of a key dtype; a categorical answers for its categories.

        Unsigned 64-bit integers are their own family: they have no common signed dtype.
        """
        plain = dtype.categories.dtype if isinstance(dtype, pd.CategoricalDtype) else dtype
        if plain in (np.dtype(np.uint64), pd.UInt64Dtype()):
            return "unsigned"
        if pd.api.types.is_integer_dtype(plain):
            return "integer"
        if pd.api.types.is_string_dtype(plain):
            return "string"
        return None

    @classmethod
    def _common_key_dtype(cls, frame_dtype: Any, other_dtype: Any) -> Any | None:
        """The dtype both sides of a key pair are promoted to, or ``None`` when none exists.

        Equal dtypes stand. Otherwise the frame's dtype is the common one -- a known
        categorical absorbs a plain key of its categories' kind, and one string variant
        absorbs another -- except that integers widen to ``int64`` (nullable when either
        side is), and a dask categorical with unknown categories takes a string annotation
        key's dtype -- its categories' dtype for a categorical key -- since its own kind
        cannot be checked without a compute; any other key against unknown categories has
        no promotion.
        """
        if frame_dtype == other_dtype:
            return frame_dtype
        is_categorical = isinstance(frame_dtype, pd.CategoricalDtype)
        if is_categorical and UNKNOWN_CATEGORIES in frame_dtype.categories:
            if cls._key_kind(other_dtype) != "string":
                return None
            if isinstance(other_dtype, pd.CategoricalDtype):
                return other_dtype.categories.dtype
            return other_dtype
        kind = cls._key_kind(frame_dtype)
        if kind is None or kind != cls._key_kind(other_dtype):
            return None
        if kind == "integer" and not is_categorical:
            dtypes = (frame_dtype, other_dtype)
            nullable = any(pd.api.types.is_extension_array_dtype(dtype) for dtype in dtypes)
            return pd.Int64Dtype() if nullable else np.dtype(np.int64)
        return frame_dtype

    def on_sampleid(self, expr: Select, sampleid: str | None = None) -> Select:  # noqa: ARG002
        """Return the plan ``expr`` unchanged (sampleid lives on the annotation side)."""
        return self._as_select(expr)

    def on_region(self, expr: Select, region: str | None = None) -> Select:  # noqa: ARG002
        """Return the plan ``expr`` unchanged (region lives on the annotation side)."""
        return self._as_select(expr)

    def select_masks(self, expr: Select) -> pd.Series | None:
        """Compile and execute the plan's filter as a row mask.

        Returns:
            A boolean Series aligned to the frame's rows, lazy for a dask frame, or
            ``None`` when the plan carries no filter.

        Raises:
            CompileError: If the filter reduces to a scalar rather than a mask.
        """
        selectable = self._as_select(expr)
        if selectable.where is None:
            return None
        return self._compiler.compile_filter(selectable.where)(self.data)

    def select_data(self, expr: Select) -> pd.Series | pd.DataFrame:
        """Return the data ``expr`` projects from the rows its filter selects.

        Args:
            expr: The plan to evaluate. Nothing projected returns the whole filtered frame.

        Returns:
            The projected values, lazy for a dask frame. One projection returns the
            bare read; several return a frame of the reads; nothing projected returns
            the frame itself, filtered.

        Raises:
            NotImplementedError: If the plan carries a ``groupby``, raised while compiling.
        """
        return self.compile(self._as_select(expr))(self.data)

    def compile(self, expr: Expr) -> _SpatialFrameExpr:
        """Lower ``expr`` against this engine's frame into a reusable artifact."""
        return self._compiler.compile(expr)

    def execute(
        self, expr: Expr | _SpatialFrameExpr, data: pd.DataFrame | dd.DataFrame | None = None
    ) -> pd.Series | pd.DataFrame:
        """Compile ``expr`` and run it against ``data``, defaulting to this frame."""
        compiled = self._compiler.compile(expr) if isinstance(expr, Expr) else expr
        return compiled(self.data if data is None else data)

    def merge(
        self,
        other: pd.DataFrame,
        left_on: str | tuple[str, str],
        right_on: str | tuple[str, str],
        how: JoinType | Literal["inner", "left"],
        data: pd.DataFrame | dd.DataFrame | None = None,
    ) -> pd.DataFrame | dd.DataFrame:
        """Merge the annotation relation ``other`` onto the frame, column-to-column.

        Both keys are columns at merge time: the frame's index is promoted when
        ``left_on`` names it, and a named index is set back afterwards, so the output
        keeps the frame's index. Frame columns the relation also carries are dropped so
        the annotation wins, frame-side duplicate keys are kept (many-to-one), and a
        GeoDataFrame keeps its class. The output holds the frame's columns, then the
        annotation key when its name differs from the frame's, then the labels; one key
        column when the names match.

        Key dtypes are promoted to a common dtype first (see
        :meth:`~.SpatialFrameEngine._common_key_dtype`): the annotation side is cast
        here, the frame side inside the per-chunk merge. An annotation key outside a
        categorical frame key's categories can match nothing and is dropped before the
        cast, so no null key is manufactured. A dask frame is merged per partition with
        ``other`` carried as one delayed graph key and explicit meta, so its partition
        count is preserved, its divisions are cleared, and nothing on the frame side is
        shuffled or computed. The meta is built by running the chunk on a non-empty
        stand-in for the frame's meta, so under ``left`` it reports the dtypes unmatched
        rows give the labels.

        Args:
            other: The annotation relation, carrying ``right_on`` as column(s).
            left_on: The frame-side binding key, a column or the index addressed by name.
            right_on: The annotation-side binding key, column(s) of ``other``.
            how: The join policy, ``inner`` or ``left``.
            data: The frame to merge onto, ``None`` for the engine's full frame.

        Returns:
            The annotated frame, of ``data``'s type and lazy when ``data`` is.

        Raises:
            MergeKeyTypeError: If a key pair has no common dtype to promote to.
        """
        frame = self.data if data is None else data
        left_keys, right_keys = _as_list(left_on), _as_list(right_on)
        policy = JoinType(how).value
        #
        promoted = {}
        for left, right in zip(left_keys, right_keys, strict=True):
            frame_dtype = (
                frame.dtypes[left]
                if left in frame.columns
                else make_meta(frame).index.get_level_values(left).dtype
            )
            target = self._common_key_dtype(frame_dtype, other[right].dtype)
            if target is None:
                raise MergeKeyTypeError(left, frame_dtype, right, other[right].dtype)
            if isinstance(target, pd.CategoricalDtype):
                other = other[other[right].isin(target.categories)]
            promoted[right] = target
        other = other.astype(promoted)
        #
        if not isinstance(frame, dd.DataFrame):
            return _merge_chunk(frame, other, left_keys, right_keys, policy)
        stand_in = meta_nonempty(make_meta(frame))
        meta = _merge_chunk(stand_in, other.iloc[:0], left_keys, right_keys, policy).iloc[:0]
        return frame.map_partitions(
            _merge_chunk,
            dask.delayed(other),
            left_keys,
            right_keys,
            policy,
            meta=meta,
            clear_divisions=True,
        )
