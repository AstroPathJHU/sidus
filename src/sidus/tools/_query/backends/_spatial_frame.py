"""Spatial frame backend, evaluating the query IR against a GeoDataFrame or a dask frame.

One engine spans both frame types through their shared pandas API, so every compiled
closure is single-path and stays lazy on dask input; materializing is the caller's
choice, except for a grouped plan. A grouped plan computes its grouped relation, which
is small and holds the plan's projection. The geometry column passes through a
projection as data, and a filter on it is refused because bounding-box filtering is
handler-side.

The engine is a :class:`~.MergableEngine`. The annotation relation is merged
column-to-column, in memory for a GeoDataFrame and per partition for a dask frame with
the relation broadcast as one graph key, so the frame is never shuffled, re-indexed, or
computed.
"""

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from typing import Any, ClassVar, Literal

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask.dataframe.utils import UNKNOWN_CATEGORIES, make_meta, meta_nonempty
from geopandas.array import GeometryDtype

from sidus.logging.exceptions import (
    CompileError,
    CompileLookUpError,
    MergeKeyTypeError,
    SidusValueError,
)
from sidus.logging.exceptions._query import CompileIncompatibleFilterError
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.tools._query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    Logical,
    Select,
    Where,
)
from sidus.tools._query._types import (
    AggregateOperator,
    JoinType,
    LogicalOperator,
    Operator,
    ReadShape,
)
from sidus.tools._query.backends._base import MergableEngine, QueryEngine
from sidus.tools._query.backends._groupby_utils import (
    KeyRefusal,
    compile_keys,
    compile_projection,
    finish_groups,
    project_groups,
    refuse_key,
    refuse_unprojected,
)
from sidus.utils._array_utils import is_uint64, mask_nullable
from sidus.utils._utils import _as_list


@dataclass(frozen=True)
class _SpatialFrameExpr(CompiledExpr):
    """A compiled closure over a spatial frame.

    ``axis`` and ``query_axis`` are the row axis. ``return_type`` separates a per-row
    result, which may serve as a mask, from a scalar reduction, which broadcasts in a
    comparison.
    """


def _merge_chunk(
    frame: pd.DataFrame,
    other: pd.DataFrame,
    left_on: list[str],
    right_on: list[str],
    how: str,
) -> pd.DataFrame:
    """Merge the annotation relation ``other`` onto one in-memory frame, column-to-column.

    Named index levels are promoted to columns so ``left_on`` may name one, then set back
    as the index. Frame columns the relation also carries are dropped so the annotation
    wins, and each frame key is cast to its annotation key's dtype, already promoted by
    the engine. The method form of ``merge`` keeps a GeoDataFrame's class, and the
    frame's ``attrs`` (a GeoDataFrame's ``transform``) are restored on the result. An
    unnamed index is replaced by a fresh ``RangeIndex``.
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

    Columns resolve against the schema of ``frame`` (its columns and index name) at
    compile time, and the closures run against any frame sharing that schema. Every
    closure uses only pandas API that dask evaluates lazily.

    Supported nodes are :class:`~.Column`, :class:`~.Alias`, :class:`~.Where`,
    :class:`~.Logical`, :class:`~.Agg`, :class:`~.GroupBy`, and :class:`~.Select`, grouped
    or not; a :class:`~.Join` is refused. Anything the frame cannot resolve raises.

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

    A raw result at a missing value is pandas' per-dtype answer;
    :meth:`~.SpatialFrameCompiler.compile_where` masks it to missing.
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
        AggregateOperator.NUNIQUE: lambda column: column.nunique(),
        AggregateOperator.MIN: lambda column: column.min(),
        AggregateOperator.MAX: lambda column: column.max(),
    }
    """Reductions over the row axis; each yields a scalar, lazy on dask.

    ``any`` and ``all`` read a missing entry as ``False``, as :class:`~.AnnDataEngine` does.
    ``nunique`` counts the distinct present values exactly, its memory following their
    number.
    """

    GROUPED_AGGS: ClassVar[dict[AggregateOperator, tuple[str, ...]]] = {
        AggregateOperator.ANY: ("sum", "count"),
        AggregateOperator.ALL: ("sum", "count"),
        AggregateOperator.MEAN: ("mean",),
        AggregateOperator.SUM: ("sum",),
        AggregateOperator.COUNT: ("count",),
        AggregateOperator.MIN: ("min",),
        AggregateOperator.MAX: ("max",),
    }
    """The library aggregations each reducer lowers onto in the group step's ``agg``.

    Neither dask nor a missing-skipping pandas ``all`` gives the identity of a group with no
    present value, so ``any`` and ``all`` are finished from the counts of true and of present
    entries. ``nunique``, which dask's ``agg`` refuses, has no entry.
    """

    def __init__(self, frame: pd.DataFrame | dd.DataFrame) -> None:
        self.frame = frame
        self.axis: Literal["obs"] = AnnDataCONST.OBS

    @staticmethod
    def _all_true(column: pd.Series) -> pd.Series:
        """An all-True mask aligned to ``column``; both halves are lazy on dask."""
        return ~column.isna() | column.isna()

    @staticmethod
    def _as_series(value: Any) -> pd.Series | dd.Series:
        """A one-entry series of the scalar ``value``; a dask scalar stays lazy."""
        return value.to_series() if isinstance(value, dd.Scalar) else pd.Series([value])

    @staticmethod
    def _one_row(names: list[str], values: list[Any]) -> pd.DataFrame:
        """A one-row frame of scalars; a dask scalar stays lazy."""
        first, *rest = values
        base = SpatialFrameCompiler._as_series(first)
        return base.to_frame(names[0]).assign(**dict(zip(names[1:], rest, strict=True)))

    @staticmethod
    def _kept_entries(read: _SpatialFrameExpr, keep: _SpatialFrameExpr) -> _SpatialFrameExpr:
        """Return ``read`` missing at each entry ``keep`` leaves out, lazy on dask.

        An integer or boolean read is made nullable first, so an integer stays exact and a dask
        frame's meta matches its values.
        """

        def _masked(data: pd.DataFrame | dd.DataFrame) -> pd.Series:
            """Read ``read`` on ``data``, missing where ``keep`` is False."""
            return mask_nullable(read(data), ~keep(data))

        return replace(read, fn=_masked)

    @staticmethod
    def _widened_to_int64(read: _SpatialFrameExpr) -> _SpatialFrameExpr:
        """Return ``read`` with an integer read other than ``uint64`` cast to ``int64``.

        A grouped ``sum`` reads its operand this way: pandas sums a narrower integer in its own
        dtype while every group's sum fits it and in the 64-bit dtype of its kind once one
        does not, so the summed dtype would follow the values. A nullable read takes ``Int64``.
        """

        def _widened(data: pd.DataFrame | dd.DataFrame) -> pd.Series:
            """Read ``read`` on ``data``, an integer read other than ``uint64`` as ``int64``."""
            values = read(data)
            dtype = values.dtype
            if dtype in (
                np.dtype(np.uint64),
                pd.UInt64Dtype(),
            ) or not pd.api.types.is_integer_dtype(dtype):
                return values
            nullable = pd.api.types.is_extension_array_dtype(dtype)
            return values.astype(pd.Int64Dtype() if nullable else np.dtype(np.int64))

        return replace(read, fn=_widened)

    @classmethod
    def _project(cls, columns: tuple[_SpatialFrameExpr, ...]) -> Callable[[Any], Any]:
        """Return the closure producing the projection.

        Nothing projected is the frame itself. One column is its read, renamed by its alias
        when it has one. Several are a frame of the reads, built on the source frame so a
        scalar broadcasts and a GeoDataFrame keeps its class; all-scalar columns give one
        row.
        """
        if not columns:
            return lambda data: data
        names = [column.output_label for column in columns]
        if len(columns) == 1:
            column = columns[0]
            if column.label is None or column.return_type == QueryCONST.SCALAR:
                return column
            return lambda data: column(data).rename(column.output_label)
        if all(column.return_type == QueryCONST.SCALAR for column in columns):
            return lambda data: cls._one_row(names, [column(data) for column in columns])
        reads = dict(zip(names, columns, strict=True))
        return lambda data: data.assign(**{name: read(data) for name, read in reads.items()})[
            names
        ]

    @classmethod
    def _reduce_groups(
        cls, grouped: Any, reducers: dict[int, AggregateOperator]
    ) -> pd.DataFrame:
        """Reduce each operand per group into a computed relation, its keys leading.

        ``grouped`` names every column by its position, and ``reducers`` holds each operator
        by its column's position. Every reducer :attr:`~.SpatialFrameCompiler.GROUPED_AGGS`
        names lowers onto one ``agg``. A ``nunique`` reducer is its own grouped reduction,
        computed with the ``agg`` and joined onto its groups by key; its memory follows the
        number of distinct group and value pairs.
        """
        spec = {
            at: list(cls.GROUPED_AGGS[op])
            for at, op in reducers.items()
            if op in cls.GROUPED_AGGS
        }
        distinct = {at: grouped[at].nunique() for at in reducers if at not in spec}
        out, distinct = dask.compute(grouped.agg(spec) if spec else grouped.count(), distinct)
        #
        relation = out.index.to_frame(index=False)
        for at, op in reducers.items():
            if at in distinct:
                column = distinct[at].reindex(out.index)
            elif op in (AggregateOperator.ANY, AggregateOperator.ALL):
                trues, present = out[(at, "sum")], out[(at, "count")]
                value = trues > 0 if op is AggregateOperator.ANY else trues == present
                column = (value & (present > 0)).astype(bool)
            else:
                column = out[(at, cls.GROUPED_AGGS[op][0])]
            relation[at] = column.reset_index(drop=True)
        return relation

    def compile_column(self, expr: Column) -> _SpatialFrameExpr:
        """Read a frame column, or the index when ``field`` names it and no column does."""
        facets = {
            "layer_name": expr.layer_name,
            "id_column": expr.id_column,
            "table_key": None if expr.table_key == self.axis else expr.table_key,
            "slots": expr.slots,
            "indexed_by": expr.indexed_by,
        }
        for facet, value in facets.items():
            if value is not None:
                raise CompileError(CompileError.FRAME_FACET, expr.field, facet, value)
        #
        key = expr.column_key
        from_index = key not in self.frame.columns
        if from_index and (key is None or key != self.frame.index.name):
            raise CompileLookUpError(key, expr.table_key, self.axis, self.axis, exists=False)

        def read(data: pd.DataFrame | dd.DataFrame) -> pd.Series:
            """Read the column, or the index, from a frame chunk."""
            return data.index.to_series() if from_index else data[key]

        return _SpatialFrameExpr(
            fn=read,
            table_key=expr.table_key,
            column_key=key,
            axis=self.axis,
            query_axis=self.axis,
            column_label=expr.output_label,
            instance_key=expr.instance_key,
        )

    def compile_alias(self, expr: Alias) -> _SpatialFrameExpr:
        """Compile the aliased expression, keeping the output name on the artifact."""
        return replace(self.compile(expr.expression), label=expr.label)

    def compile_where(self, expr: Where) -> _SpatialFrameExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op.

        A literal value is wrapped as a scalar artifact so both sides evaluate alike; a
        scalar reduction broadcasts against the column. A per-row comparison is a nullable
        boolean mask, missing wherever a per-row side is missing, so no operator matches a
        missing value and ``not`` keeps it missing.
        """
        column = self.compile(expr.column)
        if column.column_key == getattr(self.frame, "active_geometry_name", None):
            raise CompileError(
                CompileError.GEOMETRY_PREDICATE,
                getattr(self.frame, "active_geometry_name", None),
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

    def _compile_reduced(
        self, reduction: Agg, *, grouped: bool = False
    ) -> tuple[_SpatialFrameExpr, _SpatialFrameExpr | None]:
        """Compile a reduction's operand and its own filter, ``None`` when it carries none.

        The geometry column is refused, and when ``grouped`` so is a ``min`` or ``max`` of a
        non-numeric column. Under a filter, so is a scalar operand, which has no rows to keep.
        """
        operand = reduction.column
        read = self.compile(operand)
        dtype = self._dtype_of(read) if isinstance(operand.bare, Column) else None
        if isinstance(operand, Column) and isinstance(dtype, GeometryDtype):
            raise CompileError(CompileError.GEOMETRY_VALUE, [read.output_label])
        if grouped and not AggregateOperator.takes_dtype_per_list(reduction.operator, dtype):
            raise CompileError(
                CompileError.NON_NUMERIC_EXTREME, reduction.operator.value, read.output_label
            )
        if reduction.where is None:
            return read, None
        #
        keep = self.compile_filter(reduction.where)
        if read.return_type == QueryCONST.SCALAR:
            raise CompileIncompatibleFilterError(
                read.output_label,
                QueryCONST.SCALAR,
                read.column_key,
                ReadShape.FLAT,
                keep.column_key,
            )
        return read, keep

    def compile_agg(self, expr: Agg) -> _SpatialFrameExpr:
        """Reduce a column over the row axis to a scalar.

        The result is a scalar, lazy on dask, that broadcasts in comparisons and mixed
        projections; a missing result is ``NaN``. A reduced operand is one value, reduced as a
        read of one entry. A reduction carrying its own filter reduces only the rows the filter
        keeps, and gives its identity when it keeps none. The reduction clears the operand's
        ``instance_key``.
        """
        operand, keep = self._compile_reduced(expr)
        op = expr.operator
        reduce_ = self.REDUCERS[op]
        one_entry = operand.return_type == QueryCONST.SCALAR

        def _reduce_kept(data: pd.DataFrame | dd.DataFrame) -> Any:
            """Reduce the rows ``keep`` keeps, or every row; none kept gives the identity."""
            values = operand(data)
            if one_entry:
                values = (
                    values.to_series()
                    if isinstance(values, dd.Scalar)
                    else pd.Series([values])
                )
            if keep is None:
                out = reduce_(values)
            else:
                kept = keep(data)
                out = reduce_(values[kept])
                if op is AggregateOperator.ALL:
                    # `all` of no row is True; a reduction keeping no row is its identity
                    return out & kept.any()
            # in memory a nullable read with no present value reduces to `NA`, where a dask
            # frame gives the identity `NaN`
            return np.nan if out is pd.NA else out

        #
        return replace(
            operand,
            fn=_reduce_kept,
            axis=None,
            return_type=QueryCONST.SCALAR,
            instance_key=None,
        )

    def compile_filter(self, expr: Expr) -> _SpatialFrameExpr:
        """Compile a plan's or a reduction's filter, refusing one that reduces to a scalar.

        The filter is a plain boolean mask, lazy on dask; missing entries are ``False`` so they
        are never selected.
        """
        mask = self.compile(expr)
        if mask.return_type != QueryCONST.VALUES:
            raise CompileError(CompileError.NOT_A_MASK, expr.kind, mask.return_type)
        # a dask filter keyed by a bare `astype` returns the key instead of the rows
        # (dask's AsType rewrites its parent Filter even as the predicate), so the cast
        # is not the mask's last operation; observed in dask 2026.7.1
        return replace(
            mask, fn=lambda data: mask(data).fillna(value=False).astype(bool) & True
        )

    def _dtype_of(self, read: _SpatialFrameExpr) -> Any:
        """Return the source dtype of a column read, the index's when it reads the index."""
        return (
            self.frame.dtypes[read.column_key]
            if read.column_key in self.frame.columns
            else self.frame.index.dtype
        )

    def _compile_key(
        self, key: Column, listed: Sequence[Any]
    ) -> tuple[_SpatialFrameExpr, dict[KeyRefusal, Any]]:
        """Compile a grouping key with its refusals, geometry included.

        ``listed`` are the values the plan's explicit group sequence lists for this key.
        """
        read = self.compile(key)
        dtype = self._dtype_of(read)
        if isinstance(dtype, GeometryDtype):
            return read, {KeyRefusal.GEOMETRY: read.output_label}
        return read, refuse_key(read.output_label, dtype, listed)

    def compile_groupby(self, expr: GroupBy) -> _SpatialFrameExpr:
        """Compile the grouping keys into one read returning each key's series by column.

        The artifact carries each key's compiled read in ``reads``.
        """
        reads = compile_keys(expr, self._compile_key)
        return _SpatialFrameExpr(
            fn=lambda data: {key: read(data) for key, read in reads.items()},
            axis=self.axis,
            query_axis=self.axis,
            reads=reads,
        )

    def _compile_operand(self, reduction: Alias | Agg) -> tuple[_SpatialFrameExpr, list[str]]:
        """Compile a grouped reduction's operand, carrying its operator and any alias.

        The operand is returned with its output column name. An entry the reduction's own
        filter does not keep is missing, so its group stays and reduces only the rows kept.
        ``sum`` reads an integer operand other than ``uint64`` in ``int64``, and ``any`` and
        ``all`` read the operand's truth.
        """
        bare = reduction.bare
        read, keep = self._compile_reduced(bare, grouped=True)
        read = replace(
            read,
            label=reduction.label if isinstance(reduction, Alias) else read.label,
            operator=bare.operator,
        )
        if bare.operator is AggregateOperator.SUM:
            read = self._widened_to_int64(read)
        if keep is not None:
            read = self._kept_entries(read, keep)
        if bare.operator not in (AggregateOperator.ANY, AggregateOperator.ALL):
            return read, [read.output_label]

        def _truth(data: pd.DataFrame | dd.DataFrame) -> pd.Series:
            """Read whether each entry is nonzero, missing where the operand is missing."""
            values = read(data)
            return (values != 0).astype("boolean").mask(values.isna())

        return replace(read, fn=_truth), [read.output_label]

    def _compile_grouped(self, expr: Select) -> _SpatialFrameExpr:
        """Lower a grouped plan into one ``groupby`` over the rows the plan's filter keeps.

        The keys and operand reads are assigned as columns named by position and reduced per
        group, lazy on dask; the result is computed at the group boundary, before the finishing
        step imposes the plan's order and the plan's projection is selected under its labels.
        """
        refuse_unprojected(expr)
        keys = self.compile(expr.groupby)
        reads, names = compile_projection(expr, self._compile_operand)
        mask = None if expr.where is None else self.compile_filter(expr.where)
        #
        groupby, sources = expr.groupby, expr.grouped_sources()
        labels = list(range(len(keys.reads)))
        reducers = dict(enumerate((read.operator for read in reads), len(labels)))

        def _group_step(data: pd.DataFrame | dd.DataFrame) -> pd.DataFrame:
            """Group the kept rows, reduce each operand per group, and project the groups."""
            kept = data if mask is None else data[mask(data)]
            values = (*keys(kept).values(), *(read(kept) for read in reads))
            # a dask frame assigns only string column names, so each is cast to its position
            columns = {str(at): value for at, value in enumerate(values)}
            participants = (
                kept.assign(**columns)[list(columns)]
                .rename(columns=int)
                .reset_index(drop=True)
                .dropna(subset=labels)
            )
            grouped = participants.groupby(labels, observed=True, sort=False)
            relation = finish_groups(self._reduce_groups(grouped, reducers), groupby, reducers)
            return project_groups(relation, groupby, sources, names)

        return _SpatialFrameExpr(fn=_group_step, axis=self.axis, query_axis=self.axis)

    def compile_select(self, expr: Select) -> _SpatialFrameExpr:
        """Filter the frame, then project.

        The filter applies to the frame first, so a projected reduction summarizes the
        selected rows; nothing projected returns the whole filtered frame. A grouped plan
        returns its computed grouped relation, which holds the plan's projection.
        """
        if expr.groupby is not None:
            return self._compile_grouped(expr)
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
    QueryEngine[pd.DataFrame | dd.DataFrame, _SpatialFrameExpr], MergableEngine
):
    """Executes query plans against one spatial frame and merges annotations onto it.

    Owns a :class:`~.SpatialFrameCompiler` for lowering and the frame for execution.
    :meth:`~.SpatialFrameEngine.merge` implements the merge operation. Results are
    lazy for a dask frame, where a mask is a dask Series, a projection a dask collection,
    and a merge a dask frame with its partitions preserved.

    Args:
        data: The frame queries run against, a GeoDataFrame or a dask frame; also resolves
            columns at compile time.
        axis: The axis queries join on, which must be ``"obs"``.
    """

    AXIS_PINNED: ClassVar[str] = (
        "A spatial frame has rows only; queries join on axis %r, got %r."
    )

    def __init__(
        self, data: pd.DataFrame | dd.DataFrame, axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> None:
        if axis != AnnDataCONST.OBS:
            raise SidusValueError(self.AXIS_PINNED, AnnDataCONST.OBS, axis)
        self.data = data
        self.axis = axis
        self._compiler = SpatialFrameCompiler(data)

    @classmethod
    def _key_kind(cls, dtype: Any) -> str | None:
        """The promotion family of a key dtype; a categorical answers for its categories.

        Unsigned 64-bit integers are their own family, having no common signed dtype.
        """
        plain = dtype.categories.dtype if isinstance(dtype, pd.CategoricalDtype) else dtype
        if is_uint64(plain):
            return "unsigned"
        if pd.api.types.is_integer_dtype(plain):
            return "integer"
        if pd.api.types.is_string_dtype(plain):
            return "string"
        return None

    @classmethod
    def _common_key_dtype(cls, frame_dtype: Any, other_dtype: Any) -> Any | None:
        """The dtype both sides of a key pair are promoted to, or ``None`` when none exists.

        Equal dtypes stand. Otherwise the frame's dtype is the common one, so a known
        categorical absorbs a plain key of its categories' kind, and one string variant
        absorbs another. Integers widen to ``int64``, nullable when either side is. A dask
        categorical with unknown categories takes a string annotation key's dtype (its
        categories' dtype for a categorical key), since its own kind cannot be checked
        without a compute; any other key against unknown categories has no promotion.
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
        """Return ``expr`` unchanged, since sampleid lives on the annotation side."""
        return self._as_select(expr)

    def on_region(self, expr: Select, region: str | None = None) -> Select:  # noqa: ARG002
        """Return ``expr`` unchanged, since region lives on the annotation side."""
        return self._as_select(expr)

    def select_masks(self, expr: Select) -> pd.Series | None:
        """Compile and execute the plan's filter as a row mask.

        Returns:
            A boolean Series aligned to the frame's rows, lazy for a dask frame, or
            ``None`` when the plan carries no filter.

        Raises:
            QueryFormRefusalError: If the plan groups; its groups are read through
                :meth:`~.SpatialFrameEngine.select_data`.
        """
        selectable = self._as_select(expr, "mask")
        if selectable.where is None:
            return None
        return self._compiler.compile_filter(selectable.where)(self.data)

    def select_data(self, expr: Select) -> pd.Series | pd.DataFrame:
        """Return the data ``expr`` projects from the rows its filter selects.

        One projection returns its read; several return a frame of the reads; nothing
        projected returns the filtered frame. The result is lazy for a dask frame, except
        that a grouped plan returns its computed grouped relation, which holds the plan's
        projection, one row per group.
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
        right: pd.DataFrame,
        left_on: str | tuple[str, str],
        right_on: str | tuple[str, str],
        how: JoinType | Literal["inner", "left"],
        left: pd.DataFrame | dd.DataFrame | None = None,
    ) -> pd.DataFrame | dd.DataFrame:
        """Merge the annotation relation ``right`` onto the frame, column-to-column.

        The frame's index is promoted to a column when ``left_on`` names it and set back
        afterwards. Frame columns the relation also carries are dropped so the annotation
        wins, frame-side duplicate keys are kept (many-to-one), and a GeoDataFrame keeps
        its class. The output holds the frame's columns, then the annotation key when its
        name differs from the frame's, then the labels.

        Key dtypes are promoted to a common dtype first (see
        :meth:`~.SpatialFrameEngine._common_key_dtype`), with the annotation side cast
        here and the frame side inside the per-chunk merge. An annotation key outside a
        categorical frame key's categories can match nothing and is dropped before the
        cast, so no null key is manufactured. A dask frame is merged per partition with
        ``other`` carried as one delayed graph key and explicit meta, so its partition
        count is preserved, its divisions are cleared, and nothing is shuffled or
        computed. The meta comes from running the chunk on a non-empty stand-in, so under
        ``left`` it reports the dtypes unmatched rows give the labels.

        Args:
            right: The annotation relation, carrying ``right_on`` as column(s).
            left_on: The frame-side binding key, a column or the index addressed by name.
            right_on: The annotation-side binding key, column(s) of ``right``.
            how: The join policy, ``inner`` or ``left``.
            left: The frame to merge onto, ``None`` for the engine's full frame.

        Returns:
            The annotated frame, of ``left``'s type and lazy when ``left`` is.
        """
        frame = self.data if left is None else left
        left_keys, right_keys = _as_list(left_on), _as_list(right_on)
        #
        promoted = {}
        #
        for lf, rt in zip(left_keys, right_keys, strict=True):
            frame_dtype = (
                frame.dtypes[lf]
                if lf in frame.columns
                else make_meta(frame).index.get_level_values(lf).dtype
            )
            target = self._common_key_dtype(frame_dtype, right[rt].dtype)
            if target is None:
                raise MergeKeyTypeError(lf, frame_dtype, rt, right[rt].dtype)
            if isinstance(target, pd.CategoricalDtype):
                right = right[right[rt].isin(target.categories)]
            promoted[rt] = target
        #
        right = right.astype(promoted)
        #
        if not isinstance(frame, dd.DataFrame):
            return _merge_chunk(frame, right, left_keys, right_keys, JoinType(how).value)
        #
        args = (left_keys, right_keys, JoinType(how).value)
        meta = _merge_chunk(meta_nonempty(make_meta(frame)), right.iloc[:0], *args).iloc[:0]
        return frame.map_partitions(
            _merge_chunk, dask.delayed(right), *args, meta=meta, clear_divisions=True
        )
