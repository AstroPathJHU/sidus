"""Query-related exceptions for sidus."""

from typing import Any, ClassVar

import awkward as ak
import numpy as np

from sidus.logging.exceptions._base_exceptions import (
    SidusError,
    SidusTypeError,
    SidusValueError,
)


class CompileError(SidusValueError):
    """Raised when a query expression cannot be lowered by a backend."""

    MIXED_AXIS: ClassVar[str] = (
        "Cannot combine on different axes (%s and %s). Reduce one with an aggregation first."
    )
    MIXED_SOURCE: ClassVar[str] = (
        "Cannot combine arrays from different sources (%r and %r); their layouts are "
        "incompatible. Reduce one with an 'any'/'all' aggregation first."
    )
    NOT_A_MASK: ClassVar[str] = "A %r expression produced %r, not a boolean mask."
    UNREACHED_PROJECTION: ClassVar[str] = (
        "A filter on the %r query axis does not reach the projection(s) %s, bound to the %r "
        "axis; query along the %r axis, or project only reads the filter reaches."
    )
    NON_FLAT_BESIDE: ClassVar[str] = (
        "Cannot read %r, a %s read, beside %r in one relation: every column of a frame "
        "holds one value per row. Project it alone, or reduce it to one value per row first."
    )
    OPPOSITE_AXIS_FILTER: ClassVar[str] = (
        "Cannot filter the reduction of %r by a predicate on the %r axis, opposite the "
        "plan's %r axis: a reduction's filter keeps entries of its own operand. Put the "
        "predicate in the plan's filter, where it restricts the relation."
    )
    INDEXED_READ: ClassVar[str] = (
        "Cannot read %r through the index fields %r: an indexed read takes a ragged field "
        "through ragged index fields, and %r is a %s read. Name a ragged field and ragged "
        "integer index fields."
    )

    FRAME_FACET: ClassVar[str] = (
        "Column %r carries %s=%r, which addresses an AnnData table; a spatial frame has "
        "only its columns and its index."
    )
    GEOMETRY_PREDICATE: ClassVar[str] = (
        "Cannot filter on the geometry column %r; spatial predicates are not compiled. "
        "Filter by bounding box through the handler's 'bbox' argument instead."
    )
    UNSIGNED_REDUCTION_FILTER: ClassVar[str] = (
        "Cannot filter the reduction of %r, whose dtype is %s: a filtered reduction takes "
        "no unsigned 64-bit operand. Cast the column to a signed integer or floating-point "
        "dtype first."
    )

    KEY_SHAPE: ClassVar[str] = (
        "Cannot group by %s: a grouping key is a column of the plan's axis that holds one "
        "value, or one list of values, per row and is not floating-point, since a key names "
        "a group by equality. Key on such a column, casting a floating-point one to an "
        "integer or binning it, for example with pandas.cut, first."
    )
    UNPROJECTED_GROUPING: ClassVar[str] = (
        "Cannot run a plan grouped by %r that projects nothing: a grouped plan returns its "
        "projection. Project a grouping key or a reduction, as in "
        "select(column=['leiden', agg('score', 'mean')], groupby=['leiden'])."
    )
    GEOMETRY_VALUE: ClassVar[str] = (
        "Cannot group by or reduce the geometry column(s) %s: a grouping key and a reduction "
        "take plain values only. Use a non-geometry column, and count another column for "
        "group sizes."
    )
    FOREIGN_GROUP: ClassVar[str] = (
        "The explicit group sequence lists values outside a categorical key's categories, "
        "as (key, values, categories): %s. List only values of each key's categories."
    )
    RAGGED_STRUCTURE: ClassVar[str] = (
        "Cannot pair the ragged field %r with the ragged field(s) %s, whose list structures "
        "differ from its own: a filter, a comparison, and a grouped plan pair ragged fields "
        "record by record, and a field read through index fields holds its records in their "
        "order, not its store's. Pair fields of one list structure, each read through the "
        "same index fields or none, or reduce one to a per-row value first, as in "
        "mean(mean(col))."
    )
    BLOCK_SHAPE: ClassVar[str] = (
        "Cannot reduce %r, a %s read, in this grouped plan: a block is the plan's one block, "
        "reduced without an alias under flat keys on the plan's axis, and its column names "
        "repeat no key or reduced label (repeated: %s). Run one plan per block, keyed on "
        "flat columns of the plan's axis, and alias any other projection its columns' names "
        "collide with."
    )
    SPARSE_BLOCK_FILTER: ClassVar[str] = (
        "Cannot filter the sparse block %r by a predicate that reads anything other than "
        "its own values against literals: hiding its entries would densify the store. "
        "Compare the block's own values with literals, or filter rows by a flat column."
    )
    DISTINCT_BLOCK: ClassVar[str] = (
        "Cannot count the distinct values of %r, a %s read: 'nunique' counts the values of "
        "one column, so it takes a flat read, a pinned feature, or a ragged field. Count a "
        "pinned feature of the matrix or layer instead."
    )
    NON_NUMERIC_EXTREME: ClassVar[str] = (
        "Cannot take the %s of %r, which is not numeric, per group or per list: a grouped "
        "'min' or 'max', or one over a ragged field, takes numbers. Reduce a numeric column; "
        "a flat column of strings takes 'min' and 'max' without grouping."
    )

    @staticmethod
    def layout_of(data: Any) -> str:
        """Return the spelling of an evaluated read: ``ragged[n]`` or ``shape (...)``."""
        return (
            f"ragged[{len(data)}]" if isinstance(data, ak.Array) else f"shape {np.shape(data)}"
        )


class CompileKindMismatchError(CompileError):
    """Raised when a comparison is attempted between incompatible kinds of values."""

    KIND_MISMATCH: ClassVar[str] = (
        "Field %r holds %s values and cannot be compared with the %s value %r. Give a "
        "value of the field's kind."
    )

    def __init__(self, field: str, refused: tuple[type, type] | type, value: Any) -> None:
        kinds = ("string", "numeric") if isinstance(refused, tuple) else ("numeric", "string")
        super().__init__(self.KIND_MISMATCH, field, *kinds, value)


class CompileIncompatibleComparisonError(CompileError):
    """Raised when a comparison is attempted between incompatible expressions."""

    INCOMPATIBLE_COMPARISON: ClassVar[str] = (
        "Cannot compare expressions with incompatible outputs: left is %s; right is "
        "%s. Align the outputs, or reduce one side first."
    )

    def __init__(self, left: Any, right: Any) -> None:
        super().__init__(
            self.INCOMPATIBLE_COMPARISON, self.layout_of(left), self.layout_of(right)
        )


class CompileIncompatibleFilterError(CompileError):
    """Raised when a filter is incompatible with the read it filters."""

    INCOMPATIBLE_FILTER: ClassVar[str] = (
        "Cannot filter %r with a mask of an incompatible shape: it reads %s and the mask "
        "reads %s. Filter a read of the mask's shape, or reduce the mask with an "
        "aggregation onto the query axis first."
    )

    def __init__(
        self, name: str, column: Any, column_key: str | None, mask: Any, mask_key: str | None
    ) -> None:
        col = column if column_key is None else f"{column} {column_key!r}"
        mask = mask if mask_key is None else f"{mask} {mask_key!r}"
        super().__init__(self.INCOMPATIBLE_FILTER, name, col, mask)


class MergeKeyTypeError(SidusTypeError):
    """Raised when a merge key pair has no common dtype to promote to."""

    NAME: ClassVar[str] = "right_on' key '%s"
    EXPECTED: ClassVar[str] = (
        "a dtype promotable with the frame key '%s' of dtype '%s': integer with integer, "
        "string with string, or a value of the frame key's categories"
    )

    def __init__(self, left_on: str, left_dtype: Any, right_on: str, right_dtype: Any) -> None:
        super().__init__(
            self.NAME % right_on,
            self.EXPECTED % (left_on, left_dtype),
            right_on,
            possible_type=right_dtype,
        )


class QueryPlanTypeError(SidusError, TypeError):
    """Raised when an engine's selection entry point is handed an expression that is not a plan.

    Args:
        node: The input given in place of a :class:`~.Select`; the message names its
            ``kind``, or its type when it is not an expression.
    """

    NOT_A_PLAN: ClassVar[str] = (
        "The engine's selection entry points take a plan; got a %r. Build one with select()."
    )

    def __init__(self, node: Any) -> None:
        kind = str(getattr(node, "kind", type(node).__name__))
        super().__init__(self.NOT_A_PLAN % kind)


class QueryPlanShapeError(SidusValueError):
    """Raised when a plan's shape gives it no well-defined output, as it is parsed or built.

    Each message names the offending columns.
    """

    GROUPED_PROJECTION: ClassVar[str] = (
        "The projections %s must each be a grouping key or an aggregation over a non-key "
        "column under the groupby on %s. Key on each, reduce it, or drop it."
    )

    DUPLICATE_LABEL: ClassVar[str] = (
        "Each output label in %s is projected more than once. Alias all but one projection "
        "under each label."
    )

    OMITTED_KEY_LABEL: ClassVar[str] = (
        "Each projected label names a grouping key the projection omits: %s. Alias each "
        "such projection to a label that names no grouping key, or project the key."
    )

    CONSTRAINED_KEY: ClassVar[str] = (
        "A '%s' expression cannot be used as a '%s' type clause. Got %s."
    )

    LABELED_KEY: ClassVar[str] = (
        "Cannot label the grouping keys %s in the grouping: a grouped plan names its output "
        "columns in its projection. Group by the bare column and label it where it is "
        "projected, as in select(column=[col('leiden').alias('cluster'), agg('score', "
        "'mean')], groupby=['leiden'])."
    )

    REPEATED_KEY: ClassVar[str] = (
        "The grouping keys %s are each given more than once. Give each key once."
    )

    MISSING_GROUP: ClassVar[str] = (
        "The explicit group sequence holds None for the grouping key %r, and a missing "
        "key names no group. Fill the column first."
    )

    GROUP_SHAPE: ClassVar[str] = (
        "The explicit group sequence lists %d sequence(s) of values, of length(s) %s, for "
        "the grouping keys %s paired by %r. List one sequence of values per key, equal in "
        "length when paired by 'zip'."
    )


class QueryFormRefusalError(SidusValueError):
    """Raised when an output form cannot hold what a selection returns."""

    GROUPED_PLAN: ClassVar[str] = (
        "The %s form cannot hold the grouped relation of a plan grouped on %s. Read a "
        "grouped plan through the data form, which returns its grouped relation."
    )
    INDEXED_FILTER: ClassVar[str] = (
        "The subset-table form cannot cut a store by a filter over %r read through %r, "
        "whose mask has the index fields' list structure. Cut the store with an IndexedBy "
        "predicate, which marks the records the index fields name, or read the indexed "
        "values through the data form."
    )
    UNGROUPED_ELEMENT: ClassVar[str] = (
        "The selection's grouped relation, grouped on %s, cannot hold the %s element %r, "
        "whose query does not group. Name each element alone, or select only elements "
        "whose queries group."
    )


class JoinQueryGrainError(SidusValueError):
    """Raised when a joined plan's table holds more than one row for a binding value."""

    REPEATED_BINDING: ClassVar[str] = (
        "Table %r repeats %d value(s) of the binding %r %s (e.g. %r). An annotation "
        "attaches at most one table row to each element row: bind on columns that name "
        "one row of the table, restrict with a 'where' that keeps one row per binding "
        "value, or reduce the table to one row per binding value first."
    )

    def __init__(
        self,
        right_on: list[str],
        right_name: str,
        sample: str | None,
        region: str | None,
        repeated: Any,
    ) -> None:
        first = next(repeated.itertuples(index=False, name=None))
        example = first[0] if len(first) == 1 else first
        applied = [
            f"{kind} {value!r}"
            for kind, value in (("sample", sample), ("region", region))
            if value is not None
        ]
        restriction = (
            f"filtered to {' and '.join(applied)}" if applied else "with no filtering applied"
        )
        super().__init__(
            self.REPEATED_BINDING, right_name, len(repeated), right_on, restriction, example
        )


class InvalidDtypeError(SidusValueError):
    """Raised when a field is not found in the table."""

    INVALID_INITIAL_FIELD: ClassVar[str] = (
        "Field %r dtype was not valid for table_key:%r, table_name:%r, and dtype:%r. "
        "Check that the dtype is valid and that the table is correct."
    )

    def __init__(self, field: str, table_key: str, table_name: str, dtype: str) -> None:
        super().__init__(self.INVALID_INITIAL_FIELD, field, table_key, table_name, dtype)


class CompileLookUpError(CompileError):
    """Raised when a table lookup fails during compilation."""

    INVALID_FIELD: ClassVar[str] = (
        "Column key %r was invalid for table key %r and query axis %r. "
    )

    CROSS_AXIS_COLUMN: ClassVar[str] = (
        "The key is a metadata column for the axis %r. When querying across axes, use "
        "an 'id_column' (accepted as 'var_column' or 'obs_column') and the field name "
        "as the index. To read the column itself, query along the input axis "
        "or reduce it with an aggregation onto the query axis."
    )
    OWN_AXIS_NAME: ClassVar[str] = (
        "The key is an index for the axis %r. When querying along the same axis, specify "
        "a column. To read along the index itself, query along the opposite axis. "
        "When querying across axes, use an 'id_column' (accepted as 'var_column' or "
        "'obs_column') and the field name as the index."
    )
    NON_UNIQUE_ID: ClassVar[str] = (
        "The key contains duplicate values on the axis %r, and cannot resolve to a "
        "single position. The key must resolve to unique values to extract the feature data."
    )
    COULD_NOT_RESOLVE: ClassVar[str] = (
        "The key could not be found on the axis %r. This may be due to a "
        "missing or invalid field."
    )

    def __init__(
        self,
        column_key: str,
        table_key: str,
        query_axis: str,
        axis: str,
        *,
        is_unique: bool = True,
        exists: bool = True,
    ) -> None:
        if exists and is_unique:
            msg = self.OWN_AXIS_NAME if query_axis == axis else self.CROSS_AXIS_COLUMN
        elif not exists:
            msg = self.COULD_NOT_RESOLVE
        elif not is_unique:
            msg = self.NON_UNIQUE_ID
        else:
            msg = self.COULD_NOT_RESOLVE
        #
        super().__init__(self.INVALID_FIELD + msg, column_key, table_key, query_axis, axis)


class QueryMaskError(SidusValueError):
    """Raised when a mask is asked for without the one table it is read from."""

    MASK_NEEDS_ONE_TABLE: ClassVar[str] = (
        "A mask needs exactly one resolved table, but the query resolved %d elements "
        "%r. Select one table, for example with 'tables' or 'sampleid'."
    )
    """Message raised when a mask is asked for over zero or several resolved tables."""

    MASK_NEEDS_A_TABLE: ClassVar[str] = (
        "A mask is read from a table, but none of the %d resolved element(s) %r is a "
        "table. Name a table, or resolve one with 'tables' or 'element_type'."
    )
    """Message raised when a mask is asked for from a non-table element or no table."""

    def __init__(self, msg: str, n_elements: int, element_ids: list) -> None:
        super().__init__(msg, n_elements, element_ids)


class QueryMaskShapeError(SidusValueError):
    """Raised when a subset table's mask comes from an obsm or varm store nothing projects."""

    WIDE_UNPROJECTED: ClassVar[str] = (
        "Selecting rows along %r needs one boolean per row, but the filter was read from "
        "the multi-column store %s, which holds several booleans per row. Project the "
        "store to mask it in the subset table, reduce the predicate onto the %r axis with "
        "an 'any' or 'all' aggregation, or read the mask itself with 'query_mask'."
    )

    def __init__(self, axis: str, store: str) -> None:
        super().__init__(self.WIDE_UNPROJECTED, axis, store, axis)
