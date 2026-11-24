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
    """Raised when an expression cannot be lowered by a backend."""

    MIXED_AXIS: ClassVar[str] = (
        "Cannot combine on different axes (%s and %s). Reduce one with an aggregation first."
    )
    MIXED_SOURCE: ClassVar[str] = (
        "Cannot combine arrays from different sources (%r and %r); their layouts are "
        "incompatible. Reduce one with an 'any'/'all' aggregation first."
    )
    NOT_A_MASK: ClassVar[str] = "A %r expression produced %r, not a boolean mask."
    UNREACHED_PROJECTION: ClassVar[str] = (
        "A filter on the %r query axis does not reach the projection %r, which is bound to "
        "the %r axis; query along the %r axis, or project a read the filter reaches."
    )
    NON_FLAT_BESIDE: ClassVar[str] = (
        "Cannot read %r, a %s read, beside %r in one relation: every column of a frame "
        "holds one value per row. Project it alone, or reduce it to one value per row first."
    )

    TABLE_ADDRESSED: ClassVar[str] = (
        "Column %r is addressed at the table %r, but a spatial frame engine reads only the "
        "frame's own columns. Route table-side columns through the annotation engine."
    )
    FRAME_FACET: ClassVar[str] = (
        "Column %r carries %s=%r, which addresses an AnnData table; a spatial frame has "
        "only its columns and its index."
    )
    GEOMETRY_PREDICATE: ClassVar[str] = (
        "Cannot filter on the geometry column %r; spatial predicates are not compiled. "
        "Filter by bounding box through the handler's 'bbox' argument instead."
    )

    KEY_SHAPE: ClassVar[str] = (
        "Cannot group by %r: a grouping key is a column of the plan's axis that holds one "
        "value, or one list of values, per row and is not floating-point, since a key names "
        "a group by equality. Key on such a column, casting a floating-point one to an "
        "integer or binning it, for example with pandas.cut, first."
    )
    GEOMETRY_VALUE: ClassVar[str] = (
        "Cannot %s the geometry column %r: a grouping key and a reduction take plain "
        "values only. Use a non-geometry column, and count another column for group sizes."
    )
    FOREIGN_GROUP: ClassVar[str] = (
        "The explicit group sequence lists %r for the categorical key %r, outside its "
        "categories %s. List only values of the key's categories."
    )
    RAGGED_STRUCTURE: ClassVar[str] = (
        "Cannot group over the ragged fields %r and %r, whose list structures differ: a "
        "grouped plan pairs its ragged fields record by record. Group over fields of one "
        "list structure, or reduce one to a per-row value first, as in mean(mean(col))."
    )
    BLOCK_SHAPE: ClassVar[str] = (
        "Cannot reduce %r, a %s read, in this grouped plan: a block is the plan's one block, "
        "reduced without an alias under flat keys on the plan's axis, and its column names "
        "repeat no key or reduced label. Run one plan per block, keyed on flat columns of "
        "the plan's axis, and alias any other projection its columns' names collide with."
    )
    SPARSE_BLOCK_FILTER: ClassVar[str] = (
        "Cannot filter the sparse block %r by a predicate that reads anything other than "
        "its own values against literals: hiding its entries would densify the store. "
        "Compare the block's own values with literals, or filter rows by a flat column."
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
    """Raised when a filter is incompatible with a projection."""

    INCOMPATIBLE_FILTER: ClassVar[str] = (
        "Cannot filter %r with a mask of an incompatible shape: the projection reads %s "
        "and the mask reads %s. Project a read of the mask's shape, or reduce the mask "
        "with an aggregation onto the query axis first."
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
    """Raised when a plan's shape gives it no well-defined output, checked as it is built.

    Each message names the offending column by its output label and ends with its remedies.
    """

    GROUPED_PROJECTION: ClassVar[str] = (
        "The projections %s must each be a grouping key or an aggregation over a non-key "
        "column under the groupby on %s. Key on each, reduce it, or drop it."
    )

    DUPLICATE_LABEL: ClassVar[str] = (
        "The output label %r is projected more than once. Alias one of the projections."
    )

    KEY_LABEL_CONFLICT: ClassVar[str] = (
        "The grouping key %r is labeled %r in the grouping and %r in the projection. Give "
        "the key one label."
    )

    MISSING_GROUP: ClassVar[str] = (
        "The explicit group sequence holds None for the grouping key %r, and a missing "
        "key names no group. Fill the column first."
    )


class QueryFormRefusalError(SidusValueError):
    """Raised when a form cannot hold the grouped relation a selection returns."""

    GROUPED_PLAN: ClassVar[str] = (
        "The %s form cannot hold the grouped relation of a plan grouped on %s. Read a "
        "grouped plan through the data form, which returns its grouped relation."
    )
    UNGROUPED_ELEMENT: ClassVar[str] = (
        "The selection's grouped relation, grouped on %s, cannot hold the %s element %r, "
        "whose query does not group. Name each element alone, or select only elements "
        "whose queries group."
    )


class QueryCoordinationError(SidusValueError):
    """Raised when a plan cannot be coordinated across the spatial and annotation engines.

    The message formats are owned by :class:`~.QueryCoordinator`, one per failure case.
    """

    UNRESOLVED_JOIN: ClassVar[str] = (
        "The plan's join is not resolved: left=%r, left_on=%r, right=%r, right_on=%r. "
        "Resolve the plan through the elements resolver or give all four slots; the "
        "coordinator never completes a join."
    )
    """Message raised when a joined plan arrives with a binding slot missing."""

    SIDE_CONTRACT: ClassVar[str] = (
        "The join breaks the side contract: %s. 'left' is evaluated on the spatial frame "
        "and must not address a table; 'right' is evaluated on the annotation table and "
        "must read a column pinned to it by 'table_name'."
    )
    """Message raised when a complete join's sides are addressed at the wrong relations."""

    CROSS_RELATION_PREDICATE: ClassVar[str] = (
        "A %r expression reads both the spatial frame (columns %s) and the annotation "
        "table (columns %s). Each relation filters itself: combine predicates on "
        "different relations with a top-level 'and' only."
    )
    """Message raised when one conjunct or projection cannot be assigned to one side."""

    MERGE_UNSUPPORTED: ClassVar[str] = (
        "The frame engine %s cannot merge an annotation relation onto its frame; a joined "
        "plan needs an engine offering 'merge'."
    )
    """Message raised when a joined plan meets a frame engine without the merge capability."""

    TABLE_ENGINE_MISSING: ClassVar[str] = (
        "The plan joins the table %r, but the coordinator was built without a table "
        "engine. Pass the engine owning the annotation table as 'table_engine'."
    )
    """Message raised when a joined plan meets a coordinator built for one relation."""

    KEY_MISSING: ClassVar[str] = (
        "The binding key %r is not a column or index level of the spatial frame; it "
        "carries %s."
    )
    """Message raised when a frame-side binding key is missing from the frame at execution."""

    INSTANCE_KEY_MISMATCH: ClassVar[str] = (
        "Column %r asserts instance key %r, but table %r declares instance key %r and "
        "region key %r. A grain assertion is the declared instance key, or the pair "
        "(region key, instance key) as a tuple."
    )
    """Message raised when a table-side column asserts a grain the table does not declare."""


class JoinQueryGrainError(QueryCoordinationError):
    """Raised when a joined plan's binding violates the table's declared grain."""

    REMEDIES: ClassVar[str] = (
        "An annotation never multiplies the frame's rows, and no in-query aggregation "
        "exists. Bind on the table's grain key, restrict with a 'where' that selects one "
        "row per instance, or aggregate the table to the binding before loading."
    )
    """The three V1 remedies closing every grain message."""

    UNDECLARED: ClassVar[str] = (
        "Table %r is keyed by %r (region key %r) but bound on %r; %s, %d binding "
        "value(s) repeat (e.g. %r). " + REMEDIES
    )
    """Message raised when the binding is not the declared grain and its values repeat."""

    DECLARED: ClassVar[str] = (
        "Table %r has instance key %r (region key %r) but carries repeated %r %s; %d "
        "value(s) repeat (e.g. %r). " + REMEDIES
    )
    """Message raised when the binding is the declared grain and its values still repeat."""

    def __init__(
        self,
        right_on: str | tuple,
        right_name: str,
        keys: tuple,
        sample: str | None,
        region: str | None,
        repeated: set,
    ) -> None:
        case = (
            JoinQueryGrainError.UNDECLARED
            if (
                (isinstance(right_on, str) and right_on == keys[2])
                or (isinstance(right_on, tuple) and right_on == keys[1:])
            )
            else JoinQueryGrainError.DECLARED
        )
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
            case, right_name, keys[2], keys[1], right_on, restriction, len(repeated), example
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
