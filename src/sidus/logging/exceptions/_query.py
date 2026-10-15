"""Query-related exceptions for sidus."""

from typing import Any, ClassVar

from sidus.logging.exceptions._base_exceptions import SidusTypeError, SidusValueError


class CompileError(SidusValueError):
    """Raised when an expression cannot be lowered by a backend."""

    MIXED_AXIS: ClassVar[str] = (
        "Cannot combine on different axes (%s and %s). Reduce one with an aggregation first."
    )
    MIXED_SOURCE: ClassVar[str] = (
        "Cannot combine ragged arrays from different sources (%r and %r); "
        "they have incompatible layouts. Reduce one with an 'any'/'all' "
        "aggregation first."
    )
    RAGGED_FILTER: ClassVar[str] = (
        "Cannot filter the flat column %r with a ragged array from %r. "
        "Wrap the array input in an 'any' or 'all' aggregation to reduce it to "
        "the %r axis first."
    )
    NOT_A_MASK: ClassVar[str] = "A %r expression produced %r, not a boolean mask."

    SPANNING_FILTER: ClassVar[str] = (
        "Cannot filter the column %r with a mask that spans both table axes. "
        "Reduce the mask with an 'any' or 'all' aggregation onto the query axis first."
    )

    INCOMPATIBLE_COMPARISON: ClassVar[str] = (
        "Cannot compare expressions with incompatible outputs: left is %s; right is "
        "%s. Align the outputs, or reduce one side first."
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


class InvalidDtypeError(SidusValueError):
    """Raised when a field is not found in the table."""

    INVALID_INITIAL_FIELD: ClassVar[str] = (
        "Field %r dtype was not valid for table_key:%r, table_name:%r, and dtype:%r. "
        "Check that the dtype is valid and that the table is correct."
    )

    def __init__(self, field: str, table_key: str, table_name: str, dtype: str) -> None:
        super().__init__(self.INVALID_INITIAL_FIELD, (field, table_key, table_name, dtype))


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
        super().__init__(self.INVALID_FIELD + msg, (column_key, table_key, query_axis, axis))
