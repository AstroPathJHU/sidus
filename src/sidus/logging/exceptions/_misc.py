"""Miscellaneous exceptions for sidus."""

from typing import ClassVar

from sidus.logging.exceptions._base_exceptions import SidusValueError
from sidus.logging.sidus_logging import sidus_logger


class ColumnInputError(TypeError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    COLUMN_INPUT_ERROR = "`column` must be a string or a mapping, not %s."

    def __init__(self, col_type: str | dict[str, str]) -> None:
        sidus_logger.error(self.COLUMN_INPUT_ERROR, type(col_type))
        super().__init__(self.COLUMN_INPUT_ERROR % type(col_type))


class CoordinateSystemError(ValueError):
    """Raised when an invalid coordinate system is passed."""

    COORDINATE_SYSTEM = "Coordinate system %s not found in SpatialData instance."

    COORDINATE_SYSTEM_ELEMENT = (
        "Coordinate system %s not found in SpatialData instance, element: %s."
    )

    def __init__(self, cs: str, element_id: str) -> None:
        if isinstance(element_id, str):
            sidus_logger.error(self.COORDINATE_SYSTEM_ELEMENT, cs, element_id)
            super().__init__(self.COORDINATE_SYSTEM_ELEMENT % (cs, element_id))
        else:
            sidus_logger.error(self.COORDINATE_SYSTEM, cs)
            super().__init__(self.COORDINATE_SYSTEM % cs)


class DeprecatedAndReplacementArgumentError(SidusValueError):
    """Raised when both a deprecated argument and its replacement are passed."""

    DEPRCATED_AND_REPLACEMENT_ARGUMENT = (
        "Received both deprecated argument %r and new replacement argument %r."
    )

    def __init__(self, deprecated_arg: str, replacement_arg: str) -> None:
        base = (deprecated_arg, replacement_arg)
        super().__init__(self.DEPRCATED_AND_REPLACEMENT_ARGUMENT, base)


class CompileError(SidusValueError):
    """Raised when an expression cannot be lowered by a backend."""

    MISSING_FIELD: ClassVar[str] = (
        "Field %r not found in table key %r. Check that the field is present "
        "in the table. When querying across axes, use an id_column (accepted "
        "as 'var_column' or 'obs_column') naming the identifying column on "
        "the other axis, or leave it None to match against the axis names."
    )
    INVALID_FIELD: ClassVar[str] = (
        "Field %r is not valid for table key %r, table_name %r, and dtype %r."
    )
    CROSS_AXIS_COLUMN: ClassVar[str] = (
        "%r is a metadata column of %r, but the query joins on the '%s' axis. "
        "Query along the other axis to read it, or reduce it onto the join "
        "axis with an aggregation."
    )
    OWN_AXIS_NAME: ClassVar[str] = (
        "%r is a name on %r, not a column of it. An axis name identifies a "
        "feature when read from the other axis; on its own axis there is no "
        "column to read."
    )
    NON_UNIQUE_ID: ClassVar[str] = (
        "Identifying column %r in %r holds duplicate values, so %r cannot "
        "resolve to a single feature position."
    )

    MIXED_AXIS: ClassVar[str] = (
        "Cannot combine predicates on different axes (%s and %s). Reduce one "
        "to the other's axis first."
    )
    MIXED_SOURCE: ClassVar[str] = (
        "Cannot combine ragged predicates from different sources (%r and %r); "
        "they have incompatible layouts. Reduce one with an 'any'/'all' "
        "aggregation first."
    )
    RAGGED_FILTER: ClassVar[str] = (
        "Cannot filter the flat column %r with a ragged predicate from %r. "
        "Wrap the predicate in an 'any' or 'all' aggregation to reduce it to "
        "the %r axis first."
    )
    NOT_A_MASK: ClassVar[str] = "A %r expression produces %r, not a boolean mask."
