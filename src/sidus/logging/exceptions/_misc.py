"""Miscellaneous exceptions for sidus."""

from sidus.logging.sidus_logging import sidus_logger


class ColumnInputError(TypeError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    COLUMN_INPUT_ERROR = "`column` must be a string or a mapping, not %s."

    def __init__(self, col_type):
        sidus_logger.error(self.COLUMN_INPUT_ERROR, type(col_type))
        super().__init__(self.COLUMN_INPUT_ERROR % type(col_type))


class CoordinateSystemError(ValueError):
    """Raised when an invalid coordinate system is passed."""

    COORDINATE_SYSTEM = (
        "Coordinate system %s not found in SpatialData instance."
    )

    COORDINATE_SYSTEM_ELEMENT = (
        "Coordinate system %s not found in SpatialData instance, element: %s."
    )

    def __init__(self, cs, element_id):
        if isinstance(element_id, str):
            sidus_logger.error(self.COORDINATE_SYSTEM_ELEMENT, cs, element_id)
            super().__init__(self.COORDINATE_SYSTEM_ELEMENT % (cs, element_id))
        else:
            sidus_logger.error(self.COORDINATE_SYSTEM, cs)
            super().__init__(self.COORDINATE_SYSTEM % cs)


class ElementLookupError(TypeError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ELEMENT_LOOKUP_MISSING = (
        "No %s found for requested ids: %s, sampleid: %s, and coordinate "
        "system: %s."
    )

    ELEMENT_LOOKUP_MISSING_TABLES = (
        "No %s found for requested ids: %s, sampleid: %s, "
        "coordinate system: %s, column: %s, and"
        "var_column: %s."
    )

    def __init__(
        self, element_type, requested_ids, sampleid, coordinate_system
    ):
        base = (element_type, requested_ids, sampleid, coordinate_system)
        #
        sidus_logger.error(self.ELEMENT_LOOKUP_MISSING, *base)
        super().__init__(self.ELEMENT_LOOKUP_MISSING % base)


class DeprecatedAndReplacementArgumentError(ValueError):
    """Raised when both a deprecated argument and its replacement are passed."""

    DEPRCATED_AND_REPLACEMENT_ARGUMENT = (
        "Received both deprecated argument %r and new replacement argument %r."
    )

    def __init__(self, deprecated_arg, replacement_arg):

        sidus_logger.error(
            self.DEPRCATED_AND_REPLACEMENT_ARGUMENT,
            deprecated_arg,
            replacement_arg,
        )
        super().__init__(
            self.DEPRCATED_AND_REPLACEMENT_ARGUMENT
            % (deprecated_arg, replacement_arg)
        )
