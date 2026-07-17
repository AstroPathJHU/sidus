"""Element lookup exceptions for logging."""

from typing import Any

from sidus.logging.sidus_logging import sidus_logger


class SidusTypeError(TypeError):
    """Base class for Sidus type errors with consistent error logging."""

    SIDUS_TYPE_ERROR = (
        "Invalid input type for '%s'. Expected '%s'. Got '%s' of type '%s'."
    )

    def __init__(
        self,
        argument_name: str,
        expected_type: str,
        input_value: Any,
        possible_type: type | None = None,
    ):
        _type = (
            possible_type if input_value is None else type(input_value).__name__
        )
        base = (argument_name, expected_type, input_value, _type)
        sidus_logger.error(self.SIDUS_TYPE_ERROR, *base)
        super().__init__(self.SIDUS_TYPE_ERROR % base)


class ElementTypeError(SidusTypeError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ARGUMENT_NAME = "element_type"
    DATA_ELEMENT_TYPE_ERROR = (
        "a string, DataElementType, or list of strings or DataElementTypes"
    )

    def __init__(self, element_type, expected=None, element=None):
        msg = expected or self.DATA_ELEMENT_TYPE_ERROR
        super().__init__(self.ARGUMENT_NAME, msg, element_type, element)


class ElementInputTypeError(SidusTypeError):
    """Raised when an invalid input type is passed for an element request."""

    ARGUMENT_NAME = "element"
    INVALID_ELEMENT_INPUT_TYPE = (
        "a string, integer mappings, a valid SpatialData element, or None "
        "for 'element' with parameters: {element_type='%s', sampleid='%s', "
        "name='%s'}"
    )

    def __init__(self, element_type, element, sampleid, name):
        msg = self.INVALID_ELEMENT_INPUT_TYPE % (element_type, sampleid, name)
        super().__init__(self.ARGUMENT_NAME, msg, element)


class SidusValueError(ValueError):
    """Base class for Sidus value errors with consistent error logging."""

    def __init__(self, msg: str, base: tuple):
        sidus_logger.error(msg, *base)
        super().__init__(msg % base)


class DirectElementAssignmentError(SidusValueError):
    """Raised for an invalid request when assigning an element with requests.

    Raised when either no SpatialData instance is provided for the request
    assignment or when the element key already exists in the SpatialData
    instance and a unique key is not provided for the direct assignment.
    """

    SPATIAL_DATA_NOT_PROVIDED = (
        "Could not assign '%s' element to key '%s'. A "
        "SpatialData instance is required for assigning elements with "
        "requests but no SpatialData instance was provided."
    )
    #
    DIRECT_ELEMENT_ASSIGNMENT = (
        "Could not assign '%s' element to key '%s'. "
        "The key already exists in the SpatialData instance. Provide a "
        "mapping with a unique key/name or sampleid for the direct element."
    )

    def __init__(self, element_type, name, *, has_spatial_data: bool = True):
        message = (
            self.DIRECT_ELEMENT_ASSIGNMENT
            if has_spatial_data
            else self.SPATIAL_DATA_NOT_PROVIDED
        )
        #
        base = (element_type, name)
        super().__init__(message, base)


class InvalidTableNameConsistencyError(SidusValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    INVALID_TABLE_NAME_CONSISTENCY = (
        "All requested columns must resolve against the same table, got "
        "multiple table names: '%s' for columns '%s'."
    )

    def __init__(self, table_names, queries):
        base = (", ".join(table_names), ", ".join(list(queries)))
        super().__init__(self.INVALID_TABLE_NAME_CONSISTENCY, base)


class AnnotationTableLookupError(SidusValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ANNOTATION_TABLE_LOOKUP_AMBIGUOUS = (
        "Ambiguous annotation query for the element:\n%s\n"
        "The query must resolve to a single table. Resolved the tables [%s] "
        "for the query: %s. This indicates that "
        "the region was not defined in any region keys, but multiple matches "
        "were found by the instance keys / indices. Use a different input "
        "scope level or the `table_name` filter to disambiguate; or "
        "change the spatialdata attributes with "
        "`SpatialData.set_table_annotates_spatialelement`."
    )

    def __init__(self, element_id: str, table_names: str, queries: str):
        base = (element_id, table_names, queries)
        super().__init__(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS, base)


class TableRegionKeyMismatchError(SidusValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    TABLE_REGION_KEY_MISMATCH = (
        "Ambiguous annotation query for the element:\n%s\nThe "
        "following table was selected from from the parameters and has the "
        "`element_id` in its `regions` field:\n%s\nHowever, the keys to join "
        "the tables are ambiguous. "
        "The region must contain the instance key '%s' or the table must "
        "contain a column in the region: '%s'. Use the `table_name` "
        "filter to disambiguate or set the spatialdata attributes with "
        "`SpatialData.set_table_annotates_spatialelement`."
    )

    def __init__(
        self, element: str, table: str, instance_key: str, data_index: str
    ):
        base = (element, table, instance_key, data_index)
        super().__init__(self.TABLE_REGION_KEY_MISMATCH, base)


class ElementLookupError(SidusValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ELEMENT_LOOKUP_MISSING = (
        "No '%s' found for requested ids: '%s', sampleid: '%s', and "
        "coordinate system: '%s'."
    )

    def __init__(
        self, element_type, requested_ids, sampleid, coordinate_system
    ):
        base = (element_type, requested_ids, sampleid, coordinate_system)
        #
        super().__init__(self.ELEMENT_LOOKUP_MISSING, base)
