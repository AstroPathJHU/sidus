"""Element lookup exceptions for logging."""

from sidus.logging.sidus_logging import sidus_logger


class DataElementTypeError(TypeError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ELEMENT_TYPE_MISMATCH = (
        "The element passed was of type '%s', but element type '%s' was passed."
    )

    DATA_ELEMENT_TYPE_ERROR = (
        "Invalid element_type %s. Expected a string, DataElementType, or list "
        "of strings or DataElementTypes. Got type %s."
    )

    def __init__(self, element_type, *, element=None):
        if element is not None:
            msg = self.ELEMENT_TYPE_MISMATCH
            base = (element, element_type)
        else:
            msg = self.DATA_ELEMENT_TYPE_ERROR
            base = (element_type, type(element_type).__name__)
        #
        sidus_logger.error(msg, *base)
        super().__init__(msg % base)


class DirectElementAssignmentError(ValueError):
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
        "The key already exists in the SpatialData instance. Provide a"
        "mapping with a unqiue key/name or sampleid for the direct element."
    )

    def __init__(self, element_type, name, *, has_spatial_data: bool = True):
        message = (
            self.DIRECT_ELEMENT_ASSIGNMENT
            if has_spatial_data
            else self.SPATIAL_DATA_NOT_PROVIDED
        )
        #
        base = (element_type, name)
        sidus_logger.error(message, *base)
        super().__init__(message % base)


class InvalidElementRequestInputTypeError(TypeError):
    """Raised when an invalid input type is passed for an element request."""

    INVALID_ELEMENT_REQUEST_INPUT_TYPE = (
        "Invalid input type for element request. Expected a string, integer "
        "mappings, a valid SpatialData element, or None for 'element'. Got "
        " '%s' of type '%s' for request with parameters: {element_type='%s', "
        "sampleid='%s', name='%s'}."
    )

    def __init__(self, element_type, element, sampleid, name):
        input_element_type = type(element).__name__
        base = (element, input_element_type, element_type, sampleid, name)
        sidus_logger.error(self.INVALID_ELEMENT_REQUEST_INPUT_TYPE, *base)
        super().__init__(self.INVALID_ELEMENT_REQUEST_INPUT_TYPE % base)


class InvalidTableNameConsistencyError(ValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    INVALID_TABLE_NAME_CONSISTENCY = (
        "All requested columns must resolve against the same table, got "
        "multiple table names: '%s' for columns '%s'."
    )

    def __init__(self, table_names, queries):
        base = (", ".join(table_names), ", ".join(list(queries)))
        sidus_logger.error(self.INVALID_TABLE_NAME_CONSISTENCY, *base)
        super().__init__(self.INVALID_TABLE_NAME_CONSISTENCY % base)


class AnnotationTableLookupError(ValueError):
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
        sidus_logger.error(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS, *base)
        super().__init__(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS % base)


class TableRegionKeyMismatchError(ValueError):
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
        sidus_logger.error(self.TABLE_REGION_KEY_MISMATCH, *base)
        super().__init__(self.TABLE_REGION_KEY_MISMATCH % base)


class ElementLookupError(TypeError):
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
        sidus_logger.error(self.ELEMENT_LOOKUP_MISSING, *base)
        super().__init__(self.ELEMENT_LOOKUP_MISSING % base)
