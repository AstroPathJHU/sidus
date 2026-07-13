"""Element lookup exceptions for logging."""

from sidus.logging.sidus_logging import sidus_logger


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
        #
        sidus_logger.error(self.INVALID_TABLE_NAME_CONSISTENCY, *base)
        super().__init__(self.INVALID_TABLE_NAME_CONSISTENCY % base)


class AnnotationTableLookupError(ValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ANNOTATION_TABLE_LOOKUP_AMBIGUOUS = (
        "Found ambiguous annotation query for the element:\n%s\n"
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
        #
        sidus_logger.error(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS, *base)
        super().__init__(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS % base)


class TableRegionKeyMismatchError(ValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    TABLE_REGION_KEY_MISMATCH = (
        "Found ambiguous annotation query for the element:\n%s\nThe "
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
        #
        sidus_logger.error(self.TABLE_REGION_KEY_MISMATCH, *base)
        super().__init__(self.TABLE_REGION_KEY_MISMATCH % base)
