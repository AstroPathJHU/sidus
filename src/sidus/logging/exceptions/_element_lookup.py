"""Element lookup exceptions for logging."""

from sidus.logging.sidus_logging import sidus_logger


class ElementLookupError(TypeError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ELEMENT_LOOKUP_MISSING = (
        "No %s found for requested ids: %s, sampleid: %s, and coordinate "
        "system: %s."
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
        "multiple table names: %s for columns %s."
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
        "Annotation for %s is ambiguous; multiple tables match the requested "
        "columns/groups: %s. Got %s. This indicates that the region was not "
        "defined in any region keys and multiple matches were found by the "
        "instance keys or indices. Use the `table_name` filter to "
        "disambiguate or set the spatial data attributes."
    )

    def __init__(
        self,
        element_id: str,
        table_names: list[str],
        queries: list[str],
    ):
        base = (element_id, ", ".join(queries), ", ".join(table_names))
        #
        sidus_logger.error(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS, *base)
        super().__init__(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS % base)


class TableRegionKeyMismatchError(ValueError):
    """Raised when an invalid column type is passed in ShapesHandler.

    ShapesHandler is primarily used in plotting functions.
    """

    ANNOTATION_TABLE_LOOKUP_REGION_KEY_MISMATCH = (
        "Table '%s' annotates region '%s', but the join keys are ambiguous. "
        "Either the region must contain the instance key '%s' or "
        "the table must contain the region index name '%s'. Use "
        "`SpatialData.set_table_annotates_spatialelement` to set "
        "the spatial data attributes."
    )

    def __init__(
        self,
        table_name: str,
        element_id: str,
        instance_key: str,
        data_index: list[str],
    ):
        base = (table_name, element_id, instance_key, ", ".join(data_index))
        #
        sidus_logger.error(
            self.ANNOTATION_TABLE_LOOKUP_REGION_KEY_MISMATCH, *base
        )
        super().__init__(
            self.ANNOTATION_TABLE_LOOKUP_REGION_KEY_MISMATCH % base
        )
