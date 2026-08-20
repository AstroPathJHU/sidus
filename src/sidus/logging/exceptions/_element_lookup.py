"""Element lookup exceptions for logging."""

from sidus.logging.exceptions._base_exceptions import SidusTypeError, SidusValueError


class ElementTypeError(SidusTypeError):
    """Raised when an element type is unsupported or does not match the expected types.

    Accepted inputs are a string, a :class:`~.DataElementType`, or a list of
    either.
    """

    ARGUMENT_NAME = "element_type"
    DATA_ELEMENT_TYPE_ERROR = (
        "a string, DataElementType, or list of strings or DataElementTypes"
    )

    def __init__(
        self, element_type: str | type, expected: str | None = None, element: str | None = None
    ) -> None:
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

    def __init__(
        self, element_type: str | type, element: str | None, sampleid: str, name: str
    ) -> None:
        msg = self.INVALID_ELEMENT_INPUT_TYPE % (element_type, sampleid, name)
        super().__init__(self.ARGUMENT_NAME, msg, element)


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

    def __init__(
        self, element_type: str | type, name: str, *, has_spatialdata: bool = True
    ) -> None:
        message = (
            self.DIRECT_ELEMENT_ASSIGNMENT
            if has_spatialdata
            else self.SPATIAL_DATA_NOT_PROVIDED
        )
        #
        base = (element_type, name)
        super().__init__(message, base)


class InvalidTableNameConsistencyError(SidusValueError):
    """Raised when requested columns resolve against more than one table.

    All columns in a query must resolve against the same ``table_name``.
    """

    INVALID_TABLE_NAME_CONSISTENCY = (
        "All requested columns must resolve against the same table, got "
        "multiple table names: '%s' for columns '%s'."
    )

    def __init__(self, table_names: list[str], queries: list[str]) -> None:
        base = (", ".join(table_names), ", ".join(list(queries)))
        super().__init__(self.INVALID_TABLE_NAME_CONSISTENCY, base)


class AnnotationTableLookupError(SidusValueError):
    """Raised when an annotation query matches more than one candidate table.

    The region was not defined in any region keys, and multiple tables
    matched by instance key or index instead.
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

    def __init__(self, element_id: str, table_names: str, queries: str) -> None:
        base = (element_id, table_names, queries)
        super().__init__(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS, base)


class TableRegionKeyMismatchError(SidusValueError):
    """Raised when a selected annotation table cannot be joined unambiguously.

    The table's ``element_id`` is in its ``regions`` field, but neither the
    region contains the instance key nor does the table hold a matching
    region column.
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

    def __init__(self, element: str, table: str, instance_key: str, data_index: str) -> None:
        base = (element, table, instance_key, data_index)
        super().__init__(self.TABLE_REGION_KEY_MISMATCH, base)


class DirectTableDtypeMismatchError(SidusValueError):
    """Raised when a direct table input does not match a requested ``dtype`` filter."""

    DIRECT_TABLE_DTYPE_MISMATCH = (
        "Direct table input '%s' was requested with dtype '%s' but carries datatype '%s'. "
        "Set the table's datatype with `update_sidus_attrs` or drop the `dtype` filter."
    )

    def __init__(self, element_id: str, dtype: str, datatype_key: str | None) -> None:
        super().__init__(self.DIRECT_TABLE_DTYPE_MISMATCH, (element_id, dtype, datatype_key))


class ElementLookupError(SidusValueError):
    """Raised when no element matches the requested lookup parameters."""

    ELEMENT_LOOKUP_MISSING = (
        "No '%s' found for requested ids: '%s', sampleid: '%s', and coordinate system: '%s'."
    )

    def __init__(
        self,
        element_type: str | type,
        requested_ids: str,
        sampleid: str,
        coordinate_system: str,
    ) -> None:
        base = (element_type, requested_ids, sampleid, coordinate_system)
        #
        super().__init__(self.ELEMENT_LOOKUP_MISSING, base)
