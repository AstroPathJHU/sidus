"""Element lookup exceptions for logging."""

from collections.abc import Sequence
from typing import Any, ClassVar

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


class ElementPropertyError(SidusValueError):
    """Raised when a request carries an element property its element type does not own.

    Each element property belongs to the element types that use it, such as ``scale`` to
    images and label images. A global or per-sample setting reaches only those types; a
    request of any other type cannot carry it.
    """

    NOT_OWNED = (
        "A '%s' request cannot carry the element property '%s', which only %s elements "
        "take. Move it to a request of one of those types, or set it globally or per "
        "sample to apply it to every element that takes it."
    )

    def __init__(self, element_type: str, key: str, owners: Sequence[str]) -> None:
        names = ", ".join(f"'{owner}'" for owner in owners)
        super().__init__(self.NOT_OWNED, element_type, key, names)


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
        super().__init__(message, element_type, name)


class InvalidTableNameConsistencyError(SidusValueError):
    """Raised when a query's columns do not resolve against one table.

    A query reads the element and at most one table, and each predicate or reduction
    reads one of them alone.
    """

    INVALID_TABLE_NAME_CONSISTENCY = (
        "All requested columns must resolve against one table: a query reads the element "
        "and at most one table, and each predicate or reduction, its own filter included, "
        "reads the element or that table alone. Combine conditions on the element and the "
        "table with a top-level 'and'. Got the tables '%s' in '%s'."
    )

    def __init__(self, table_names: list[str], expressions: list[str]) -> None:
        base = (", ".join(table_names), "; ".join(expressions))
        super().__init__(self.INVALID_TABLE_NAME_CONSISTENCY, *base)


class AnnotationTableLookupError(SidusValueError):
    """Raised when a query matches more than one table annotating an element.

    A requested ``column`` or ``where`` field is not held by the selected
    shapes or points element itself, and more than one table both contains
    the requested fields and annotates the element equally well, so the
    table to filter through cannot be chosen automatically.
    """

    ANNOTATION_TABLE_LOOKUP_AMBIGUOUS = (
        "Ambiguous annotation query for the element:\n%s\n"
        "The query must resolve to a single table, but the tables [%s] "
        "each contain the requested fields and annotate the element "
        "equally well for the query: %s. Use the `table_name` filter to "
        "name the intended table, request the fields at a different input "
        "scope level, or update the table annotation metadata with "
        "`SpatialData.set_table_annotates_spatialelement`."
    )

    def __init__(self, element_id: str, table_names: str, queries: str) -> None:
        base = (element_id, table_names, queries)
        super().__init__(self.ANNOTATION_TABLE_LOOKUP_AMBIGUOUS, *base)


class DirectTableDtypeMismatchError(SidusValueError):
    """Raised when a direct table input does not match a requested ``dtype`` filter."""

    DIRECT_TABLE_DTYPE_MISMATCH = (
        "Direct table input '%s' was requested with dtype '%s' but %s. Set the table's "
        "datatype with `update_sidus_attrs` or drop the `dtype` filter."
    )
    NONE = "carries no datatype"
    MISMATCH = "carries datatype '%s'"

    def __init__(self, element_id: str, dtype: str, datatype_key: str | None) -> None:
        msg = self.NONE if datatype_key is None else self.MISMATCH % datatype_key
        super().__init__(self.DIRECT_TABLE_DTYPE_MISMATCH, element_id, dtype, msg)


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
        super().__init__(self.ELEMENT_LOOKUP_MISSING, *base)


class JoinResolutionError(SidusValueError):
    """Raised when the resolver cannot complete the join binding an element to a table.

    The message formats are owned here, one per failure case. Every message names the
    element, the annotating table, and the spatial frame's index and column names, and
    closes with the remedy spelled as join grammar.
    """

    REMEDY: ClassVar[str] = (
        "Name the binding with `join={'left_on': ..., 'right_on': ...}`, or a pair of "
        "names on each side for a compound key."
    )
    """The join-grammar remedy closing every message."""

    CONTEXT: ClassVar[str] = (
        "Element %r annotated by table %r; the element's index is %s and its columns are %s. "
    )
    """The element, table and frame description opening every message."""

    AMBIGUOUS_KEYS: ClassVar[str] = (
        CONTEXT + "The table and element share the keys %s, so no single binding can be "
        "inferred. " + REMEDY
    )
    """Message raised when several names are shared and they are not the frame's index levels."""

    LEFT_ON_TABLE: ClassVar[str] = (
        CONTEXT + "The join's `left` is pinned to the table %r, but `left` is read from "
        "the element. Drop its `table_name`, or leave `left` out and bind with "
        "`join={'left_on': ..., 'right_on': ...}`."
    )

    LEFT_KEY_MISSING: ClassVar[str] = (
        CONTEXT
        + "The `left_on` key %r is not an index level or column of the element. "
        + REMEDY
    )
    """Message raised when a spatial-frame binding key names nothing on the frame."""

    RIGHT_KEY_MISSING: ClassVar[str] = (
        CONTEXT + "The `right_on` key %r is not an index level or column of the table's "
        "obs. " + REMEDY
    )
    """Message raised when an annotation binding key names nothing on the table's obs."""

    def __init__(
        self,
        message: str,
        element_id: str,
        table_name: str,
        frame_names: tuple[list[str], list[str]],
        detail: Any,
    ) -> None:
        index_names, column_names = frame_names
        base = (element_id, table_name, index_names, column_names, detail)
        super().__init__(message, *base)
