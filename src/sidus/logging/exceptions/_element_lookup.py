"""Element lookup exceptions for logging."""

from typing import Any, ClassVar

from sidus.logging.exceptions._base_exceptions import SidusTypeError, SidusValueError


class ElementTypeError(SidusTypeError):
    """Raised when an element type is unsupported or does not match the expected types.

    This raises when the ``element_type`` itself is invalid, or when an input element
    type does not match the expected type(s) passed. Accepted inputs for the
    ``element_type`` are None, a string, or a list of strings. While the

    """

    ELEMENT_TYPE: ClassVar[tuple[str, str]] = (
        "element_type",
        "None, a string, or a list of strings",
    )
    ELEMENT: ClassVar[str] = "element"

    def __init__(
        self, element_type: str, expected: str | None = None, actual: str | None = None
    ) -> None:
        argname, expected = self.ELEMENT_TYPE if expected is None else (self.ELEMENT, expected)
        super().__init__(argname, expected, element_type, actual)


class ElementInputTypeError(SidusTypeError):
    """Raised when an invalid input type is passed for an element request."""

    ARGUMENT_NAME: ClassVar[str] = "element"
    INVALID_ELEMENT_INPUT_TYPE: ClassVar[str] = (
        "a string, integer mappings, a valid SpatialData element, or None "
        "for 'element' with parameters: {element_type='%s', sampleid='%s', "
        "name='%s'}"
    )
    INVALID_DIRECT_ELEMENT: ClassVar[str] = (
        "a valid SpatialData element for 'element' with parameters: "
        "{element_type='%s', sampleid='%s', name='%s'}"
    )

    def __init__(
        self,
        element_type: str | type,
        element: str | None,
        sampleid: str,
        name: str,
        *,
        direct: bool = False,
    ) -> None:
        msg = (self.INVALID_DIRECT_ELEMENT if direct else self.INVALID_ELEMENT_INPUT_TYPE) % (
            element_type,
            sampleid,
            name,
        )
        super().__init__(self.ARGUMENT_NAME, msg, element)


class ElementPropertyError(SidusValueError):
    """Raised when a request carries input argument for the wrong element type.

    Each element has a set of fields that are specific to how that element is resolved
    downstream during processing. For example, an 'images' element can be selected on
    its 'channels', but this has no meaning for a 'points' element. The exception is raised
    when an argument naming one of these properties on an element of the wrong type.
    """

    UNKNOWN: ClassVar[str] = "Unknown argument(s): %r passed with element type: %s."
    NOT_OWNED: ClassVar[str] = "Invalid argument(s): %r passed to the %s element."

    def __init__(self, msg: str, element_type: str, invalid: list[str]) -> None:
        keys = self.format_list(invalid)
        element_type = f"'{element_type}'" if element_type is not None else "None"
        super().__init__(msg, keys, element_type)


class ElementError(SidusValueError):
    """Raised for an invalid request when assigning an element with requests.

    Raised when either no SpatialData instance is provided for the request
    assignment or when the element key already exists in the SpatialData
    instance and a unique key is not provided for the direct assignment.
    """

    INPUT_TYPE: ClassVar[str] = (
        "The data input must be a SpatialData, AnnData, DataArray, DataTree, GeoDataFrame, or "
        "a DaskDataFrame but got '%s'."
    )
    #
    PREASSIGNED_ELEMENT = (
        "Got a SpatialData element for '%s' but an explicit mapping was also "
        "passed for it. Both cannot be provided. Add the element to the mapping with a "
        "unique key or remove the mapping to use the direct element input."
    )
    #
    ASSIGNMENT: ClassVar[str] = (
        "Tried to name the raw '%s' input with the name '%s', but that name already exists "
        "in the SpatialData instance. Provide the instance as a mapping with a unique "
        "key/name or add a sampleid to resolve the naming conflict. Note that without a name "
        "the name is generated as '<sampleid>_<n>_<element_type>'."
    )
    #
    ASSIGNMENT_WITH_KWARGS: ClassVar[str] = (
        "Input passed as a base model through a mapping cannot also have additional kwargs. "
        "Got the following additional kwargs: %s."
    )

    def __init__(self, msg: str, name: Any, element_type: str | None = None) -> None:
        base = (name,) if element_type is None else (element_type, name)
        super().__init__(msg, *base)


class InvalidTableNameConsistencyError(SidusValueError):
    """Raised when a query's columns do not resolve against one table.

    A query reads the element and at most one table, and each predicate or reduction
    reads one of them alone.
    """

    INVALID_TABLE_NAME_CONSISTENCY: ClassVar[str] = (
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

    ANNOTATION_TABLE_LOOKUP_AMBIGUOUS: ClassVar[str] = (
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

    DIRECT_TABLE_DTYPE_MISMATCH: ClassVar[str] = (
        "Direct table input '%s' was requested with dtype '%s' but %s. Set the table's "
        "datatype with `update_sidus_attrs` or drop the `dtype` filter."
    )
    NONE: ClassVar[str] = "carries no datatype"
    MISMATCH: ClassVar[str] = "carries datatype '%s'"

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


class ImageChannelError(SidusValueError):
    """Raised when a channel name is not among an image's ``c`` coordinate values."""

    MISSING_NAME: ClassVar[str] = (
        "Channel name(s) %r are not in the image's 'c' coordinate, which holds %r. Name a "
        "channel by one of those values, or pass an integer, which selects a channel by "
        "position."
    )

    def __init__(self, missing: list[str], c_values: list[Any]) -> None:
        super().__init__(self.MISSING_NAME, missing, c_values)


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
