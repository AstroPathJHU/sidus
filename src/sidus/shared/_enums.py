"""Base string enum classes shared across ``sidus``.

These enums provide a few additional behavior benefits over the standard Python
StrEnum. :class:`~.BaseStrEnum` allows matching of case-insensitive strings or
passing the enum member itself. It also defines a formatter that is used for
formatting enum values in different contexts (error messages, dictionary keys,
attribute string lookup). If a member is not found, it will raise a clean
``ValueError`` with a descriptive message specifying the valid options.

This prevents the need for repeated internal isinstance() or try/except branches
that check if the value is already an enum member or is still a string that needs
conversion. It also avoids the need for using Enum.value in most cases for
operations that require the string representation.

:class:`~.BaseStrEnumWithAlias` adds to that behavior and allows for the definition
of an alias for each enum member (e.g. EQUAL = "==", "eq").

Tests for usage are in the implemented by the defined enums in :mod:`~.query._types`.
"""

from enum import StrEnum
from typing import Self


class BaseStrEnum(StrEnum):
    """Base string enum class with case-insensitive matching and formatting.

    Formats to return the enum values in string format contexts vs. the default
    <EnumType: 'value'> representation. This will be used during error messages,
    getting dictionary keys or attributes specified by the enum values and avoids
    needing to use Enum.value in most cases. Note that this formatting does not
    apply during assignment operations (i.e. as a dictionary key) where the enum
    itself is used.

    Enum lookup is performed on input matching to their enum name or value, and is
    case-insensitive. Enum values should be defined with lower case string values
    to ensure compliance with the case insensitive matching. If enum values are
    defined with camel case or upper case values, they will not match even if they
    are defined.

    This allows passing a case-insensitive string or an enum member iteself to the
    constructor. It also avoids needing repeated internal isinstance() or try/except
    branches that check if the value is already an enum member or is still a string
    that needds conversion.

    An example of usage is :class:`~.AggregateOperator`.

    Raises:
        ValueError: If the input value is not a valid member of the enum.
    """

    def __format__(self, format_spec: str) -> str:
        """Format operators with optional user-facing case conversion."""
        if format_spec == "lower":
            return self.value.lower()
        if format_spec == "upper":
            return self.value.upper()
        return str(self.value)

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member."""
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member):
                return member
        formatted_members = [member.value for member in cls]
        msg = (
            f"Invalid {cls.__name__} {value!r} of type {type(value).__name__!r}. "
            f"Expected one of {formatted_members!r}."
        )
        raise ValueError(msg)


class BaseStrEnumWithAlias(BaseStrEnum):
    """Base class for string enums with aliases.

    The behavior mirrors that of the :class:`~.BaseStrEnum`, but with the addition
    of an alias attribute. For example, an enum member might have a value of "eq"
    and an alias of "==" which would both resolve to the same enum member.

    The query operators (:class:`~.Operator` and :class:`~.LogicalOperator`), are
    examples of usage.

    Raises:
        ValueError: If no enum member or alias matches ``value``.
    """

    def __new__(cls, value: str, alias: str) -> Self:
        """Create a new enum member with the given value and alias."""
        member = str.__new__(cls, value)
        member._value_ = value
        member.alias = alias
        return member

    alias: str

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member."""
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member.alias):
                return member
        #
        formatted_members = [member.value for member in cls] + [member.alias for member in cls]
        #
        msg = (
            f"Invalid {cls.__name__} {value!r} of type {type(value).__name__!r}. "
            f"Expected one of {formatted_members!r}."
        )
        raise ValueError(msg)


class PlotBackend(BaseStrEnumWithAlias):
    """Supported color export targets."""

    GEOPANDAS = "geopandas", "to_geopandas"
    DATASHADER = "datashader", "to_datashader"
    BOKEH = "bokeh", "to_bokeh"
    IMAGE = "image", "to_image_matrix"


DATAFRAME_BACKENDS = (PlotBackend.GEOPANDAS, PlotBackend.DATASHADER, PlotBackend.BOKEH)
"""plot backends that support dataframe-based plotting."""
