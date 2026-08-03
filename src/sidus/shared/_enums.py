"""Base string enum classes shared across ``sidus``.

Kept free of array/storage dependencies so that modules which must stay
backend-neutral -- notably the query expression IR in
:mod:`sidus.tools.query._expr` -- can import these without pulling in
``anndata``. See ``tests/tools/query/test__boundaries.py``.
"""

from enum import StrEnum
from typing import Self


class BaseStrEnum(StrEnum):
    """Base string enum class with case-insensitive matching and formatting.

    Enum members should be defined with lower case string values to ensure
    consistent behavior. Will match members from their enum name or value,
    regardless of case.
    """

    def __format__(self, format_spec: str) -> str:
        """Format operators with optional user-facing case conversion.

        Used for string formatting of operators in error messages and other
        user-facing contexts.
        """
        if format_spec == "lower":
            return self.value.lower()
        if format_spec == "upper":
            return self.value.upper()
        return str(self.value)

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member.

        Allows case-insensitive string matching and direct enum member
        matching in the constructor. Returns ``None`` when no match is found.

        Avoids needing repeated isinstance() or try/except branches when
        constructing an enum member internally.
        """
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member):
                return member
        return None


class BaseStrEnumWithAlias(BaseStrEnum):
    """Base class for query operators and logical operators.

    The group attribute is used to store an alias for the operator,
    which can be used for user-facing representations of the operator.
    """

    def __new__(cls, value: str, alias: str):
        """Create a new enum member with the given value and group."""
        member = str.__new__(cls, value)
        member._value_ = value
        member.group = alias
        return member

    group: str

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member.

        Allows case-insensitive string matching and direct enum member
        matching in the constructor.

        Raises:
            ValueError: If no enum member or alias matches ``value``.
        """
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member.group):
                return member
        #
        formatted_members = [member.value for member in cls]
        formatted_groups = [member.group for member in cls]
        #
        msg = (
            f"Invalid query operator {value!r} of type {type(value)!r}. "
            f"Expected one of {formatted_members!r} or one of "
            f"{formatted_groups!r}."
        )
        raise ValueError(msg)
