"""Types for the query module."""

from __future__ import annotations

from typing import Self

from sidus.shared._enums import BaseStrEnum, BaseStrEnumWithAlias


class Operator(BaseStrEnumWithAlias):
    """Supported operators.

    Operators are constructed case-insensitively from strings. For example,
    ``Operator("eq")`` resolves to ``EQ``.
    """

    EQ = "eq", "=="
    NE = "ne", "!="
    GT = "gt", ">"
    LT = "lt", "<"
    GE = "ge", ">="
    LE = "le", "<="
    IN = "isin", "in"
    NOT_IN = "not_in", "not_isin"
    BETWEEN = "between", "btwn"
    BITWISE_AND = "bitwise_and", "&"
    BITWISE_OR = "bitwise_or", "|"


class LogicalOperator(BaseStrEnumWithAlias):
    """Supported logical operators.

    Operators are constructed case-insensitively from strings. For example,
    ``LogicalOperator("and")`` resolves to ``AND``.
    """

    AND = "and", "&"
    OR = "or", "|"
    XOR = "xor", "^"
    NOT = "not", "~"

    @classmethod
    def islogical(cls, value: str | LogicalOperator | None = None) -> Self | None:
        """Resolve ``value`` to a member, or ``None`` when it names no operator.

        Unlike calling the enum, this does not raise on an unrecognized value,
        so callers can test whether a mapping key is a logical grouping without
        catching ``ValueError``.

        Args:
            value: A member, one of its values or aliases, or ``None``. Strings
                are matched case-insensitively.

        Returns:
            The matching member, or ``None`` if ``value`` is ``None`` or names
            no logical operator.
        """
        if value is None:
            return None
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member, member.value, member.group):
                return member
        return None


class AggregateOperator(BaseStrEnum):
    """Supported reductions over a query expression.

    ``ALL`` and ``ANY`` reduce boolean matches and yield a mask; ``MEAN``
    reduces numeric values and yields values.
    """

    ALL = "all"
    ANY = "any"
    MEAN = "mean"
