"""Types for the query module."""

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

    def is_or(self, key: str | None = None) -> bool:
        """Check if the operator is a logical OR."""
        if key is not None:
            return key.lower() in {self.OR, self.XOR}
        return self == self.OR


class AggregateOperator(BaseStrEnum):
    """Supported reductions for boolean query matches."""

    ALL = "all"
    ANY = "any"
    MEAN = "mean"
