"""Module for operators that can be used to perform operations on data."""

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Number
from typing import Any, ClassVar

import awkward as ak
import numpy as np
import pandas as pd

from sidus.shared._types import BaseStrEnumWithAlias
from sidus.shared.utils._utils import _is_seq


class Operation(BaseStrEnumWithAlias):
    """Supported operators.

    Operators are constructed case-insensitively from strings. For example,
    ``Operation("eq")`` resolves to ``EQ``.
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


_OPS: dict[Operation, Callable[[Any, Any], Any]] = {
    Operation.LT: np.less,
    Operation.LE: np.less_equal,
    Operation.GT: np.greater,
    Operation.GE: np.greater_equal,
}


class LogicalOperation(BaseStrEnumWithAlias):
    """Supported logical operators.

    Operators are constructed case-insensitively from strings. For example,
    ``LogicalOperation("and")`` resolves to ``AND``.
    """

    AND = "and", "&"
    OR = "or", "|"
    XOR = "xor", "^"


LOGICAL_OPS = {
    LogicalOperation.AND: np.logical_and,
    LogicalOperation.OR: np.logical_or,
    LogicalOperation.XOR: np.logical_xor,
}


class _QueryValidation:
    """Mixin for query validation methods."""

    N_BETWEEN: ClassVar[int] = 2
    ANY: ClassVar[str] = "*"
    OPERATOR_NOT_IMPLEMENTED_ERROR = (
        "Table '{operator!r}' queries are not implemented yet."
    )

    @staticmethod
    def validate_operator(value: Any, operator: str | Operation | None) -> Operation:
        """Validate and normalize the query operator.

        Raises:
            ValueError: If the operator is not supported.
        """
        if operator is None:
            operator = Operation.IN if _is_seq(value) else Operation.EQ
        #
        operator = Operation(operator)
        #
        if operator in (
            Operation.BITWISE_AND,
            Operation.BITWISE_OR,
        ):
            msg = _QueryValidation.OPERATOR_NOT_IMPLEMENTED_ERROR.format(
                operator=operator
            )
            raise NotImplementedError(msg)
        return operator

    @staticmethod
    def validate_join(join: str | LogicalOperation | None) -> LogicalOperation:
        """Validate and normalize the query join operator.

        Raises:
            ValueError: If the join operator is not supported.
        """
        if join is None:
            join = LogicalOperation.AND
        #
        return LogicalOperation(join)

    @staticmethod
    def validate_value(value: Any, operator: Operation) -> Any:
        """Validate the query value based on the operator.

        Raises:
            ValueError: If the value is not compatible with the operator.
            TypeError: If the value is not of the expected type for the
                operator.
        """
        if operator in (Operation.IN, Operation.NOT_IN) and not _is_seq(value):
            value = [value]
        #
        if operator == Operation.EQ and _is_seq(value):
            msg = f"Table 'eq' queries require a scalar value. Got {value!r}."
            raise ValueError(msg)
        #
        if operator in _OPS and not isinstance(value, Number):
            msg = (
                f"Table '{operator.lower()}' queries require a "
                f"numeric value. Got {type(value)!r}."
            )
            raise TypeError(msg)
        #
        if operator == Operation.BETWEEN and (
            not _is_seq(value)
            or len(value) != _QueryValidation.N_BETWEEN
            or not all(isinstance(v, Number) for v in value)
        ):
            msg = (
                f"Table 'between' queries require a sequence of two "
                f"numeric values. Got {value!r}."
            )
            raise ValueError(msg)
        return value


@dataclass
class QueryOperator:
    """Apply a query operator to a set of values.

    Args:
        value: Scalar, sequence, ``None``, or ``"*"`` query value. ``None``
            and ``"*"`` are treated as unconstrained queries by
            :meth:`is_noop`.
        operator: Optional query operator. String inputs are normalized to
            :class:`~.Operation` during initialization.
        include: Whether matching values should be included by downstream
            filters.
    """

    value: Any = None
    operation: str | Operation | None = None
    join: str | LogicalOperation | None = None
    include: bool = True

    def __post_init__(self) -> None:
        self.operation = _QueryValidation.validate_operator(self.value, self.operation)
        self.join = _QueryValidation.validate_join(self.join)
        if not self.is_noop():
            self.value = _QueryValidation.validate_value(self.value, self.operation)

    def is_noop(self) -> bool:
        """Return whether this query should not constrain the query."""
        return self.value is None or (
            isinstance(self.value, str) and self.value == _QueryValidation.ANY
        )

    def apply(self, values: pd.Series | np.ndarray | ak.Array) -> np.ndarray:
        """Apply the query to a set of values.

        Args:
            values: Values to filter with this query.

        Returns:
            A boolean array indicating which values match the query.
        """
        if self.is_noop() or self.operation in (
            Operation.IN,
            Operation.NOT_IN,
        ):
            msg = (
                "QueryOperator.apply() does not support 'in', 'not_in', or "
                "no-op queries. Use the table filter methods instead."
            )
            raise NotImplementedError(msg)
        #
        if self.operation in _OPS:
            return _OPS[self.operation](values, self.value)
        #
        if self.operation == Operation.EQ:
            return values == self.value
        #
        if self.operation == Operation.NE:
            return values != self.value
        #
        if self.operation == Operation.BETWEEN:
            lower, upper = self.value
            return (values >= lower) & (values <= upper)
        #
        msg = _QueryValidation.OPERATOR_NOT_IMPLEMENTED_ERROR.format(
            operator=self.operation
        )
        raise NotImplementedError(msg)

    def apply_join(
        self,
        values: pd.Series | np.ndarray | ak.Array,
        other: pd.Series | np.ndarray | ak.Array,
    ) -> np.ndarray:
        """Join two boolean query masks with this query's logical operator.

        Args:
            values: Boolean mask produced by this query.
            other: Existing boolean mask to join against. NumPy-backed masks
                may be used as the output buffer by the underlying logical
                operation.

        Returns:
            A boolean array indicating which entries match the joined masks.
        """
        return LOGICAL_OPS[self.join](values, other, out=other)
