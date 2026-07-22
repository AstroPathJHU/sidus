"""Module for operators that can be used to perform operations on data."""

from collections.abc import Callable, Mapping
from numbers import Number
from typing import Any, ClassVar

import awkward as ak
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from pydantic.functional_validators import model_validator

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


class QueryOperator(BaseModel):
    """Validated, immutable query operation applied to a set of values.

    Args:
        value: Scalar, sequence, ``None``, or ``"*"`` query value. ``None``
            and ``"*"`` are treated as unconstrained queries by
            :meth:`is_noop`.
        operation: Optional query operation. String inputs are normalized to
            :class:`~.Operation` during initialization.
        join: Optional logical join. String inputs are normalized to
            :class:`~.LogicalOperation` during initialization.
        include: Whether matching values should be included by downstream
            filters.
    """

    N_BETWEEN: ClassVar[int] = 2
    ANY: ClassVar[str] = "*"
    OPERATOR_NOT_IMPLEMENTED_ERROR: ClassVar[str] = (
        "Table '{operator!r}' queries are not implemented yet."
    )

    value: Any = None
    operation: Operation = Operation.EQ
    join: LogicalOperation = LogicalOperation.AND
    include: bool = True
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _normalize_query(cls, data: Any) -> Any:
        """Normalize and validate query fields before creating the frozen model."""
        if not isinstance(data, Mapping):
            return data
        #
        data = dict(data)
        value = data.get("value")
        operation = data.get("operation")
        if operation is None:
            operation = Operation.IN if _is_seq(value) else Operation.EQ
        operation = Operation(operation)
        join = data.get("join")
        join = LogicalOperation.AND if join is None else LogicalOperation(join)
        #
        if operation in (Operation.BITWISE_AND, Operation.BITWISE_OR):
            msg = cls.OPERATOR_NOT_IMPLEMENTED_ERROR.format(operator=operation)
            raise NotImplementedError(msg)
        #
        is_noop = value is None or (isinstance(value, str) and value == cls.ANY)
        if not is_noop:
            if operation in (Operation.IN, Operation.NOT_IN) and not _is_seq(value):
                value = [value]
            #
            if operation == Operation.EQ and _is_seq(value):
                msg = f"Table 'eq' queries require a scalar value. Got {value!r}."
                raise ValueError(msg)
            #
            if operation in _OPS and not isinstance(value, Number):
                msg = (
                    f"Table '{operation.lower()}' queries require a "
                    f"numeric value. Got {type(value)!r}."
                )
                raise TypeError(msg)
            #
            if operation == Operation.BETWEEN and (
                not _is_seq(value)
                or len(value) != cls.N_BETWEEN
                or not all(isinstance(v, Number) for v in value)
            ):
                msg = (
                    "Table 'between' queries require a sequence of two "
                    f"numeric values. Got {value!r}."
                )
                raise ValueError(msg)
        #
        data.update(value=value, operation=operation, join=join)
        return data

    def is_noop(self) -> bool:
        """Return whether this query should not constrain the query."""
        return self.value is None or (
            isinstance(self.value, str) and self.value == self.ANY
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
        msg = self.OPERATOR_NOT_IMPLEMENTED_ERROR.format(operator=self.operation)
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
