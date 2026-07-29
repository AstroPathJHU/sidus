"""Module for operators that can be used to perform operations on data."""

from collections.abc import Callable, Mapping, Sequence
from numbers import Number
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pydantic_core import PydanticUseDefault

from sidus.logging.exceptions._base_exceptions import OperationInputError
from sidus.shared._types import BaseStrEnumWithAlias
from sidus.utils._utils import _is_seq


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

    @property
    def _numpy_ops(self) -> Callable[[Any, Any], Any]:
        """Return the NumPy operator corresponding to this operation."""
        return {
            Operation.EQ: np.equal,
            Operation.NE: np.not_equal,
            Operation.GT: np.greater,
            Operation.LT: np.less,
            Operation.GE: np.greater_equal,
            Operation.LE: np.less_equal,
            Operation.IN: np.isin,
            Operation.NOT_IN: lambda x, y: ~np.isin(x, y),
            Operation.BETWEEN: lambda x, y: np.logical_and(
                np.greater_equal(x, y[0]), np.less_equal(x, y[1])
            ),
            Operation.BITWISE_AND: np.bitwise_and,
            Operation.BITWISE_OR: np.bitwise_or,
        }

    @property
    def numpy(self) -> Callable[[Any, Any], Any]:
        """Return the NumPy operator corresponding to this operation."""
        return self._numpy_ops[self]


class LogicalOperation(BaseStrEnumWithAlias):
    """Supported logical operators.

    Operators are constructed case-insensitively from strings. For example,
    ``LogicalOperation("and")`` resolves to ``AND``.
    """

    AND = "and", "&"
    OR = "or", "|"
    XOR = "xor", "^"

    @property
    def _logical_numpy_ops(self) -> dict[Self, Callable[[Any, Any], Any]]:
        """Return the NumPy operator corresponding to this logical operation."""
        return {
            LogicalOperation.AND: np.logical_and,
            LogicalOperation.OR: np.logical_or,
            LogicalOperation.XOR: np.logical_xor,
        }

    @property
    def numpy(self) -> Callable[[Any, Any], Any]:
        """Return the NumPy operator corresponding to this logical operation."""
        return self._logical_numpy_ops[self]


_OPS: list[Operation] = [
    Operation.GT,
    Operation.LT,
    Operation.GE,
    Operation.LE,
    Operation.BITWISE_AND,
    Operation.BITWISE_OR,
]


def default_if_none(value: Any) -> Any:
    """Use ``raise PydanticUseDefault`` to return ``None`` by default."""
    if value is None:
        raise PydanticUseDefault
    return value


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
        """Validate and normalize the query operator.

        Raises:
            ValidationError: If the operator is not supported.
        """
        if not isinstance(data, Mapping):
            return data
        #
        out = dict(data)
        operation = out.get("operation")
        value = out.get("value")
        #
        if operation is not None:
            operation = Operation(operation)
        elif _is_seq(value):
            operation = Operation.IN
        else:
            operation = Operation.EQ
        #
        is_eqal = operation in (Operation.EQ, Operation.NE)
        #
        if (
            operation in (Operation.IN, Operation.NOT_IN)
            and not (isinstance(value, str) and value == cls.ANY)
            and not _is_seq(value)
        ):
            value = [value]
        elif is_eqal and _is_seq(value) and len(value) == 1:
            value = value[0]
        #
        out.update(value=value, operation=operation)
        #
        return out

    @field_validator("join", mode="before")
    @classmethod
    def _normalize_join(cls, join: Any) -> LogicalOperation:
        """Normalize the logical join operator."""
        return LogicalOperation.AND if join is None else LogicalOperation(join)

    @field_validator("operation", mode="after")
    @classmethod
    def _validate_operator(cls, operation: Operation) -> Operation:
        """Normalize and validate query fields before creating the frozen model."""
        if operation in (Operation.BITWISE_AND, Operation.BITWISE_OR):
            msg = cls.OPERATOR_NOT_IMPLEMENTED_ERROR.format(operator=operation)
            raise NotImplementedError(msg)
        return operation

    @staticmethod
    def _is_between_invalid(operation: Operation, value: Sequence[Number]) -> bool:
        """Return whether the value is valid for a BETWEEN operation."""
        return operation == Operation.BETWEEN and (
            not _is_seq(value)
            or len(value) != QueryOperator.N_BETWEEN
            or not all(isinstance(v, Number) for v in value)
        )

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """Validate the query value based on the operator."""
        if self.is_noop():
            return self
        #
        if (
            (self.operation in (Operation.EQ, Operation.NE) and _is_seq(self.value))
            or (self.operation in _OPS and not isinstance(self.value, Number))
            or (self._is_between_invalid(self.operation, self.value))
        ):
            raise OperationInputError(self.operation, self.value)
        #
        return self

    def is_noop(self) -> bool:
        """Return whether this query should not constrain the query."""
        return self.value is None or (isinstance(self.value, str) and self.value == self.ANY)

    def _eval_pandas_op(self, values: pd.Series) -> pd.Series:
        """Apply the operator filter to a labeled Series."""
        if self.is_noop():
            return pd.Series(data=True, index=values.index)
        if self.operation == Operation.IN:
            return values.isin(self.value)
        if self.operation == Operation.NOT_IN:
            return ~values.isin(self.value)
        if self.operation == Operation.BETWEEN:
            # Model validation guarantees a two-item numeric sequence.
            lower, upper = self.value  # pylint: disable=unpacking-non-sequence
            return values.between(lower, upper, inclusive="both")
        return getattr(values, self.operation.value)(self.value)

    def _eval_numpy_op(self, values: np.ndarray) -> np.ndarray:
        """Apply the operator filter."""
        if self.is_noop():
            return np.ones(values.shape, dtype=bool)
        return self.operation.numpy(values, self.value)

    def apply(self, values: pd.Series | np.ndarray) -> pd.Series | np.ndarray:
        """Apply the query to a set of values.

        Args:
            values: Values to filter with this query.

        Returns:
            A boolean array indicating which values match the query.
        """
        op_eval = (
            self._eval_pandas_op if isinstance(values, pd.Series) else self._eval_numpy_op
        )
        return op_eval(values) if self.include else ~op_eval(values)

    def apply_join(
        self, values: pd.Series | np.ndarray, other: pd.Series | np.ndarray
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
        return self.join.numpy(values, other, out=other)
