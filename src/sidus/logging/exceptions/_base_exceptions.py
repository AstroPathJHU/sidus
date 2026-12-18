"""Base class for `sidus` exceptions with consistent error logging.

Makes it easier to log consistently and to capture if needed to ignore.
"""

from typing import Any, ClassVar

from sidus.logging.sidus_logging import sidus_logger


class SidusError(Exception):
    """Base class for all exceptions in the sidus package."""

    _ANDED: ClassVar[int] = 2

    def __init__(self, message: str) -> None:
        sidus_logger.error(message)
        super().__init__(message)

    @staticmethod
    def format_list(values: list[str], exten: str = "and") -> str:
        """Wrap values with and, one value is returned as is, three gets a comma."""
        if not values:
            return ""
        if len(values) == 1:
            return values[0]
        anded = f" {exten} " if len(values) == SidusError._ANDED else f", {exten} "
        return ", ".join(values[:-1]) + f"{anded}{values[-1]}"


class SidusValueError(SidusError, ValueError):
    """Base class for `sidus` value errors with consistent error logging."""

    def __init__(self, msg: str, *base) -> None:
        super().__init__(msg % base)


class SidusBaseTypeError(SidusError):
    """Base class for `sidus` type errors with consistent error logging.

    This base is used by `SidusTypeError` and `pydantic` `SidusValidationError` since the
    `pydantic` validation error must be raised as a `ValueError`.

    Args:
        argument_name: The name of the argument that caused the error.
        expected_type: The expected type of the argument.
        input_value: The value of the argument that caused the error.
        possible_type: The type of the argument that caused the error.
    """

    SIDUS_TYPE_ERROR = "Invalid input type for '%s'. Expected %s. Got '%s' of type '%s'."

    def __init__(
        self,
        argument_name: str,
        expected_type: str,
        input_value: Any,
        possible_type: type | None = None,
    ) -> None:
        _type = type(input_value).__name__ if possible_type is None else possible_type
        base = (argument_name, expected_type, input_value, _type)
        super().__init__(self.SIDUS_TYPE_ERROR % base)


class SidusTypeError(SidusBaseTypeError, TypeError):
    """Base class for a `sidus` `TypeError` with consistent error logging.

    Args:
        argument_name: The name of the argument that caused the error.
        expected_type: The expected type of the argument.
        input_value: The value of the argument that caused the error.
        possible_type: The type of the argument that caused the error.
    """


class SidusValidationError(SidusBaseTypeError, ValueError):
    """Base class for a `sidus` `ValidationError` with consistent error logging.

    Args:
        argument_name: The name of the argument that caused the error.
        expected_type: The expected type of the argument.
        input_value: The value of the argument that caused the error.
        possible_type: The type of the argument that caused the error.
    """


class OperationInputError(SidusValidationError):
    """Raised when an invalid operation is passed to a query."""

    NAME = "operation' input '%s"

    EXPECTED: ClassVar[dict[str, str]] = {
        "all": "a single numeric value",
        "eq": "a single scalar value",
        "ne": "a single scalar value",
        "between": "a sequence of two numeric values",
    }

    def __init__(self, operation: str, value: Any) -> None:
        msg = self.NAME % operation
        expected = self.EXPECTED.get(operation, self.EXPECTED["all"])
        super().__init__(msg, expected, value)
