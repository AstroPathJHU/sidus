"""Base class for Sidus exceptions with consistent error logging.

Makes it easier to log consistently and to capture if needed to ignore.
"""

from typing import Any, ClassVar

from sidus.logging.sidus_logging import sidus_logger


class SidusTypeError(TypeError):
    """Base class for Sidus type errors with consistent error logging.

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
        sidus_logger.error(self.SIDUS_TYPE_ERROR, *base)
        super().__init__(self.SIDUS_TYPE_ERROR % base)


class SidusValueError(ValueError):
    """Base class for Sidus value errors with consistent error logging."""

    def __init__(self, msg: str, base: tuple | list) -> None:
        base = [base] if not isinstance(base, tuple | list) else base
        sidus_logger.error(msg, *base)
        super().__init__(msg % base)


class SidusValidationError(ValueError):
    """Base class for Sidus type errors with consistent error logging.

    Args:
        argument_name: The name of the argument that caused the error.
        expected_type: The expected type of the argument.
        input_value: The value of the argument that caused the error.
        possible_type: The type of the argument that caused the error.
    """

    SIDUS_TYPE_ERROR = "Invalid input for '%s'. Expected %s. Got '%s' of type '%s'."

    def __init__(
        self,
        argument_name: str,
        expected_type: str,
        input_value: Any,
        possible_type: type | None = None,
    ) -> None:
        _type = possible_type if input_value is None else type(input_value).__name__
        base = (argument_name, expected_type, input_value, _type)
        sidus_logger.error(self.SIDUS_TYPE_ERROR, *base)
        super().__init__(self.SIDUS_TYPE_ERROR % base)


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
