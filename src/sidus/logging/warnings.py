"""sidus warnings."""

import functools
import io
import logging
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from sidus.logging._log_constants import LOGDEFS, WARN
from sidus.logging.exceptions._misc import DeprecatedAndReplacementArgumentError
from sidus.logging.sidus_logging import sidus_logger


@contextmanager
def sidus_warning(_logger: logging.Logger = sidus_logger) -> Generator[None, None, None]:
    """Temporarily redirect warnings to the package logger."""

    # pylint: disable=unused-argument
    def sidus_show_warning(
        message: str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: io.TextIOWrapper | None = None,  # noqa: ARG001
        line: str | None = None,
    ) -> None:
        formatted_warning = warnings.formatwarning(message, category, filename, lineno, line)
        _logger.warning(formatted_warning)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = sidus_show_warning
        yield


def deprecated_function(
    new_function: Callable, _logger: logging.Logger = sidus_logger
) -> Callable:
    """Decorator to mark a function as deprecated."""

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> None:
            with sidus_warning(_logger=_logger):
                warnings.warn(
                    WARN.DEPRECATION % (func.__name__, new_function.__name__),
                    DeprecationWarning,
                    stacklevel=2,
                )
            return func(*args, **kwargs)

        return wrapper

    return decorator


def deprecated_arg_name(
    aliases: dict[str, str | tuple[str, Callable[[Any], Any]]],
    _logger: logging.Logger = sidus_logger,
) -> Callable:
    """Decorator to mark an argument as deprecated.

    Each alias maps to its replacement name, or to the name and a converter applied to the
    value. A replacement ending in ``kwargs`` receives the value nested under the alias name.
    """
    targets = {
        name: target if isinstance(target, tuple) else (target, None)
        for name, target in aliases.items()
    }

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> None:
            for name, (alia, convert) in targets.items():
                if name not in kwargs:
                    continue
                nests = alia.endswith("kwargs")
                if alia in kwargs and not nests:
                    raise DeprecatedAndReplacementArgumentError(name, alia)
                with sidus_warning(_logger=_logger):
                    warnings.warn(
                        WARN.DEPRECATION % (name, alia),
                        DeprecationWarning,
                        stacklevel=2,
                    )
                value = kwargs.pop(name)
                if convert is not None:
                    value = convert(value)
                kwargs[alia] = {name: value, **kwargs.get(alia, {})} if nests else value
            return func(*args, **kwargs)

        return wrapper

    return decorator


def deprecated_class(new_class: type, _logger: logging.Logger = sidus_logger) -> type:
    """Decorator to mark a class as deprecated."""

    def decorator(cls: type) -> type:
        original_init = cls.__init__

        @functools.wraps(original_init)
        def wrapped_init(self: type, *args, **kwargs) -> None:
            with sidus_warning(_logger=_logger):
                warnings.warn(
                    WARN.DEPRECATION % (cls.__name__, new_class.__name__),
                    DeprecationWarning,
                    stacklevel=2,
                )

            original_init(self, *args, **kwargs)

        cls.__init__ = wrapped_init
        return cls

    return decorator


@contextmanager
def _quiet_logger(logger_name: str, level: int = logging.ERROR) -> Generator[None, None, None]:
    """Raise a logger's level to ``level`` for the block and restore it after."""
    logger = logging.getLogger(logger_name)
    old_level = logger.level
    logger.setLevel(level)
    try:
        yield
    finally:
        logger.setLevel(old_level)


@contextmanager
def _suppress_spatialdata_warnings(
    logger_name: str = LOGDEFS.SPATIAL_DATA_LOGGER,
    level: int = logging.ERROR,
    warning_action: str = LOGDEFS.IGNORE,
) -> Generator[None, None, None]:
    """Silence a logger below ``level`` and apply ``warning_action`` to warnings in the block.

    The defaults quiet SpatialData's logger and ignore every warning.
    """
    with _quiet_logger(logger_name, level), warnings.catch_warnings():
        warnings.simplefilter(warning_action)
        yield
