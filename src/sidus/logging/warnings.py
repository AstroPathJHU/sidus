"""circuss warnings."""

import functools
import logging
import warnings
from contextlib import contextmanager

from sidus.logging._log_constants import LOGDEFS, WARN
from sidus.logging.exceptions._misc import DeprecatedAndReplacementArgumentError
from sidus.logging.sidus_logging import sidus_logger


@contextmanager
def sidus_warning(_logger=sidus_logger):
    """Temporarily redirect warnings to the package logger."""

    # pylint: disable=unused-argument
    def sidus_show_warning(
        message,
        category,
        filename,
        lineno,
        file=None,  # noqa: ARG001
        line=None,
    ):
        formatted_warning = warnings.formatwarning(
            message, category, filename, lineno, line
        )
        _logger.warning(formatted_warning)

    with warnings.catch_warnings():
        warnings.simplefilter("default", DeprecationWarning)
        warnings.showwarning = sidus_show_warning
        yield


def deprecated_function(new_function, _logger=sidus_logger):
    """Decorator to mark a function as deprecated."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with sidus_warning(_logger=_logger):
                warnings.warn(
                    WARN.DEPRECATION % (func.__name__, new_function.__name__),
                    DeprecationWarning,
                    stacklevel=2,
                )
            return func(*args, **kwargs)

        return wrapper

    return decorator


def deprecated_arg_name(aliases, _logger=sidus_logger):
    """Decorator to mark a argument as deprecated."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for name, alia in aliases.items():
                if name in kwargs:
                    if alia in kwargs and not alia.endswith("kwargs"):
                        raise DeprecatedAndReplacementArgumentError(name, alia)
                    with sidus_warning(_logger=_logger):
                        warnings.warn(
                            WARN.DEPRECATION % (name, alia),
                            DeprecationWarning,
                            stacklevel=2,
                        )
                    if alia in kwargs and alia.endswith("kwargs"):
                        kwargs[alia] = {
                            name: kwargs.pop(name),
                            **kwargs[alia],
                        }
                    elif alia.endswith("kwargs"):
                        kwargs[alia] = {name: kwargs.pop(name)}
                    else:
                        kwargs[alia] = kwargs.pop(name)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def deprecated_class(new_class, _logger=sidus_logger):
    """Decorator to mark a class as deprecated."""

    def decorator(cls):
        original_init = cls.__init__

        @functools.wraps(original_init)
        def wrapped_init(self, *args, **kwargs):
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
def _suppress_spatialdata_warnings(
    logger_name: str = LOGDEFS.SPATIAL_DATA_LOGGER,
    level=logging.ERROR,
    warning_action=LOGDEFS.IGNORE,
):
    """Context manager to suppress warnings from SpatialData logger."""
    logger = logging.getLogger(logger_name)
    old_level = logger.level
    logger.setLevel(level)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter(warning_action)
            yield
    finally:
        logger.setLevel(old_level)
