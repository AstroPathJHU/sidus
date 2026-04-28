"""circuss warnings"""

from contextlib import contextmanager
import functools
import logging
import warnings


from sidus.logging.sidus_logging import sidus_logger
from sidus.logging._log_constants import LOGDEFS, WARN


def deprecated_function(new_function, _logger=sidus_logger):
    """Decorator to mark a function as deprecated"""

    # pylint: disable=unused-argument
    def custom_showwarning(
        message, category, filename, lineno, file=None, line=None
    ):
        """Custom showwarning function to log warnings"""
        formatted_warning = warnings.formatwarning(
            message, category, filename, lineno, line
        )
        _logger.warning(formatted_warning)

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with warnings.catch_warnings():
                warnings.simplefilter("default", DeprecationWarning)
                warnings.showwarning = custom_showwarning
                warnings.warn(
                    WARN.DEPRCATION % (func.__name__, new_function.__name__),
                    DeprecationWarning,
                    stacklevel=2,
                )
            return func(*args, **kwargs)

        return wrapper

    return decorator


def deprecated_arg_name(aliases, _logger=sidus_logger):
    """Decorator to mark a argument as deprecated"""

    # pylint: disable=unused-argument
    def custom_showwarning(
        message, category, filename, lineno, file=None, line=None
    ):
        """Custom showwarning function to log warnings"""
        formatted_warning = warnings.formatwarning(
            message, category, filename, lineno, line
        )
        _logger.warning(formatted_warning)

    def decorator(func):
        @functools.wraps(func)
        def wrapper(**kwargs):
            for name, alia in aliases.items():
                if name in kwargs:
                    with warnings.catch_warnings():
                        warnings.simplefilter("default", DeprecationWarning)
                        warnings.showwarning = custom_showwarning
                        warnings.warn(
                            WARN.DEPRCATION % (name, alia),
                            DeprecationWarning,
                            stacklevel=2,
                        )
                    kwargs[alia] = kwargs.pop(name)

        return wrapper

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
