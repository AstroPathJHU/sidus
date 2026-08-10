"""logging class for the package."""

import logging
import warnings

from sidus.logging._log_constants import LOGDEFS

# these messages are coming from spatialdata_io and we are ignoring it
# because it is not something we can control / maintain thus it just
# causes confusion
#
warnings.filterwarnings(
    "ignore",
    message=".*legacy Dask DataFrame implementation is deprecated.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*pkg_resources is deprecated as an API.*",
)


def _set_log_level(log_level: int | None = None) -> None:
    """Set the log level."""
    if log_level is not None:
        logging.getLogger(LOGDEFS.PACKAGE_NAME).setLevel(log_level)


def _set_log_formatting() -> None:
    """Set the log formatting."""
    formatter = logging.Formatter(LOGDEFS.LOGGING_FORMAT)
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logging.getLogger(LOGDEFS.PACKAGE_NAME).addHandler(handler)


sidus_logger = logging.getLogger(LOGDEFS.PACKAGE_NAME)


def init_log(log_level: int | None = None) -> None:
    """Set up the log for sidus.

    Args:
        log_level: the log level to set for the package logger
    """
    _set_log_level(log_level)
    _set_log_formatting()


init_log(logging.INFO)
