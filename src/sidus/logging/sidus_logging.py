"""
logging class for the package
"""

import logging
import warnings

from sidus.logging._log_constants import LOGDEFS

# Patch SpatialData to add support for displacement field transforms.
# pylint: disable=unused-import
from sidus.shared import _spatialdata_patch  # noqa: F401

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


def _set_log_level(log_level=None):
    """
    set the log level
    """
    if log_level is not None:
        logging.getLogger(LOGDEFS.PACKAGE_NAME).setLevel(log_level)


def _set_log_formatting():
    """
    set the log formatting
    """
    formatter = logging.Formatter(LOGDEFS.LOGGING_FORMAT)
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logging.getLogger(LOGDEFS.PACKAGE_NAME).addHandler(handler)


sidus_logger = logging.getLogger(LOGDEFS.PACKAGE_NAME)


def init_log(log_level):
    """
    set up the log for circuss

    Args:
        log_level:
    """
    _set_log_level(log_level)
    _set_log_formatting()


init_log(logging.INFO)
