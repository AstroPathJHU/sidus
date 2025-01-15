"""
logging class for the package
"""

import logging

from ._log_constants import LOGDEFS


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


init_log(logging.ERROR)
