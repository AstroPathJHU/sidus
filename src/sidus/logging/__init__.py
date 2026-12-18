"""Classes and methods to manage the logs.

Change the level of the package's log with ``sidus_logger.setLevel``; for example
``sidus_logger.setLevel("WARNING")`` hides the INFO lines.
"""

from ._log_constants import LOGDEFS, WARN
from .sidus_logging import sidus_logger

__all__ = ("LOGDEFS", "WARN", "sidus_logger")
