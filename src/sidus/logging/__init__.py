"""The package logger, :data:`~.LOGDEFS`, and :data:`~.WARN`.

Change the level of the package's log with :meth:`~logging.Logger.setLevel` on
:data:`~.sidus_logger`.

Examples:
    Hide the INFO lines.

    .. code-block:: python

        from sidus.logging import sidus_logger

        sidus_logger.setLevel("WARNING")
"""

from ._log_constants import LOGDEFS, WARN
from .sidus_logging import sidus_logger

__all__ = ("LOGDEFS", "WARN", "sidus_logger")
