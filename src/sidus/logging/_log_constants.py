"""Constants for the log messages."""

from dataclasses import dataclass


@dataclass
class LOGDEFS:
    """Logging defaults."""

    PACKAGE_NAME = "sidus"
    LOGGING_FORMAT = "%(name)s; %(levelname)s: %(message)s; %(asctime)s"
    SPATIAL_DATA_LOGGER = "spatialdata._logging"
    IGNORE = "ignore"


@dataclass
class WARN:
    """warning messages."""

    #
    SPOTS_FILE_WARNING = "could not find tissue_positions or tissue_positions_list"
    #
    DEPRECATION = "'%s' is deprecated use '%s' instead."
    EMPTY_SELECTION = (
        "The selection for element '%s' holds zero points after filtering; "
        "nothing will be drawn. Check the filter values."
    )
    COLUMN_DEPRECATION = (
        "`column` input as a mapping is deprecated and will be"
        "removed in a future version. Use `groups` instead for"
        "filtering."
    )
