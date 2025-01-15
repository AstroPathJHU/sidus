"""Constants for the log messages"""

from dataclasses import dataclass


@dataclass
class LOGDEFS:
    """Logging defaults"""

    PACKAGE_NAME = "sidus"
    LOGGING_FORMAT = "%(name)s; %(levelname)s: %(message)s; %(asctime)s"
    SPATIAL_DATA_LOGGER = "spatialdata._logging"
    IGNORE = "ignore"


@dataclass
class EXCEPT:  # pylint: disable=too-few-public-methods
    """Error messages"""

    STD_ASTROPATHDB_ERROR = "database: %s"
    STD_ASTROPATHDB_SAMPLE_ERROR = "database: %s, sampleid: %s"
    STD_ASTROPATHDB_IMAGE_ERROR = "database: %s, sampleid: %s, level: %s"


@dataclass
class WARNINGS:
    """warning messages"""

    #
    SPOTS_FILE_WARNING = (
        "could not find tissue_positions or tissue_positions_list"
    )
    #
