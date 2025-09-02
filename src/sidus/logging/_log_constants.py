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

    STD_SAMPLE_ERROR = "sampleid: %s"
    STD_IMAGE_ERROR = "sampleid: %s"
    RNA_ANALYSIS_NO_GENES = (
        "either gene_sets or use_default_set must be passed and not both"
    )
    COORDINATE_SYSTEM = (
        "Coordinate system %s not found in SpatialData instance."
    )
    COORDINATE_SYSTEM_ELEMENT = (
        "Coordinate system %s not found in "
        "SpatialData instance, element: %s."
    )
    COLUMN_INPUT_ERROR = "`column` must be a string or a mapping, not %s."
    MISSING_LOWRES_IMAGE = (
        "low resolution image is required for multiscale, "
        "but missing for sampleid: %s"
    )
    MISSING_HIRES_IMAGE = (
        "high resolution image is required for multiscale, "
        "but missing for sampleid: %s"
    )


@dataclass
class WARN:
    """warning messages"""

    #
    SPOTS_FILE_WARNING = (
        "could not find tissue_positions or tissue_positions_list"
    )
    #
    DEPRCATION = "'%s' is deprecated use '%s' instead."
    COLUMN_DEPRECATION = (
        "`column` input as a mapping is deprecated and will be"
        "removed in a future version. Use `groups` instead for"
        "filtering."
    )
