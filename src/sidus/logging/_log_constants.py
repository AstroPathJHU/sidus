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
    RNA_ANALYSIS_NO_GENES = " ".join(
        (
            "either gene_sets or use_default_set",
            "must be passed and not both",
        )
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
