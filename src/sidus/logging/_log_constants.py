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
    COLUMN_DEPRECATION = (
        "`column` input as a mapping is deprecated and will be"
        "removed in a future version. Use `groups` instead for"
        "filtering."
    )
    SCHEME_CATEGORICAL_CONFLICT = (
        "'scheme' classifies '%s' regardless of 'categorical=False'; classifying anyway."
    )
    QUERY_MULTIPLE_ELEMENTS = (
        "The query resolved %d elements %r; returning a SpatialData holding each "
        "result. Pass 'as_sdata=True' to request this form, or select one element to "
        "return its result directly."
    )
    QUERY_SAMPLE_NOT_CARRIED = "Sample %r is not among the values of the sample column"
