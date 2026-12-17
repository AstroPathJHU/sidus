"""Constants for the log messages."""

from dataclasses import dataclass


@dataclass
class LOGDEFS:
    """Logging defaults."""

    PACKAGE_NAME = "sidus"
    LOGGING_FORMAT = "%(name)s; %(levelname)s: %(message)s; %(asctime)s"
    SPATIAL_DATA_LOGGER = "spatialdata._logging"
    OME_ZARR_READER_LOGGER = "ome_zarr.reader"
    IGNORE = "ignore"


@dataclass
class WARN:
    """warning messages."""

    #
    SPOTS_FILE_WARNING = "could not find tissue_positions or tissue_positions_list"
    NDPI_LEVEL_PAGES = "NDPI level %d has %d pages, only the first page will be used."
    XOA_ABOVE_CEILING = (
        "XOA version %s of '%s' is newer than the newest supported major version, %d; "
        "loading it with the newest supported layout."
    )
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
    VARS_ABSENT_FROM_TABLE = (
        "Var set '%s' names vars %s absent from table '%s'; counting the set without them."
    )
    AREA_LAYER_ABSENT = (
        "Analysis-area layer '%s' is absent from samples %s; their analysis area is built "
        "without it."
    )
    NO_ANALYSIS_AREA = (
        "Samples %s hold none of the included layers %s; their counts and areas are missing."
    )
    UNSUPPORTED_ASTROPATH_IMAGE_VERSION = (
        "Unsupported AstroPath ImageVersion. Expected '1.0', got %s (Note a "
        "value of 0.0 may indicate this is not an AstroPath OME ZARR image "
        "which is not yet implemented)."
    )
