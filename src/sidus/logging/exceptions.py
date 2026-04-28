"""sidus logging exceptions"""

from sidus.logging.sidus_logging import sidus_logger


class InvalidInputPathError(TypeError):
    """
    Raised when an invalid input path is passed
    """

    INVALID_INPUT_PATH = (
        "Invalid input path: %s of type %s. "
        "Input must be a boolean, Path or str."
    )

    def __init__(self, path):
        sidus_logger.error(self.INVALID_INPUT_PATH, path, type(path))
        super().__init__(self.INVALID_INPUT_PATH % (path, type(path)))


class MissingLowResImageError(ValueError):
    """
    Raised when a low res image is missing for multiscale Visium
    """

    MISSING_LOWRES_IMAGE = (
        "low resolution image is required for multiscale, "
        "but missing for sampleid: %s"
    )

    def __init__(self, sampleid):
        sidus_logger.error(self.MISSING_LOWRES_IMAGE, sampleid)
        super().__init__(self.MISSING_LOWRES_IMAGE % sampleid)


class MissingHighResImageError(ValueError):
    """
    Raised when a high res image is missing for multiscale Visium
    """

    MISSING_HIRES_IMAGE = (
        "high resolution image is required for multiscale, "
        "but missing for sampleid: %s"
    )

    def __init__(self, sampleid):
        sidus_logger.error(self.MISSING_HIRES_IMAGE, sampleid)
        super().__init__(self.MISSING_HIRES_IMAGE % sampleid)


class InvalidAstroPathSampleIDError(ValueError):
    """
    Raised when an invalid sampleid is passed
    """

    INVALID_SAMPLEID = (
        "Invalid sampleid: %s. SampleID must be convertable to integer "
        "for AstroPath loading"
    )

    def __init__(self, sampleid):
        sidus_logger.error(self.INVALID_SAMPLEID, sampleid)
        super().__init__(self.INVALID_SAMPLEID % sampleid)


class RNAAnalysisInputError(Exception):
    """
    Either gene_sets or use_default_set must be passed and not both
    """

    RNA_ANALYSIS_NO_GENES = (
        "either gene_sets or use_default_set must be passed and not both"
    )

    def __init__(self):
        sidus_logger.error(self.RNA_ANALYSIS_NO_GENES)
        super().__init__()


class CoordinateSystemError(ValueError):
    """
    Raised when an invalid coordinate system is passed
    """

    COORDINATE_SYSTEM = (
        "Coordinate system %s not found in SpatialData instance."
    )

    COORDINATE_SYSTEM_ELEMENT = (
        "Coordinate system %s not found in "
        "SpatialData instance, element: %s."
    )

    def __init__(self, cs, element_id):
        if isinstance(element_id, str):
            sidus_logger.error(self.COORDINATE_SYSTEM_ELEMENT, cs, element_id)
            super().__init__(self.COORDINATE_SYSTEM_ELEMENT % (cs, element_id))
        else:
            sidus_logger.error(self.COORDINATE_SYSTEM, cs)
            super().__init__(self.COORDINATE_SYSTEM % cs)


class ColumnInputError(TypeError):
    """
    Raised when an invalid column type is passed in ShapesHandler

    ShapesHandler is primarily used in plotting functions.
    """

    COLUMN_INPUT_ERROR = "`column` must be a string or a mapping, not %s."

    def __init__(self, col_type):
        sidus_logger.error(self.COLUMN_INPUT_ERROR, type(col_type))
        super().__init__(self.COLUMN_INPUT_ERROR % type(col_type))


class ElementLookupError(TypeError):
    """
    Raised when an invalid column type is passed in ShapesHandler

    ShapesHandler is primarily used in plotting functions.
    """

    ELEMENT_LOOKUP_MISSING = (
        "No %s found for requested ids: %s, sampleid: %s, and coordinate "
        "system: %s."
    )

    ELEMENT_LOOKUP_MISSING_TABLES = (
        "No %s found for requested ids: %s, sampleid: %s, column: %s, "
        "var_column: %s, and coordinate system: %s."
    )

    def __init__(
        self,
        element_type,
        requested_ids,
        sampleid,
        coordinate_system,
        column,
        var_column,
    ):
        if element_type != "tables":
            sidus_logger.error(
                self.ELEMENT_LOOKUP_MISSING,
                element_type,
                requested_ids,
                sampleid,
                coordinate_system,
            )
            super().__init__(
                self.ELEMENT_LOOKUP_MISSING
                % (element_type, requested_ids, sampleid, coordinate_system)
            )
        else:
            sidus_logger.error(
                self.ELEMENT_LOOKUP_MISSING_TABLES,
                element_type,
                requested_ids,
                sampleid,
                column,
                var_column,
                coordinate_system,
            )
            super().__init__(
                self.ELEMENT_LOOKUP_MISSING_TABLES
                % (
                    element_type,
                    requested_ids,
                    sampleid,
                    column,
                    var_column,
                    coordinate_system,
                )
            )
