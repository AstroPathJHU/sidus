"""circuss log exceptions"""

from .sidus_logging import sidus_logger
from ._log_constants import EXCEPT


class RNAAnalysisInputError(Exception):
    """
    Either gene_sets or use_default_set must be passed and not both
    """

    def __init__(self):
        sidus_logger.error(EXCEPT.RNA_ANALYSIS_NO_GENES)
        super().__init__()


class CoordinateSystemError(ValueError):
    """
    Raised when an invalid coordinate system is passed
    """

    def __init__(self, cs, element_id):
        if isinstance(element_id, str):
            sidus_logger.error(EXCEPT.COORDINATE_SYSTEM_ELEMENT, cs, element_id)
            super().__init__(
                EXCEPT.COORDINATE_SYSTEM_ELEMENT % (cs, element_id)
            )
        else:
            sidus_logger.error(EXCEPT.COORDINATE_SYSTEM, cs)
            super().__init__(EXCEPT.COORDINATE_SYSTEM % cs)


class ColumnInputError(TypeError):
    """
    Raised when an invalid column type is passed
    """

    def __init__(self, col_type):
        sidus_logger.error(EXCEPT.COLUMN_INPUT_ERROR, type(col_type))
        super().__init__(EXCEPT.COLUMN_INPUT_ERROR % type(col_type))


class MissingLowResImageError(ValueError):
    """
    Raised when a low res image is missing for multiscale
    """

    def __init__(self, sampleid):
        sidus_logger.error(EXCEPT.MISSING_LOWRES_IMAGE, sampleid)
        super().__init__(EXCEPT.MISSING_LOWRES_IMAGE % sampleid)


class MissingHighResImageError(ValueError):
    """
    Raised when a high res image is missing for multiscale
    """

    def __init__(self, sampleid):
        sidus_logger.error(EXCEPT.MISSING_HIRES_IMAGE, sampleid)
        super().__init__(EXCEPT.MISSING_HIRES_IMAGE % sampleid)
