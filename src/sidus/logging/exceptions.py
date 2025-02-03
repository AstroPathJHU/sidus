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
