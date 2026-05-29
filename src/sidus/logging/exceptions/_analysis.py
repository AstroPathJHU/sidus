"""Analysis-related exceptions for sidus."""

from sidus.logging.sidus_logging import sidus_logger


class RNAAnalysisInputError(Exception):
    """Either gene_sets or use_default_set must be passed and not both."""

    RNA_ANALYSIS_NO_GENES = (
        "either gene_sets or use_default_set must be passed and not both"
    )

    def __init__(self):
        sidus_logger.error(self.RNA_ANALYSIS_NO_GENES)
        super().__init__()
