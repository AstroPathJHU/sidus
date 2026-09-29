"""Analysis-related exceptions for sidus."""

from sidus.logging.exceptions._base_exceptions import SidusValueError


class RNAAnalysisInputError(SidusValueError):
    """Either gene_sets or use_default_set must be passed and not both."""

    RNA_ANALYSIS_NO_GENES = "either gene_sets or use_default_set must be passed and not both"

    def __init__(self) -> None:
        super().__init__(self.RNA_ANALYSIS_NO_GENES)
