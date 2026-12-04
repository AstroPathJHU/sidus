"""Analysis-related exceptions for sidus."""

from sidus.logging.exceptions._base_exceptions import SidusValueError


class RNAAnalysisInputError(SidusValueError):
    """Raised when the var sets given to an RNA analysis name no vars to analyze.

    Raised for a var set name that is not a default var set, for an empty mapping of var
    sets, and for a var set with none of its vars in a table.
    """

    UNKNOWN_VAR_SET = "'%s' is not a default var set; expected one of %s or a mapping."
    EMPTY_VAR_SETS = "'var_sets' holds no var sets; pass a default var set or a mapping."
    NO_VARS_IN_TABLE = "Var set '%s' has none of its vars %s in table '%s'."


class HVGWorkingLayerError(SidusValueError):
    """Raised when the layer a highly variable gene pipeline works on cannot be used."""

    COUNTS_LAYER = (
        "`layer_name` cannot be 'counts', the layer that keeps the raw values of the working "
        "matrix; name another layer or omit `layer_name`."
    )

    def __init__(self) -> None:
        super().__init__(self.COUNTS_LAYER)
