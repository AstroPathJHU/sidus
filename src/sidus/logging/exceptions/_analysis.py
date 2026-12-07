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


class TableAnalysisSelectionError(SidusValueError):
    """Raised when a table is selected with a query for an analysis that reads it whole."""

    QUERY_CLAUSES = (
        "Table '%s' is selected with a query, and an analysis runs on the whole table; "
        "select it without 'column', 'where', 'groupby', or 'layer_name'."
    )


class ClusterEvalInputError(SidusValueError):
    """Raised when a clustering evaluation cannot run as configured.

    Raised for a clustering method it does not run, and for Leiden keyword arguments that
    set what the evaluation sets on each run.
    """

    UNKNOWN_METHOD = "'%s' is not a clustering method; expected one of %s."
    OWNED_LEIDEN_KWARGS = (
        "'leiden_kwargs' cannot set %s; the evaluation sets 'key_added' from "
        "'cluster_prefix', 'resolution' from 'param_list', and 'neighbors_key' itself."
    )


class SpaGCNInputError(SidusValueError):
    """Raised when a sample's elements cannot be clustered with SpaGCN.

    Raised for an embedding that is not a matrix of finite values, for table instances the
    shapes do not hold exactly once, for spots covering no image pixel or a non-finite one,
    and for an image with no contrast across its spots.
    """

    NOT_A_FINITE_MATRIX = "'use_rep' '%s' of table '%s' is not a 2-D matrix of finite values."
    UNMATCHED_INSTANCES = (
        "Shapes '%s' must hold each instance of table '%s' exactly once; %d do not: %s."
    )
    UNREAD_SPOTS = (
        "%d spots of shapes '%s' cover no pixel of image '%s', or a non-finite one: %s."
    )
    NO_CONTRAST = "Image '%s' has no contrast across the spots of shapes '%s'."


class HVGWorkingLayerError(SidusValueError):
    """Raised when the layer a highly variable gene pipeline works on cannot be used.

    Raised for a working layer named ``counts``, and for a step given a layer of its own.
    """

    COUNTS_LAYER = (
        "`layer_name` cannot be 'counts', the layer that keeps the raw values of the working "
        "matrix; name another layer or omit `layer_name`."
    )
    STEP_LAYER = (
        "`%s` cannot name a `layer`; the step works on each table's `layer_name`, the layer "
        "the 'counts' backup restores."
    )
