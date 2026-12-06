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
    """Raised when a table cannot be analyzed as it was selected.

    Raised for a table selected with a query clause, and for a table lacking the layer it
    was selected with.
    """

    QUERY_CLAUSES = (
        "Table '%s' is selected with a query, and an analysis runs on the whole table; "
        "select it without 'column', 'where', or 'groupby'."
    )
    MISSING_LAYER = (
        "Table '%s' has no layer '%s'; name one of its layers or omit 'layer_name'."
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

    Raised for a sample without exactly one table, image, and shapes element, for an
    embedding that is not a matrix of finite values, for table instances the shapes do not
    hold exactly once, for spots covering no image pixel or reading a non-finite one, and for
    an image with fewer than three channels or no contrast across its spots.
    """

    ELEMENT_COUNTS = (
        "Sample '%s' needs exactly one table, one image, and one shapes element for SpaGCN; "
        "got %d tables, %d images, and %d shapes in %s."
    )
    NOT_A_MATRIX = "'use_rep' '%s' of table '%s' has shape %s; SpaGCN needs a 2-D matrix."
    NON_FINITE_FEATURES = "'use_rep' '%s' of table '%s' is non-finite in %d rows: %s."
    MISSING_INSTANCES = "Table '%s' annotates %d instances shapes '%s' does not hold: %s."
    DUPLICATE_INSTANCES = "Shapes '%s' holds %d of the table's instances more than once: %s."
    SPOTS_WITHOUT_PIXELS = "%d spots of shapes '%s' cover no pixel of image '%s': %s."
    NON_FINITE_SPOTS = "%d spots of shapes '%s' cover non-finite pixels of image '%s': %s."
    FEW_CHANNELS = "Image '%s' has %d channels; SpaGCN reads three."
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
