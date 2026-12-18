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


class CompartmentInputError(SidusValueError):
    """Raised when compartments, buffers, or the analysis area cannot be used as given.

    Raised for a compartment with unknown keys, a side or bounds without a layer, a layer
    without a side or bounds, both a side and bounds, an unknown side, a bound that is not
    a number, or bounds that keep no distance; for a buffer on a compartment that takes
    none, or one that is not finite; for an analysis area with unknown keys or no included
    layer; for a pixel size that is not positive; for a selection resolving to no single
    table; for a distance column that cannot be computed; for a phenotype that cannot be
    read, names an unknown name, or takes a reserved or base name; and for a ratio term
    that is not a (phenotypes, compartment[, buffer]) term, an area above the line, an
    unknown phenotype or compartment, a negative setting, or odds asked of a ratio whose
    numerator is not a share of its denominator.
    """

    UNKNOWN_KEYS = (
        "Compartment '%s' has unknown keys %s; expected 'layer', 'side', 'min', and 'max'."
    )
    BOUND_WITHOUT_LAYER = "Compartment '%s' sets 'side', 'min', or 'max' without a 'layer'."
    LAYER_WITHOUT_SIDE = (
        "Compartment '%s' names layer '%s' but neither a 'side' ('inside' or 'outside') "
        "nor 'min'/'max' bounds."
    )
    SIDE_AND_BOUNDS = (
        "Compartment '%s' sets 'side' together with 'min' or 'max'; use one or the other."
    )
    BAD_SIDE = "Compartment '%s' has side %r; expected 'inside' or 'outside'."
    BAD_BOUND = "Compartment '%s' has %s %r; bounds are numbers of microns."
    EMPTY_BAND = "Compartment '%s' keeps no distance: 'min' %s um is not below 'max' %s um."
    NO_BUFFER = (
        "Compartment '%s' takes no buffer; got %s um. Only compartments with a 'side' are "
        "buffered."
    )
    BAD_BUFFER = "A buffer must be a finite number of microns; got %r."
    AREA_KEYS = "'analysis_area' has unknown keys %s; expected 'include' and 'exclude'."
    NO_INCLUDED_LAYER = "'analysis_area' includes no layer; name at least one in 'include'."
    PIXEL_SIZE = "'microns_per_pixel' must be positive; got %s."
    NO_SINGLE_TABLE = "Counting needs one table; the selection resolves %s."
    NO_COORDINATES = (
        "Column '%s' is absent from table '%s', and the cells cannot be located to compute "
        "it: %s."
    )
    PHENOTYPE_SYNTAX = (
        "Phenotype '%s' = '%s' cannot be read: %s. Combine names with '&', '|', '~', and "
        "parentheses."
    )
    UNKNOWN_PHENOTYPE_NAMES = (
        "Phenotype '%s' uses %s, which are not lineage values, markers, or true/false "
        "columns of the table; the names are %s."
    )
    RESERVED_PHENOTYPE = "Phenotype name '%s' is reserved; choose another name."
    NEGATED_NAME = "Phenotype name '%s' cannot start with '~', which marks a negative."
    CONTRADICTION = "Phenotype '%s' is asked to be both held and not held."
    RATIO_TERM = (
        "The ratio's %s must be (phenotypes, compartment) or (phenotypes, compartment, "
        "buffer); got %r."
    )
    AREA_NUMERATOR = "Only the denominator can be an area; the numerator is %r."
    UNKNOWN_PHENOTYPE = "'%s' is not a counted phenotype; the phenotypes are %s."
    UNKNOWN_COMPARTMENT = "'%s' is not a compartment; the compartments are %s."
    NEGATIVE_SETTING = "'%s' must not be negative; got %s."
    ODDS_NOT_SHARE = (
        "Odds need the numerator's cells to be among the denominator's; %s over %s is "
        "not a share."
    )
    BASE_NAME_REDEFINED = (
        "Phenotype '%s' = '%s' takes the name of a lineage value, marker, or true/false "
        "column; choose another name."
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


class SurvivalInputError(SidusValueError):
    """Raised when values or a clinical table cannot be used to compare survival.

    Raised for a time or event column absent from the clinical table, for a sample given
    more than once, for values that are not numbers, for a time that is not a non-negative
    number, and for an event that is not true/false or 1/0.
    """

    MISSING_COLUMN = "Column '%s' is absent from the clinical table; the columns are %s."
    DUPLICATE_SAMPLES = "The %s give samples %s more than once; give each sample once."
    NOT_NUMBERS = "The values must be numbers; got dtype %s."
    BAD_TIME = "Column '%s' must hold non-negative times; samples %s have %s."
    BAD_EVENT = "Column '%s' must hold events as true/false or 1/0; samples %s have %s."
