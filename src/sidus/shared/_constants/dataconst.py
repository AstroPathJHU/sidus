"""Data constants used throughout the package for data methods."""

from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class SpatialCONST:
    """Constants for spatial use, for the codebase."""

    SCALE: ClassVar[str] = "scale"
    """Prefix of the level names in a multiscale image."""
    PHYSICAL: ClassVar[str] = "physical"
    """Physical coordinates for spatial data."""
    INTRINSIC: ClassVar[str] = "intrinsic"
    """Coordinate system of an image's own pixel grid."""
    TRANSFORM_DICT: ClassVar[str] = "transform_dict"
    """Image attribute holding the transforms a loader read with the image."""
    X: ClassVar[str] = "x"
    Y: ClassVar[str] = "y"
    Z: ClassVar[str] = "z"
    C: ClassVar[str] = "c"
    CHANNEL: ClassVar[str] = "channel"
    """Axis type of the channel dimension."""
    #
    SPACING: ClassVar[str] = "spacing"
    ORIGIN: ClassVar[str] = "origin"
    DIRECTION: ClassVar[str] = "direction"
    PIXEL_CENTER: ClassVar[float] = 0.5
    """Intrinsic origin of an image, the center of its first pixel, in pixels."""
    #
    SPATIAL_AXES_2D: ClassVar[tuple[str, str]] = (Y, X)
    """The axes of a 2D spatial image."""
    SPATIAL_AXES_2D_NDIM: ClassVar[int] = 2
    """The number of dimensions of a 2D spatial image."""
    SPATIAL_AXES: ClassVar[tuple[str, str, str]] = (Z, Y, X)
    """The axes of a 3D spatial image."""
    LABEL_DIMS_2D: ClassVar[tuple[str, str]] = SPATIAL_AXES_2D
    LABEL_NDIMS_2D: ClassVar[int] = 2
    #
    LABEL_DIMS_3D: ClassVar[tuple[str, str, str]] = (Z, Y, X)
    LABEL_NDIMS_3D: ClassVar[int] = 3
    """The dimensions of a 3D spatial image."""
    SPATIAL_NDIMS_ALLOW: ClassVar[tuple[int, int]] = (LABEL_NDIMS_2D, LABEL_NDIMS_3D)
    """Spatial dimensionality supported for an image, excluding the channel dimension."""
    LABEL_TILE_SIZE: ClassVar[int] = 4096
    """Pixels per tile side when rasterizing labels; a 4096² int32 tile is 64 MiB per task."""
    #
    IMAGE_DIMS_2D: ClassVar[tuple[str, str]] = (C, Y, X)
    NDIMS_2D: ClassVar[int] = 3
    IMAGE_DIMS_3D: ClassVar[tuple[str, str, str]] = (C, Z, Y, X)
    NDIMS_3D: ClassVar[int] = 4
    #
    DIMS: ClassVar[str] = "dims"
    TREE_SEP: ClassVar[str] = "/"
    DATATREE_SEPARATOR: ClassVar[str] = TREE_SEP
    #
    MASK: ClassVar[str] = "mask"


@dataclass(frozen=True)
class TransformCONST:
    """Constants for coordinate system and transformation metadata."""

    COORDINATE_SYSTEMS: ClassVar[str] = "coordinateSystems"
    COORDINATE_TRANSFORMATIONS: ClassVar[str] = "coordinateTransformations"
    #
    AXES: ClassVar[str] = "axes"
    NAME: ClassVar[str] = "name"
    TYPE: ClassVar[str] = "type"
    UNIT: ClassVar[str] = "unit"
    INPUT: ClassVar[str] = "input"
    OUTPUT: ClassVar[str] = "output"
    PATH: ClassVar[str] = "path"
    #
    SPACE: ClassVar[str] = "space"
    DISPLACEMENT: ClassVar[str] = "displacement"
    MICROMETER: ClassVar[str] = "micrometer"
    #
    IDENTITY: ClassVar[str] = "identity"
    SCALE: ClassVar[str] = "scale"
    """Transformation type, and the key its parameters are stored under."""
    TRANSLATION: ClassVar[str] = "translation"
    ROTATION: ClassVar[str] = "rotation"
    AFFINE: ClassVar[str] = "affine"
    SEQUENCE: ClassVar[str] = "sequence"
    TRANSFORMATIONS: ClassVar[str] = "transformations"
    TRANSFORMATION: ClassVar[str] = "transformation"
    """Singular spelling of the sequence key, accepted on read."""
    BIJECTION: ClassVar[str] = "bijection"
    FORWARD: ClassVar[str] = "forward"
    INVERSE: ClassVar[str] = "inverse"


class ColorShapes(IntEnum):
    """Color shapes for plotting."""

    RGB = 3
    RGBA = 4
    MAX_DEFAULT_COLORS = 9
    EMPTY = 0
    GREY_SCALE_NDIMS = 2


@dataclass(frozen=True)
class ColorCONST:
    """Constants for color mapping and transformation."""

    ASINH: ClassVar[str] = "asinh"
    LOG: ClassVar[str] = "log"
    LINEAR: ClassVar[str] = "linear"
    SQRT: ClassVar[str] = "sqrt"
    #
    SCALING: ClassVar[str] = "scaling"
    LINEAR_WIDTH: ClassVar[str] = "linear_width"
    CONTRAST: ClassVar[str] = "contrast"
    EPSILON: ClassVar[str] = "epsilon"
    #
    GAMMA: ClassVar[float] = 1.0
    SCALING_DEFAULT: ClassVar[float] = 1.0
    LINEAR_WIDTH_DEFAULT: ClassVar[float] = 1.0
    CONTRAST_DEFAULT: ClassVar[float] = 1.0
    EPSILON_DEFAULT: ClassVar[float] = 1e-6
    #
    DEFAULT_FALLBACK_CMAP: ClassVar[str] = "cet_glasbey_dark"
    DEFAULT_CATEGORICAL: ClassVar[str] = "tab10"
    DEFAULT_CONTINUOUS: ClassVar[str] = "viridis"
    NA_COLOR: ClassVar[tuple[float, float, float]] = (0.0, 0.0, 0.0)
    #
    R: ClassVar[str] = "r"
    G: ClassVar[str] = "g"
    B: ClassVar[str] = "b"
    RGB: ClassVar[tuple[str, str, str]] = (R, G, B)


@dataclass(frozen=True)
class DCONST:
    """generic constants used throughout the package."""

    EMPTY_STRING: ClassVar[str] = ""
    UNIQUE_INDEX_SPACER: ClassVar[str] = "-"
    LABEL_SPACER: ClassVar[str] = "_"
    #
    IN_TISSUE_ID: ClassVar[str] = "in_tissue"
    IN_TISSUE_TRUE_VALUE: ClassVar[int] = 1
    IN_TISSUE_FALSE_VALUE: ClassVar[int] = 0
    #
    OUTER_JOIN: ClassVar[str] = "outer"
    INNER_JOIN: ClassVar[str] = "inner"
    RIGHT_JOIN: ClassVar[str] = "right"
    LEFT_JOIN: ClassVar[str] = "left"
    DICT_ORIENT_INDEX: ClassVar[str] = "index"
    #
    SUM_FUNC: ClassVar[str] = "sum"
    COUNT_FUNC: ClassVar[str] = "count"
    SHANNON_FUNC: ClassVar[str] = "shannon"
    #
    GEX_OBS_ID: ClassVar[str] = "GEX"
    GEN_OBS_ID: ClassVar[str] = "GEN"
    VARIABLE_COL_ID: ClassVar[str] = "variable"
    #
    LEVENSHTIEN_DISTANCE: ClassVar[str] = "levenshtein"
    #
    LAYER: ClassVar[str] = "layer"
    COLOR: ClassVar[str] = "color"
    #
    TOTAL_COUNTS: ClassVar[str] = "total_counts"
    SCORE_EXTEN: ClassVar[str] = "score"
    COUNTS_EXTEN: ClassVar[str] = "counts"
    #
    DISPLACEMENT_INTERP: ClassVar[dict[str, int | float | bool]] = {
        "order": 1,
        "mode": "nearest",
        "cval": 0.0,
        "prefilter": True,
    }
    IMAGE_INTERP: ClassVar[dict[str, int | float | bool]] = {
        "order": 1,
        "mode": "constant",
        "cval": 0.0,
        "prefilter": True,
    }
    DTYPE: ClassVar[str] = "dtype"
    """Used to identify the datatype of a sample."""


@dataclass(frozen=True)
class QueryCONST:
    """Constants for query operations."""

    QUERY: ClassVar[str] = "query"
    MAP: ClassVar[str] = "map"
    SELECT: ClassVar[str] = "select"
    WHERE: ClassVar[str] = "where"
    JOIN: ClassVar[str] = "join"
    HOW: ClassVar[str] = "how"
    LEFT: ClassVar[str] = "left"
    RIGHT: ClassVar[str] = "right"
    AGG: ClassVar[str] = "agg"
    DTYPE: ClassVar[str] = "dtype"
    ALIAS: ClassVar[str] = "alias"
    COLUMN: ClassVar[str] = "column"
    GROUPBY: ClassVar[str] = "groupby"
    #
    CLAUSE_KEYS: ClassVar[tuple[str, ...]] = (COLUMN, WHERE, GROUPBY, JOIN, SELECT)
    """Clause names for the select clause keys.

    These will be replaced by the enums in ``expr`` when they are all implemented.
    """
    BASE_CONFIG: ClassVar[str] = "base_config"
    #
    AXIS: ClassVar[str] = "axis"
    RAGGED: ClassVar[str] = "ragged"
    SOURCE: ClassVar[str] = "source"
    #
    KIND: ClassVar[str] = "kind"
    FIELD: ClassVar[str] = "field"
    VALUE: ClassVar[str] = "value"
    VALUES: ClassVar[str] = "values"
    COMPUTED: ClassVar[str] = "computed"
    SCALAR: ClassVar[str] = "scalar"
    OPERATOR: ClassVar[str] = "operator"
    ANY: ClassVar[str] = "*"
    N_BETWEEN: ClassVar[int] = 2
    NAME: ClassVar[str] = "name"
    ID_COLUMN: ClassVar[str] = "id_column"
    VAR_COLUMN: ClassVar[str] = "var_column"
    OBS_COLUMN: ClassVar[str] = "obs_column"
    COMPOUND_KEY_SIZE: ClassVar[int] = 2
    """The size of a compound join binding; a join binds on one name or a pair of names."""
    TABLE_NAME: ClassVar[str] = "table_name"
    INSTANCE_KEY: ClassVar[str] = "instance_key"


@dataclass(frozen=True)
class DEFCONST:
    """Default constants used throughout the package."""

    SMALL_IMAGE_SIZE: ClassVar[int] = 4_000
    """Default size for small images, in pixels."""


@dataclass(frozen=True)
class MIFDEFCONST:
    """Default constants for multiplex immunofluorescence data."""

    MIXING_MATRIX: ClassVar[dict[int, dict[int, str]]] = {
        9: {
            1: "#005592",  # "#0000FF" "#89CFF0","#005592"
            2: "#11FF00",  # "#7BC043",
            3: "#b3b300",  # "#FFF300" "#F4E76F" "#928600" "#FFFF00"
            4: "#D10000",  # "#FF0000" "#EE4035"
            5: "#923D00",  # "#de8f05" "#E8692B" "#F37736"
            6: "#00FFFF",  # "#2CBECC"
            7: "#FE00FE",  # "#e76ff4" "#FF00FF" "#B361B4"
            8: "#808080",
            9: "#000000",
        },
        8: {
            1: "#0000FF",  # "#0000FF" "#89CFF0","#005592"
            2: "#19BB17",  # "#7BC043", 19BB17, 11FF00
            3: "#C9C012",  # "#FFF300""#F4E76F""#928600""#FFFF00"C9C012,b3b300
            4: "#B91919",  # "#FF0000" "#EE4035", B91919, D10000
            5: "#923D00",  # "#de8f05" "#E8692B" "#F37736" A55A16, 923D00
            6: "#1A959C",  # "#2CBECC", 00FFFF
            7: "#FF00FF",  # "#e76ff4" "#FF00FF" "#B361B4", FE00FE
            8: "#808080",
        },
        7: {
            1: "#0000FF",  # "#0000FF" "#89CFF0","#005592"
            2: "#19BB17",  # "#7BC043", 19BB17, 11FF00
            3: "#C9C012",  # "#FFF300""#F4E76F""#928600""#FFFF00"C9C012,b3b300
            4: "#B91919",  # "#FF0000" "#EE4035", B91919, D10000
            5: "#923D00",  # "#de8f05" "#E8692B" "#F37736" A55A16, 923D00
            6: "#1A959C",  # "#2CBECC", 00FFFF
            7: "#FF00FF",  # "#e76ff4" "#FF00FF" "#B361B4", FE00FE
        },
        5: {
            1: "#005592",  # "#0000FF" "#89CFF0","#005592"
            2: "#923D00",  # "#7BC043", 11FF00
            3: "#b3b300",  # "#FFF300" "#F4E76F" "#928600" "#FFFF00"
            4: "#00FFFF",  # "#FF0000" "#EE4035"
            5: "#FE00FE",  # "#de8f05" "#E8692B" "#F37736"
        },
    }
    #
    MIXING_MATRIX_B: ClassVar[np.ndarray] = np.array(
        [
            [0.53125, 0.53125, 0.53125],
            [0.06640625, 0.99609375, 0.0],
            [0.81640625, 0.0, 0.0],
            [0.99609375, 0.94921875, 0.0],
            [0.5703125, 0.23828125, 0.0],
            [0.0, 0.46484375, 0.99609375],
            [0.99609375, 0.0, 0.99609375],
            [0.8, 0.8, 0.8],
            [0.0, 0.0, 0.0],
        ]
    )


@dataclass(frozen=True)
class MIFCONST:
    """Constants for multiplex immunofluorescence data."""

    CHANNELS: ClassVar[str] = "channels"
    AUTOFLUORESCENCE: ClassVar[str] = "autofluorescence"
    USE_AUTOFLUORESCENCE: ClassVar[str] = "use_autofluorescence"
    AF: ClassVar[str] = "AF"


@dataclass(frozen=True)
class RNADCONST:
    """constants used throughout the package for rna data methods."""

    GENE_SET_COUNTS: ClassVar[str] = "gene_set_counts"


@dataclass(frozen=True)
class ClusterCONST:
    """Constants for evaluating clustering results."""

    METHODS: ClassVar[tuple[str, ...]] = ("leiden", "kmeans")
    OWNED_LEIDEN_KWARGS: ClassVar[frozenset[str]] = frozenset(
        {
            "key_added",
            "resolution",
            "neighbors_key",
        }
    )
    MIN_CLUSTERS: ClassVar[int] = 2

    MATRIX_NDIM: ClassVar[int] = 2
    N_CHANNELS: ClassVar[int] = 3
    CONTRAST_RTOL: ClassVar[float] = 1e-6
    """The spread of the combined channel over the spots, relative to its largest magnitude,
    at or below which an image has no contrast."""
    N_REFINE_NEIGHBORS: ClassVar[int] = 6
    MAX_IDS_SHOWN: ClassVar[int] = 10


@dataclass(frozen=True)
class CompartmentCONST:
    """Constants for counting cells in tissue compartments.

    Distances are signed, negative inside an annotation layer. Compartment bounds and
    buffers are in microns; distance columns and polygons are in pixels.
    """

    LAYER_KEY: ClassVar[str] = "lname"
    """Column of the annotation shapes that names each polygon's layer."""
    TUMOR_LAYER: ClassVar[str] = "tumor"
    REGRESSION_LAYER: ClassVar[str] = "regression"
    TUMOR_DISTANCE: ClassVar[str] = "tdist"
    """AstroPath's distance column for the tumor layer; other layers use `<layer>_dist`."""
    DISTANCE_SUFFIX: ClassVar[str] = "_dist"
    #
    LAYER: ClassVar[str] = "layer"
    SIDE: ClassVar[str] = "side"
    MIN: ClassVar[str] = "min"
    MAX: ClassVar[str] = "max"
    COMPARTMENT_KEYS: ClassVar[frozenset[str]] = frozenset({LAYER, SIDE, MIN, MAX})
    INSIDE: ClassVar[str] = "inside"
    OUTSIDE: ClassVar[str] = "outside"
    SIDES: ClassVar[frozenset[str]] = frozenset({INSIDE, OUTSIDE})
    INCLUDE: ClassVar[str] = "include"
    EXCLUDE: ClassVar[str] = "exclude"
    AREA_KEYS: ClassVar[frozenset[str]] = frozenset({INCLUDE, EXCLUDE})
    #
    LINEAGE_COLUMN: ClassVar[str] = "phenotype"
    """Column of lineage values, such as ``CD8`` and ``Other``."""
    MARKER_COLUMN: ClassVar[str] = "exprphenotype"
    """Integer column whose bits hold the expression markers."""
    MARKER_UNS_KEY: ClassVar[str] = "astropath_keys"
    MARKER_MAPPINGS: ClassVar[tuple[str, ...]] = ("expr_bitvalues", "db_expr_cols")
    """Keys of `uns["astropath_keys"]` that may map marker names to bits, read in order."""
    #
    AREA_COMPARTMENT: ClassVar[str] = "analysis_area"
    """Key of a ``{}`` compartment that is renamed after the analysis area's layers."""
    ALL_CELLS: ClassVar[str] = "all_cells"
    AREA_NAME: ClassVar[str] = "area"
    """Stands for a compartment's area where a ratio takes a phenotype."""
    RESERVED_PHENOTYPES: ClassVar[frozenset[str]] = frozenset({ALL_CELLS, AREA_NAME})
    NEGATION: ClassVar[str] = "~"
    """Before a phenotype name in a combination, keeps the cells without it."""
    POSITIVE_MARK: ClassVar[str] = "+"
    NEGATIVE_MARK: ClassVar[str] = "-"
    """Marks of a phenotype held or not held in a combination's name, such as ``CD8+``."""
    DEFAULT_COMPARTMENTS: ClassVar[dict[str, dict[str, str]]] = {
        "tumor": {LAYER: TUMOR_LAYER, SIDE: INSIDE},
        "stroma": {LAYER: TUMOR_LAYER, SIDE: OUTSIDE},
        "regression": {LAYER: REGRESSION_LAYER, SIDE: INSIDE},
        "outside regression": {LAYER: REGRESSION_LAYER, SIDE: OUTSIDE},
        AREA_COMPARTMENT: {},
    }
    """Inside keeps distances up to the buffer, outside those beyond it; ``{}`` is all."""
    AREA_NAME_JOIN: ClassVar[str] = " & "
    AREA_NAME_WITHOUT: ClassVar[str] = " without "
    DEFAULT_ANALYSIS_AREA: ClassVar[dict[str, tuple[str, ...]]] = {
        INCLUDE: ("good tissue", "outline"),
        EXCLUDE: (),
    }
    DEFAULT_MICRONS_PER_PIXEL: ClassVar[float] = 0.5
    UM2_PER_MM2: ClassVar[float] = 1e6
    #
    COMPARTMENT: ClassVar[str] = "compartment"
    BUFFER: ClassVar[str] = "buffer_um"
    PHENOTYPE: ClassVar[str] = "phenotype"
    COUNT: ClassVar[str] = "count"
    AREA: ClassVar[str] = "area_mm2"
    PROCESSING: ClassVar[str] = "processing"
    """Table `uns` key holding how the table was built, copied into the definitions."""
    #
    NUMERATOR: ClassVar[str] = "numerator"
    DENOMINATOR: ClassVar[str] = "denominator"
    RATIO: ClassVar[str] = "ratio"
    UNIT: ClassVar[str] = "unit"
    FLAG: ClassVar[str] = "flag"
    LABEL: ClassVar[str] = "label"
    FLAG_OK: ClassVar[str] = "ok"
    FLAG_LOW_COUNT: ClassVar[str] = "low_count"
    """The count denominator is below the minimum; the ratio is kept."""
    FLAG_ZERO_DENOMINATOR: ClassVar[str] = "zero_denominator"
    FLAG_NO_LAYER: ClassVar[str] = "no_layer"
    """The sample lacks a compartment's layer or any analysis area; the ratio is missing."""
    FLAG_ALL_NUMERATOR: ClassVar[str] = "all_numerator"
    """Every denominator cell is a numerator cell, so the odds are infinite; no value."""
    UNIT_PERCENT: ClassVar[str] = "%"
    UNIT_FRACTION: ClassVar[str] = "fraction"
    UNIT_ODDS: ClassVar[str] = "odds"
    UNIT_DENSITY: ClassVar[str] = "cells/mm²"
    DEFAULT_MIN_DENOMINATOR: ClassVar[int] = 50
    INTERVAL_LOW: ClassVar[str] = "interval_low"
    INTERVAL_HIGH: ClassVar[str] = "interval_high"
    INTERVAL_METHOD: ClassVar[str] = "interval_method"
    """The ``attrs`` key naming how a ratio's interval was found."""
    METHOD_BINOMIAL: ClassVar[str] = "binomial (Wilson)"
    """The numerator's cells are among the denominator's: a share of them."""
    METHOD_POISSON_RATIO: ClassVar[str] = "ratio of Poisson counts"
    """The two counts are of different cells: each a Poisson count."""
    METHOD_POISSON: ClassVar[str] = "Poisson (exact)"
    """A count over an area, taken as exact."""


class SurvivalCONST:
    """Constants for comparing survival between samples split at a value's median.

    Samples above the median are ``high``; samples at or below it, ties included, are
    ``low``.
    """

    VALUE: ClassVar[str] = "value"
    TIME: ClassVar[str] = "time"
    EVENT: ClassVar[str] = "event"
    GROUP: ClassVar[str] = "group"
    SURVIVAL: ClassVar[str] = "survival"
    """The Kaplan-Meier estimate of the sample's group at the sample's time."""
    REASON: ClassVar[str] = "reason"
    LOW: ClassVar[str] = "low"
    HIGH: ClassVar[str] = "high"
    GROUPS: ClassVar[tuple[str, str]] = (LOW, HIGH)
    NO_VALUE: ClassVar[str] = "no_value"
    """The sample has no value to rank, so it is left out of the split."""
    NO_CLINICAL: ClassVar[str] = "no_clinical_data"
    """The sample has no time or event in the clinical table, so it is left out."""
    EVENT_VALUES: ClassVar[frozenset[float]] = frozenset({0.0, 1.0})
    THRESHOLD: ClassVar[str] = "threshold"
    """A value at or below which a sample is called an event on the ROC curve."""
    FALSE_POSITIVE_RATE: ClassVar[str] = "false_positive_rate"
    TRUE_POSITIVE_RATE: ClassVar[str] = "true_positive_rate"


@dataclass(frozen=True)
class GENESETCONST:
    """Gene sets to use.

    Genes are from scanpy book tutorial.
    """

    #
    NAIVE_CD20_B_CELLS: ClassVar[list[str]] = ["MS4A1", "IL4R", "IGHD", "FCRL1", "IGHM"]
    NAIVE_CD20_B_CELLS_ID: ClassVar[str] = "Naive CD20+ B"
    #
    B_CELLS: ClassVar[list[str]] = [
        "MS4A1",
        "ITGB1",
        "COL4A4",
        "PRDM1",
        "IRF4",
        "PAX5",
        "BCL11A",
        "BLK",
        "IGHD",
        "IGHM",
    ]  # Note IGHD and IGHM are negative markers
    B_CELLS_ID: ClassVar[str] = "B cells"
    #
    PLASMA_CELLS: ClassVar[list[str]] = [
        "MZB1",
        "HSP90B1",
        "FNDC3B",
        "PRDM1",
        "IGKC",
        "JCHAIN",
    ]
    PLASMA_CELLS_ID: ClassVar[str] = "Plasma Cells"
    # Note PAX5 is a negative marker
    PLASMABLAST_CELLS: ClassVar[list[str]] = ["XBP1", "PRDM1", "PAX5"]
    PLASMABLAST_CELLS_ID: ClassVar[str] = "Plasmablast Cells"
    #
    CD4_T_CELLS: ClassVar[list[str]] = ["CD4", "IL7R", "TRBC2"]
    CD4_T_CELLS_ID: ClassVar[str] = "CD4 T Cells"
    #
    CD8_T_CELLS: ClassVar[list[str]] = [
        "CD8A",
        "CD8B",
        "GZMK",
        "GZMA",
        "CCL5",
        "GZMB",
        "GZMH",
        "GZMA",
    ]
    CD8_T_CELLS_ID: ClassVar[str] = "CD8 T Cells"
    #
    T_NAIVE_CELLS: ClassVar[list[str]] = ["LEF1", "CCR7", "TCF7"]
    T_NAIVE_CELLS_ID: ClassVar[str] = "Naive T Cells"
    #
    PDC_CELLS: ClassVar[list[str]] = ["GZMB", "IL3RA", "COBLL1", "TCF4"]
    PDC_CELLS_ID: ClassVar[str] = "pDC Cells"
    #
    CD3_T_CELLS: ClassVar[list[str]] = ["CD3E"]
    CD3_T_CELLS_ID: ClassVar[str] = "CD3E"
    #
    PAN_T_CELLS: ClassVar[list[str]] = CD4_T_CELLS + CD8_T_CELLS + T_NAIVE_CELLS + CD3_T_CELLS
    PAN_T_CELLS_ID: ClassVar[str] = "Pan T Cells"
    #
    PAN_B_CELLS: ClassVar[list[str]] = (
        NAIVE_CD20_B_CELLS + B_CELLS + PLASMA_CELLS + PLASMABLAST_CELLS
    )
    PAN_B_CELLS_ID: ClassVar[str] = "Pan B Cells"
    #
    T_CELL_SETS: ClassVar[dict[str, list[str]]] = {
        PAN_T_CELLS_ID: PAN_T_CELLS,
        CD3_T_CELLS_ID: CD3_T_CELLS,
        T_NAIVE_CELLS_ID: T_NAIVE_CELLS,
        CD8_T_CELLS_ID: CD8_T_CELLS,
        CD4_T_CELLS_ID: CD4_T_CELLS,
    }
    #
    B_CELL_SETS: ClassVar[dict[str, list[str]]] = {
        PAN_B_CELLS_ID: PAN_B_CELLS,
        NAIVE_CD20_B_CELLS_ID: NAIVE_CD20_B_CELLS,
        B_CELLS_ID: B_CELLS,
        PLASMA_CELLS_ID: PLASMA_CELLS,
        PLASMABLAST_CELLS_ID: PLASMABLAST_CELLS,
    }
    #
    DEFAULT_LYMPHOCYTE_GENE_SETS: ClassVar[dict[str, dict[str, list[str]]]] = {
        "t_cells": T_CELL_SETS,
        "b_cells": B_CELL_SETS,
    }
    #

    HOUSEKEEPING_PATTERNS: ClassVar[dict[str, str]] = {
        "mt": "^MT-",
        "ribo": "^RP[SL]",
        "hb": "^HB[^P]",
    }
    QC_GROUPS: ClassVar[dict[str, list[str]]] = {"qc_vars": list(HOUSEKEEPING_PATTERNS)}
    MIN_CELLS: ClassVar[str] = "min_cells"
    GENE_THRESHOLDS: ClassVar[frozenset[str]] = frozenset(
        {
            "min_counts",
            MIN_CELLS,
            "max_counts",
            "max_cells",
        }
    )
