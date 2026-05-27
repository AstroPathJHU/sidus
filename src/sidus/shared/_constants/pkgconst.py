"""Constants used throughout the package for data methods."""

from dataclasses import dataclass

from spatialdata.models import (
    Image2DModel,
    Labels2DModel,
    PointsModel,
    ShapesModel,
    TableModel,
)
from spatialdata.transformations.transformations import Identity


@dataclass
class DCONST:
    """generic constants used throughout the package."""

    #
    EMPTY_STRING = ""
    UNIQUE_INDEX_SPACER = "-"
    LABEL_SPACER = "_"
    #
    IN_TISSUE_ID = "in_tissue"
    IN_TISSUE_TRUE_VALUE = 1
    IN_TISSUE_FALSE_VALUE = 0
    #
    OUTER_JOIN = "outer"
    RIGHT_JOIN = "right"
    DICT_ORIENT_INDEX = "index"
    #
    SUM_FUNC = "sum"
    COUNT_FUNC = "count"
    SHANNON_FUNC = "shannon"
    #
    GEX_OBS_ID = "GEX"
    GEN_OBS_ID = "GEN"
    VARIABLE_COL_ID = "variable"
    #
    LEVENSHTIEN_DISTANCE = "levenshtein"
    #
    COLOR = "color"
    #
    TOTAL_COUNTS = "total_counts"
    SCORE_EXTEN = "score"
    COUNTS_EXTEN = "counts"
    #
    DISPLACEMENT_INTERP = {
        "order": 1,
        "mode": "nearest",
        "cval": 0.0,
        "prefilter": True,
    }
    IMAGE_INTERP = {
        "order": 1,
        "mode": "constant",
        "cval": 0.0,
        "prefilter": True,
    }


@dataclass
class SIDUSCONST:
    """constants for the SpatialData sidus system alignment."""

    #
    ATTRS_KEY = "sidus_attrs"
    #
    DATATYPE_KEY = "datatype_key"
    MODALITY_KEY = "modality_key"
    MERGED_KEY = "merged_key"
    MERGED_KEY_ID = "merged"
    SAMPLEID_KEY = "sampleid_key"
    #
    SPOTS_LABEL = "spots"
    SAMPLE_LABEL = "sampleid"
    """
    Label used to identify a sample's data.
    """
    #
    SIDUS_KEYS = [DATATYPE_KEY, MODALITY_KEY, MERGED_KEY, SAMPLEID_KEY]
    DEFAULT_SIDUS_KEYS = [None, None, MERGED_KEY_ID, SAMPLE_LABEL]
    #
    SIDUS_DEFAULT_ATTRS_LIST = [SIDUS_KEYS, DEFAULT_SIDUS_KEYS]
    #
    ANNOTATIONS = "annotations"
    """
    Label used to identify a sample's annotations.
    """
    IMAGES = "image"
    """
    Label used to identify a sample's image.
    """
    RGBS_LABEL = "rgb"
    """
    Label used to identify a sample's rgb image.
    """
    CELLS_LABEL = "cells"
    """
    Label used to identify a sample's cell data.
    """
    CELLS_BOUNDARIES = f"{CELLS_LABEL}_boundaries"
    """
    Label used to identify a sample's cell geometry data.
    """
    CELLS_POSITIONS = f"{CELLS_LABEL}_positions"
    """
    Label used to identify a sample's cell geom point data.
    """
    CELLS_POINTS = f"{CELLS_LABEL}_points"
    """
    Label used to identify a sample's cell x,y point data.
    """
    CELLS_TABLE = f"{CELLS_LABEL}_table"
    """
    Label used to identify a sample's cell x,y point data.
    """


@dataclass
class MODALITYCONST:
    """A list of accepted data modalities."""

    #
    MULTI_MODALITY_ID = "multi"
    VISIUM_MODALITY_ID = "visium"
    XENIUM_MODALITY_ID = "xenium"
    VECTRA_MODALITY_ID = "vectra"
    POLARIS_MODALITY_ID = "polaris"
    #
    MULTI_DATATYPE = "multi"
    RNA_DATATYPE = "rna"
    MIF_DATATYPE = "mIF"
    #
    RNA_MERGED_KEY = DCONST.LABEL_SPACER.join(
        (SIDUSCONST.MERGED_KEY_ID, RNA_DATATYPE)
    )
    MIF_MERGED_KEY = DCONST.LABEL_SPACER.join(
        (SIDUSCONST.MERGED_KEY_ID, MIF_DATATYPE)
    )


@dataclass
class SpatialDataCONST:
    """constants associated with the SpatialData generic package."""

    TABLE_ID = "table"
    SCALE0 = "scale0"
    SCALE1 = "scale1"
    MULTISCALE = "multiscale"
    #
    DEF_IMAGE_DIMS = ("c", "y", "x")
    #
    GLOBAL_CS = "global"
    LOWRES_CS = "downscaled_lowres"
    HIRES_CS = "downscaled_hires"
    #
    HIRES_IMAGE = "hires_image"
    LOWRES_IMAGE = "lowres_image"
    #
    SPATIAL = "spatial"
    #
    DEF_SHAPE_TRANSFORMATIONS = {
        GLOBAL_CS: Identity(),
    }
    #
    ELEMENT_TYPES = ["images", "labels", "shapes", "points", "tables"]
    MODEL_TO_ELEMENT_TYPE = {
        Image2DModel: "images",
        Labels2DModel: "labels",
        ShapesModel: "shapes",
        PointsModel: "points",
        TableModel: "tables",
    }


@dataclass
class AnndataCONST:
    """constants for working with AnnData elements."""

    #
    # anndata join variables
    #
    MERGE_TYPE = "unique"
    UNS_MERGE_TYPE = "unique"
    JOIN_TYPE = DCONST.OUTER_JOIN
    FILL_VALUE = 0
    OBS_ID = "obs"
