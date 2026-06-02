"""Constants used throughout the package for data methods."""

from dataclasses import dataclass
from typing import Any, ClassVar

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
    EMPTY_STRING: ClassVar[str] = ""
    UNIQUE_INDEX_SPACER: ClassVar[str] = "-"
    LABEL_SPACER: ClassVar[str] = "_"
    #
    IN_TISSUE_ID: ClassVar[str] = "in_tissue"
    IN_TISSUE_TRUE_VALUE: ClassVar[int] = 1
    IN_TISSUE_FALSE_VALUE: ClassVar[int] = 0
    #
    OUTER_JOIN: ClassVar[str] = "outer"
    RIGHT_JOIN: ClassVar[str] = "right"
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


@dataclass
class SIDUSCONST:
    """constants for the SpatialData sidus system alignment."""

    #
    ATTRS_KEY: ClassVar[str] = "sidus_attrs"
    #
    DATATYPE_KEY: ClassVar[str] = "datatype_key"
    MODALITY_KEY: ClassVar[str] = "modality_key"
    MERGED_KEY: ClassVar[str] = "merged_key"
    MERGED_KEY_ID: ClassVar[str] = "merged"
    SAMPLEID_KEY: ClassVar[str] = "sampleid_key"
    #
    SPOTS_LABEL: ClassVar[str] = "spots"
    SAMPLE_LABEL: ClassVar[str] = "sampleid"
    """
    Label used to identify a sample's data.
    """
    #
    SIDUS_KEYS: ClassVar[list[str]] = [
        DATATYPE_KEY,
        MODALITY_KEY,
        MERGED_KEY,
        SAMPLEID_KEY,
    ]
    DEFAULT_SIDUS_KEYS: ClassVar[list[str | None]] = [
        None,
        None,
        MERGED_KEY_ID,
        SAMPLE_LABEL,
    ]
    #
    SIDUS_DEFAULT_ATTRS_LIST: ClassVar[list[list[str | None]]] = [
        SIDUS_KEYS,
        DEFAULT_SIDUS_KEYS,
    ]
    #
    ANNOTATIONS: ClassVar[str] = "annotations"
    """
    Label used to identify a sample's annotations.
    """
    IMAGES: ClassVar[str] = "image"
    """
    Label used to identify a sample's image.
    """
    RGBS_LABEL: ClassVar[str] = "rgb"
    """
    Label used to identify a sample's rgb image.
    """
    CELLS_LABEL: ClassVar[str] = "cells"
    """
    Label used to identify a sample's cell data.
    """
    CELLS_BOUNDARIES: ClassVar[str] = f"{CELLS_LABEL}_boundaries"
    """
    Label used to identify a sample's cell geometry data.
    """
    CELLS_POSITIONS: ClassVar[str] = f"{CELLS_LABEL}_positions"
    """
    Label used to identify a sample's cell geom point data.
    """
    CELLS_POINTS: ClassVar[str] = f"{CELLS_LABEL}_points"
    """
    Label used to identify a sample's cell x,y point data.
    """
    CELLS_TABLE: ClassVar[str] = f"{CELLS_LABEL}_table"
    """
    Label used to identify a sample's cell x,y point data.
    """


@dataclass
class MODALITYCONST:
    """A list of accepted data modalities."""

    #
    MULTI_MODALITY_ID: ClassVar[str] = "multi"
    VISIUM_MODALITY_ID: ClassVar[str] = "visium"
    XENIUM_MODALITY_ID: ClassVar[str] = "xenium"
    VECTRA_MODALITY_ID: ClassVar[str] = "vectra"
    POLARIS_MODALITY_ID: ClassVar[str] = "polaris"
    #
    MULTI_DATATYPE: ClassVar[str] = "multi"
    RNA_DATATYPE: ClassVar[str] = "rna"
    MIF_DATATYPE: ClassVar[str] = "mIF"
    #
    RNA_MERGED_KEY: ClassVar[str] = DCONST.LABEL_SPACER.join(
        (SIDUSCONST.MERGED_KEY_ID, RNA_DATATYPE)
    )
    MIF_MERGED_KEY: ClassVar[str] = DCONST.LABEL_SPACER.join(
        (SIDUSCONST.MERGED_KEY_ID, MIF_DATATYPE)
    )


@dataclass
class SpatialDataCONST:
    """constants associated with the SpatialData generic package."""

    TABLE_ID: ClassVar[str] = "table"
    SCALE0: ClassVar[str] = "scale0"
    SCALE1: ClassVar[str] = "scale1"
    MULTISCALE: ClassVar[str] = "multiscale"
    #
    DEF_IMAGE_DIMS: ClassVar[tuple[str, str, str]] = ("c", "y", "x")
    #
    GLOBAL_CS: ClassVar[str] = "global"
    LOWRES_CS: ClassVar[str] = "downscaled_lowres"
    HIRES_CS: ClassVar[str] = "downscaled_hires"
    #
    HIRES_IMAGE: ClassVar[str] = "hires_image"
    LOWRES_IMAGE: ClassVar[str] = "lowres_image"
    #
    SPATIAL: ClassVar[str] = "spatial"
    #
    DEF_SHAPE_TRANSFORMATIONS: ClassVar[dict[str, Any]] = {
        GLOBAL_CS: Identity(),
    }
    #
    ELEMENT_TYPES: ClassVar[list[str]] = [
        "images",
        "labels",
        "shapes",
        "points",
        "tables",
    ]
    MODEL_TO_ELEMENT_TYPE: ClassVar[dict[Any, str]] = {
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
    MERGE_TYPE: ClassVar[str] = "unique"
    UNS_MERGE_TYPE: ClassVar[str] = "unique"
    JOIN_TYPE: ClassVar[str] = DCONST.OUTER_JOIN
    FILL_VALUE: ClassVar[int] = 0
    OBS_ID: ClassVar[str] = "obs"
