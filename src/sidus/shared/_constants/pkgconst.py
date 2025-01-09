"""Constants used throughout the package for data methods."""

from dataclasses import dataclass


@dataclass
class DCONST:
    """constants used throughout the package for general data methods"""

    #
    ATTRS_KEY = "sidus"
    #
    UNIQUE_INDEX_SPACER = "-"
    LABEL_SPACER = "_"
    #
    MULTI_MODALITY_ID = "multi"
    RNA_MODALITY_ID = "rna"
    IR_MODALITY_ID = "ir"
    SPATIALDATA_TABLE_ID = "table"
    #
    DATATYPE_KEY = "datatype_key"
    MERGED_KEY = "merged_key"
    MERGED_KEY_ID = "merged"
    #
    RNA_MODALITY_MERGED_KEY = LABEL_SPACER.join(
        (MERGED_KEY_ID, RNA_MODALITY_ID)
    )
    #
    IR_MODALITY_MERGED_KEY = LABEL_SPACER.join((MERGED_KEY_ID, IR_MODALITY_ID))
    #
    # DEF_COORD_SYSTEM_KEY = "default_coordinate_system_key"
    # DEF_VISIUM_COORD_SYSTEM_KEY = "downscaled_hires"
    #
    IN_TISSUE_ID = "in_tissue"
    IN_TISSUE_TRUE_VALUE = 1
    IN_TISSUE_FALSE_VALUE = 0
    #
    OUTER_JOIN = "outer"
    RIGHT_JOIN = "right"
    DICT_ORIENT_INDEX = "index"
    #
    # anndata join variables
    #
    ANNDATA_MERGE_TYPE = "unique"
    ANNDATA_UNS_MERGE_TYPE = "unique"
    ANNDATA_JOIN_TYPE = OUTER_JOIN
    ANNDATA_FILL_VALUE = 0
    #
    SUM_FUNC = "sum"
    COUNT_FUNC = "count"
    SHANNON_FUNC = "shannon"
    #
    OBSERVS_ID = "obs"
    GEX_OBS_ID = "GEX"
    GEN_OBS_ID = "GEN"
    VARIABLE_COL_ID = "variable"
    #
    LEVENSHTIEN_DISTANCE = "levenshtein"
