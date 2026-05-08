"""Constants for different path properties used in the code."""

from dataclasses import dataclass

from spatialdata_io._constants._constants import VisiumKeys


@dataclass
class PCONST:
    """Constants for general paths used in the code."""

    #######################
    # project level paths #
    #######################
    SAMPLES_SPEC = "samples.csv"
    ############################
    # samples csv column names #
    ############################
    SAMPLES_ID = "sampleid"
    SAMPLES_RNA_ID = "spatial_rna_id"
    STATIC_SAMPLE_ID = f"<{SAMPLES_ID}>"
    #
    H5AD_FILE = "adata.h5ad"


@dataclass
class VisiumCONST:
    """Constants for visium spatial paths used in the code."""

    # spatial rna paths
    SPATIAL_RNA_SPEC = [
        f"spatial_rna/{VisiumKeys.FILTERED_COUNTS_FILE}",
        VisiumKeys.FILTERED_COUNTS_FILE,
    ]
    SPATIAL_SPEC = "spatial"
    SPATIAL_PATH_SCANPY_VARNAME = "path"
    SPATIAL_COUNT_FILE = "count_file"
    SPATIAL_SOURCE_IMAGE_PATH = "source_image_path"
    # spaceranger paths
    BARCODES_SPEC = "barcodes.tsv"
    FEATURES_SPEC = "features.tsv"
    MATRIX_SPEC = "matrix.mtx"
    FILTERED_COUNTS_SPEC = VisiumKeys.FILTERED_COUNTS_FILE
    #
    TISSUE_POSITIONS_SPEC_1 = VisiumKeys.SPOTS_FILE_1
    TISSUE_POSITIONS_SPEC_2 = VisiumKeys.SPOTS_FILE_2
    #
    FILE_NAMES = [
        BARCODES_SPEC,
        FEATURES_SPEC,
        VisiumKeys.FILTERED_COUNTS_FILE,
        VisiumKeys.RAW_COUNTS_FILE,
        MATRIX_SPEC,
    ]
    #
    ALIGNED_FIDUCIALS_SPEC = "aligned_fiducials.jpg"
    DETECTED_TISSUE_IMAGE_SPEC = "detected_tissue_image.jpg"
    #
    TISSUE_HIRES_IMAGE_SPEC = "tissue_hires_image.png"
    TISSUE_LOWRES_IMAGE_SPEC = "tissue_lowres_image.png"
    SPATIAL_EXTEN = "-1"
    #
    CELL_ANNOTATIONS = "*_Anns.csv"


@dataclass
class XeniumCONST:
    """Constants for visium spatial paths used in the code."""

    # spatial rna paths
    SPATIAL_RNA_SPEC = "spatial_rna"
    SPATIAL_SPEC = "spatial"
    #
    XENIUM_SPECS = "experiment.xenium"
    #
    CELLID = "cell_id"
    BOUNDARIES_X = "vertex_x"
    BOUNDARIES_Y = "vertex_y"
    Z_LEVEL = "z_level"
    NUCLEUS_COUNT = "nucleus_count"
    #
    CELLS_BOUNDARIES_SPEC = "cell_boundaries.parquet"
    NUCLEUS_BOUNDARIES_SPEC = "nucleus_boundaries.parquet"
    CELLS_LABELS_SPEC = "cells.zarr.zip"
    NUCLEUS_LABELS_SPEC = "nucleus.zarr.zip"
    TRANSCRIPTS_SPEC = "transcripts.parquet"
    #
    CELLS_BOUNDARIES = "cells_boundaries"
    CELLS_LABELS = "cells_labels"
    NUCLEUS_BOUNDARIES = "nucleus_boundaries"
    NUCLEUS_LABELS = "nucleus_labels"
    TRANSCRIPTS = "transcripts"
    #
    SPATIAL_EXTEN = "-1"
    SDATA_ZARR_SPEC = "spatial_data.zarr"


@dataclass
class AstroPathCONST:
    """Constants for AstroPath spatial paths used in the code."""

    DBLOAD = "dbload"
    ANNOTATIONS = "*_regions.csv"
    ANNOTATIONS_METADATA = "*_annotations.csv"
    FIELDS = "*_fields.csv"
    IMAGE = ["*zarr", "wsi/*zarr"]
    IHC_IMAGE = "IHC/*.ndpi"
    HE_IMAGE = "HE/*.ndpi"
    CELLS_TABLE = [
        "cells.parquet",
        "wsi/cells.parquet",
        "inform_data/Phenotyped/Results/Tables",
    ]
    CELLS_BOUNDARIES = [
        "cells_boundaries.parquet",
        "wsi/cells_boundaries.parquet",
        "geom/inform",
    ]
    NUCLEUS_BOUNDARIES = [
        "nucleus_boundaries.parquet",
        "wsi/nucleus_boundaries.parquet",
        "geom/inform",
    ]
    IM3_FOLDER = "im3"
    BATCHID_TXT_CANDIDATES = ["BatchID.txt", "batchid.txt"]
    MERGE_CONFIG = "../Batch/MergeConfig"

    EXPR_BITMAP = {
        "DAPI": 0,
        "480": 2,
        "520": 4,
        "540": 8,
        "570": 16,
        "620": 32,
        "650": 64,
        "670": 128,
        "690": 256,
    }
    # Merge Config Columns
    TARGET = "target"
    TARGETTYPE = "targettype"
    OPAL = "opal"
    COMPARTMENT = "compartment"
    COEXPRESSIONSTATUS = "coexpressionstatus"
    IMAGEQA = "imageqa"
    #
    MEMBRANE = "membrane"
    TUMOR = "Tumor"
    LINEAGE = "Lineage"
    EXPRESSION = "Expression"
    OTHER = "Other"
    #
    CELLID = "cellid"
