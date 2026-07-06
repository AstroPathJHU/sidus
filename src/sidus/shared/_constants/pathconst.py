"""Constants for different path properties used in the code."""

from dataclasses import dataclass
from typing import ClassVar

from spatialdata_io._constants._constants import VisiumKeys


@dataclass
class PCONST:
    """Constants for general paths used in the code."""

    #######################
    # project level paths #
    #######################
    SAMPLES_SPEC: ClassVar[str] = "samples.csv"
    ############################
    # samples csv column names #
    ############################
    SAMPLES_ID: ClassVar[str] = "sampleid"
    SAMPLES_RNA_ID: ClassVar[str] = "spatial_rna_id"
    STATIC_SAMPLE_ID: ClassVar[str] = f"<{SAMPLES_ID}>"
    #
    H5AD_FILE: ClassVar[str] = "adata.h5ad"


@dataclass
class VisiumCONST:
    """Constants for visium spatial paths used in the code."""

    # spatial rna paths
    SPATIAL_RNA_SPEC: ClassVar[list[str]] = [
        f"spatial_rna/{VisiumKeys.FILTERED_COUNTS_FILE}",
        VisiumKeys.FILTERED_COUNTS_FILE,
    ]
    SPATIAL_SPEC: ClassVar[str] = "spatial"
    SPATIAL_PATH_SCANPY_VARNAME: ClassVar[str] = "path"
    SPATIAL_COUNT_FILE: ClassVar[str] = "count_file"
    SPATIAL_SOURCE_IMAGE_PATH: ClassVar[str] = "source_image_path"
    # spaceranger paths
    BARCODES_SPEC: ClassVar[str] = "barcodes.tsv"
    FEATURES_SPEC: ClassVar[str] = "features.tsv"
    MATRIX_SPEC: ClassVar[str] = "matrix.mtx"
    FILTERED_COUNTS_SPEC: ClassVar[str] = VisiumKeys.FILTERED_COUNTS_FILE
    #
    TISSUE_POSITIONS_SPEC_1: ClassVar[str] = VisiumKeys.SPOTS_FILE_1
    TISSUE_POSITIONS_SPEC_2: ClassVar[str] = VisiumKeys.SPOTS_FILE_2
    #
    FILE_NAMES: ClassVar[list[str]] = [
        BARCODES_SPEC,
        FEATURES_SPEC,
        VisiumKeys.FILTERED_COUNTS_FILE,
        VisiumKeys.RAW_COUNTS_FILE,
        MATRIX_SPEC,
    ]
    #
    ALIGNED_FIDUCIALS_SPEC: ClassVar[str] = "aligned_fiducials.jpg"
    DETECTED_TISSUE_IMAGE_SPEC: ClassVar[str] = "detected_tissue_image.jpg"
    #
    TISSUE_HIRES_IMAGE_SPEC: ClassVar[str] = "tissue_hires_image.png"
    TISSUE_LOWRES_IMAGE_SPEC: ClassVar[str] = "tissue_lowres_image.png"
    SPATIAL_EXTEN: ClassVar[str] = "-1"
    #
    CELL_ANNOTATIONS: ClassVar[str] = "*_Anns.csv"
    #
    INSTANCE_KEY: ClassVar[str] = "spot_id"
    REGION_KEY = "region"


@dataclass
class XeniumCONST:
    """Constants for visium spatial paths used in the code."""

    # spatial rna paths
    SPATIAL_RNA_SPEC: ClassVar[str] = "spatial_rna"
    SPATIAL_SPEC: ClassVar[str] = "spatial"
    #
    XENIUM_SPECS: ClassVar[str] = "experiment.xenium"
    #
    CELLID: ClassVar[str] = "cell_id"
    BOUNDARIES_X: ClassVar[str] = "vertex_x"
    BOUNDARIES_Y: ClassVar[str] = "vertex_y"
    Z_LEVEL: ClassVar[str] = "z_level"
    NUCLEUS_COUNT: ClassVar[str] = "nucleus_count"
    #
    CELLS_BOUNDARIES_SPEC: ClassVar[str] = "cell_boundaries.parquet"
    NUCLEUS_BOUNDARIES_SPEC: ClassVar[str] = "nucleus_boundaries.parquet"
    CELLS_LABELS_SPEC: ClassVar[str] = "cells.zarr.zip"
    NUCLEUS_LABELS_SPEC: ClassVar[str] = "nucleus.zarr.zip"
    TRANSCRIPTS_SPEC: ClassVar[str] = "transcripts.parquet"
    #
    CELLS_BOUNDARIES: ClassVar[str] = "cells_boundaries"
    CELLS_LABELS: ClassVar[str] = "cells_labels"
    NUCLEUS_BOUNDARIES: ClassVar[str] = "nucleus_boundaries"
    NUCLEUS_LABELS: ClassVar[str] = "nucleus_labels"
    TRANSCRIPTS: ClassVar[str] = "transcripts"
    #
    SPATIAL_EXTEN: ClassVar[str] = "-1"
    SDATA_ZARR_SPEC: ClassVar[str] = "spatial_data.zarr"


@dataclass
class AstroPathCONST:
    """Constants for AstroPath spatial paths used in the code."""

    DBLOAD: ClassVar[str] = "dbload"
    ANNOTATIONS: ClassVar[str] = "*_regions.csv"
    ANNOTATIONS_METADATA: ClassVar[str] = "*_annotations.csv"
    FIELDS: ClassVar[str] = "*_fields.csv"
    IMAGE: ClassVar[list[str]] = ["*zarr", "wsi/*zarr"]
    IHC_IMAGE: ClassVar[str] = "IHC/*.ndpi"
    HE_IMAGE: ClassVar[str] = "HE/*.ndpi"
    CELLS_TABLE: ClassVar[list[str]] = [
        "cells.parquet",
        "wsi/cells.parquet",
        "inform_data/Phenotyped/Results/Tables",
    ]
    CELLS_BOUNDARIES: ClassVar[list[str]] = [
        "cells_boundaries.parquet",
        "wsi/cells_boundaries.parquet",
        "geom/inform",
    ]
    NUCLEUS_BOUNDARIES: ClassVar[list[str]] = [
        "nucleus_boundaries.parquet",
        "wsi/nucleus_boundaries.parquet",
        "geom/inform",
    ]
    IM3_FOLDER: ClassVar[str] = "im3"
    BATCHID_TXT_CANDIDATES: ClassVar[list[str]] = ["BatchID.txt", "batchid.txt"]
    MERGE_CONFIG: ClassVar[str] = "../Batch/MergeConfig"

    EXPR_BITMAP: ClassVar[dict[str, int]] = {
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
    TARGET: ClassVar[str] = "target"
    TARGETTYPE: ClassVar[str] = "targettype"
    OPAL: ClassVar[str] = "opal"
    COMPARTMENT: ClassVar[str] = "compartment"
    COEXPRESSIONSTATUS: ClassVar[str] = "coexpressionstatus"
    IMAGEQA: ClassVar[str] = "imageqa"
    #
    MEMBRANE: ClassVar[str] = "membrane"
    TUMOR: ClassVar[str] = "Tumor"
    LINEAGE: ClassVar[str] = "Lineage"
    EXPRESSION: ClassVar[str] = "Expression"
    OTHER: ClassVar[str] = "Other"
    #
    CELLID: ClassVar[str] = "cellid"
