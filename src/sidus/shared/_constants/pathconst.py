"""Constants for different path properties used in the code."""

from dataclasses import dataclass
from typing import ClassVar

from spatialdata.models import TableModel
from spatialdata_io._constants._constants import VisiumKeys

from sidus.shared._constants.dataconst import SpatialCONST, TransformCONST
from sidus.shared._constants.pkgconst import SIDUSCONST


@dataclass(frozen=True)
class PathCONST:
    """Constants for general paths used in the code."""

    SAMPLES_CSV_PATH: ClassVar[str] = "samples_csv_path"
    """The key for the samples csv path in the project kwargs."""
    PROJECT_PATH: ClassVar[str] = "project_path"
    """The key for the project path in the project kwargs."""
    SAMPLES_SPEC: ClassVar[str] = "samples.csv"
    """The name of the default samples csv file."""
    SAMPLEID: ClassVar[str] = SIDUSCONST.SAMPLEID
    """The sample identifier used in the package and what is expected in the samples.csv file."""
    STATIC_SAMPLE_ID: ClassVar[str] = f"<{SAMPLEID}>"
    """Used to represent a string replacement for the ``sampleid`` in paths to make paths dynamic"""
    H5AD_FILE: ClassVar[str] = "adata.h5ad"
    """The name of the default h5ad file for a sample."""
    SPATIAL_RNA: ClassVar[str] = "spatial_rna"
    """The name of the default spatial_rna directory for a sample."""
    SAMPLE_PATH: ClassVar[str] = "sample_path"
    """The name of the default sample_path directory for a sample."""
    IS_GOOD: ClassVar[str] = "isgood"
    """The name of the default isgood column in the samples.csv file."""
    MAPPING_COLUMN_SUFFIXES: ClassVar[tuple[str, ...]] = ("_kwargs", "_kwargs_io")
    """The samples.csv column name endings whose cells hold a JSON object."""
    BOOL_CELLS: ClassVar[dict[str, bool]] = {"true": True, "false": False}
    """The samples.csv text cells read as a bool, once stripped and lowercased."""


@dataclass(frozen=True)
class VisiumCONST:
    """Constants for visium spatial paths used in the code."""

    SPATIAL_RNA_SPEC: ClassVar[list[str]] = [
        f"{PathCONST.SPATIAL_RNA}/{VisiumKeys.FILTERED_COUNTS_FILE}",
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
    ANNOTATION_SUFFIX: ClassVar[str] = "_anno"
    #
    LOWRES_CS: ClassVar[str] = "downscaled_lowres"
    HIRES_CS: ClassVar[str] = "downscaled_hires"
    #
    HIRES_IMAGE: ClassVar[str] = "hires_image"
    LOWRES_IMAGE: ClassVar[str] = "lowres_image"
    #
    INSTANCE_KEY: ClassVar[str] = "spot_id"
    REGION_KEY = TableModel.REGION_KEY
    #
    BARCODE: ClassVar[str] = "barcode"


@dataclass(frozen=True)
class XeniumCONST:
    """The names an XOA output fixes, and the xenium loader's keys, versions, and defaults."""

    XENIUM_SPECS: ClassVar[str] = "experiment.xenium"
    PIXEL_SIZE: ClassVar[str] = "pixel_size"
    ANALYSIS_SW_VERSION: ClassVar[str] = "analysis_sw_version"
    XENIUM_RANGER: ClassVar[str] = "xenium_ranger"
    """The manifest entry a xeniumranger rerun adds."""
    XR_VERSION: ClassVar[str] = "version"
    """The version key inside the xeniumranger rerun entry."""
    XOA_VERSION_PATTERN: ClassVar[str] = r"^[xX]enium-(\d+\.\d+\.\d+)"
    """10x's ``xenium-<version>`` form; the group is the major, minor, and patch."""
    XOA_VERSION_FLOOR: ClassVar[str] = "2.0.0"
    XOA_MAJOR_CEILING: ClassVar[int] = 4
    #
    NUCLEUS_BOUNDARIES_SPEC: ClassVar[str] = "nucleus_boundaries.parquet"
    CELLS_BOUNDARIES_SPEC: ClassVar[str] = "cell_boundaries.parquet"
    TRANSCRIPTS_SPEC: ClassVar[str] = "transcripts.parquet"
    #
    CELL_ID: ClassVar[str] = "cell_id"
    """The cell id's key in every XOA file holding one.

    It names a string column in the parquets and the ``(prefix, suffix)`` ``uint32`` pairs in
    the cell segmentation.
    """
    LABEL_ID: ClassVar[str] = "label_id"
    """A boundary polygon's id, the label image's value inside that polygon."""
    VERTEX_X: ClassVar[str] = "vertex_x"
    VERTEX_Y: ClassVar[str] = "vertex_y"
    LABEL_INDEX: ClassVar[str] = "label_index"
    """The index name of the nucleus boundaries element."""
    UNASSIGNED: ClassVar[str] = "UNASSIGNED"
    """The ``cell_id`` of a transcript outside every cell."""
    FEATURE_NAME: ClassVar[str] = "feature_name"
    TRANSCRIPTS_COORDINATES: ClassVar[dict[str, str]] = {
        "x_location": SpatialCONST.X,
        "y_location": SpatialCONST.Y,
        "z_location": SpatialCONST.Z,
    }
    """The transcripts file's coordinate columns, mapped to the points axes they become."""
    #
    CELLS_TABLE_SPEC: ClassVar[str] = "cell_feature_matrix.h5"
    CELLS_SUMMARY_SPEC: ClassVar[str] = "cells.parquet"
    CELLS_SEGMENTATION_SPEC: ClassVar[str] = "cells.zarr.zip"
    MORPHOLOGY_FOCUS_SPEC: ClassVar[str] = "morphology_focus"
    MORPHOLOGY_FOCUS_FILE_SPEC: ClassVar[str] = "morphology_focus_{index:04d}.ome.tif"
    """The XOA 2 and 3 focus file of the channel ``index``, inside the focus directory."""
    MORPHOLOGY_FOCUS_XOA4_FILE_SPEC: ClassVar[str] = "ch{index:04d}_{name}.ome.tif"
    """The XOA 4 focus file of the channel ``index``, which carries the channel's ``name``."""
    MORPHOLOGY_FOCUS_XOA4_MAJOR: ClassVar[int] = 4
    """The first XOA major naming the focus files by channel index and name."""
    #
    CELLS_TABLE: ClassVar[str] = "cells_table"
    CELLS_SUMMARY: ClassVar[str] = "cells_summary"
    CELLS_SEGMENTATION: ClassVar[str] = "cells_segmentation"
    CELLS_TABLE_FILES: ClassVar[dict[str, str]] = {
        CELLS_TABLE: CELLS_TABLE_SPEC,
        CELLS_SUMMARY: CELLS_SUMMARY_SPEC,
        CELLS_SEGMENTATION: CELLS_SEGMENTATION_SPEC,
    }
    """The cells table files' attribute names, mapped to their default file names."""
    #
    FEATURE_TYPES: ClassVar[str] = "feature_types"
    """The feature matrix's ``var`` column naming each feature's type."""
    PROTEIN_EXPRESSION: ClassVar[str] = "Protein Expression"
    """The feature type of a protein feature."""
    PROTEIN_SCALING_FACTOR: ClassVar[str] = "protein_scaling_factor"
    """The feature matrix attribute holding the fixed-point factor of its protein counts."""
    CENTROIDS: ClassVar[list[str]] = ("x_centroid", "y_centroid")
    """The cell summary's centroid columns, in microns."""
    SEGMENTATION_METHOD: ClassVar[str] = "segmentation_method"
    """The cell summary's column naming how each cell was segmented."""
    NUCLEUS_COUNT: ClassVar[str] = "nucleus_count"
    """The cell summary's integer nucleus count, which ``cell_summary`` holds as a float."""
    CELL_SUMMARY_CENTROIDS: ClassVar[list[str]] = ("cell_centroid_x", "cell_centroid_y")
    """The ``cell_summary`` columns holding the cell centroids, in microns."""
    CELL_SUMMARY_ARRAY: ClassVar[str] = "cell_summary"
    """The per-cell measurements array inside the cell segmentation."""
    CELL_SUMMARY_NAMES: ClassVar[str] = "column_names"
    """The ``cell_summary`` attribute that names its columns."""
    Z_LEVEL: ClassVar[str] = "z_level"
    """The ``cell_summary`` column holding each cell's z level."""
    CELL_SUMMARY_COLS: ClassVar[list[str]] = [
        "cell_area",
        "nucleus_area",
        NUCLEUS_COUNT,
        *CELL_SUMMARY_CENTROIDS,
        Z_LEVEL,
    ]
    """The list of all ``cell_summary`` column names."""
    NUCLEUS_MASK: ClassVar[str] = "masks/0"
    """The nucleus mask's key inside the cell segmentation."""
    CELLS_MASK: ClassVar[str] = "masks/1"
    """The cells mask's key inside the cell segmentation."""
    CELLS_POLYGON_CELLS: ClassVar[str] = "polygon_sets/1/cell_index"
    """The cell row of each cells polygon; row ``p`` is painted ``p + 1`` in the mask."""
    LABELS_SCALE_FACTORS: ClassVar[list[int]] = (2, 2, 2, 2)
    """The label images' default scale factors, which give five levels."""
    ALIGNED_IMAGE_KINDS: ClassVar[tuple[str, ...]] = ("he", "if", "ihc")
    """The aligned image kinds a search recognises; a pin may name any other kind."""
    ALIGNED_IMAGE_SPEC: ClassVar[str] = "*_{kind}_image{ending}"
    """The glob a search matches for one kind and one of the aligned image endings."""
    ALIGNED_SUFFIXES: ClassVar[tuple[str, ...]] = (".ome.tif", ".ome.tiff")
    """The endings an aligned image's file name carries, for the search and the pairing."""
    ALIGNMENT: ClassVar[str] = "alignment.csv"
    """Replaces an aligned image's ending to name its alignment file."""
    ALIGNED_IMAGE_KEY: ClassVar[str] = "image"
    """The key of the image file in a kind's ``aligned_images_kwargs_io`` entry."""
    ALIGNMENT_KEY: ClassVar[str] = "alignment"
    """The key of the optional alignment file in an ``aligned_images_kwargs_io`` entry."""
    AXES: ClassVar[tuple[str, str]] = (SpatialCONST.X, SpatialCONST.Y)
    """The axis order a data file's matrix is written in."""
    SDATA_ZARR_STORE: ClassVar[str] = "spatial_data.zarr"
    """The path to the spatial data zarr store."""
    ALIGNMENT_TRANSFORM: ClassVar[dict] = {
        TransformCONST.TYPE: TransformCONST.AFFINE,
        TransformCONST.PATH: None,
        TransformCONST.AXES: AXES,
    }


@dataclass(frozen=True)
class AstroPathCONST:
    """Constants for AstroPath spatial paths used in the code."""

    DBLOAD: ClassVar[str] = "dbload"
    ANNOTATIONS: ClassVar[str] = "*_regions.csv"
    ANNOTATIONS_METADATA: ClassVar[str] = "*_annotations.csv"
    FIELDS: ClassVar[str] = "*_fields.csv"
    IMAGE: ClassVar[list[str]] = ["*zarr", "wsi/*zarr"]
    IHC_IMAGE: ClassVar[str] = "IHC/*.ndpi"
    HE_IMAGE: ClassVar[str] = "HE/*.ndpi"
    CELLS_TABLE_DATABASE: ClassVar[list[str]] = [
        "cells.parquet",
        "wsi/cells.parquet",
    ]
    CELLS_TABLE_INFORM: ClassVar[list[str]] = ["inform_data/Phenotyped/Results/Tables"]
    CELLS_BOUNDARIES_DATABASE: ClassVar[list[str]] = [
        "cells_boundaries.parquet",
        "wsi/cells_boundaries.parquet",
    ]
    CELLS_BOUNDARIES_INFORM: ClassVar[list[str]] = ["geom/inform"]
    NUCLEUS_BOUNDARIES_DATABASE: ClassVar[list[str]] = [
        "nucleus_boundaries.parquet",
        "wsi/nucleus_boundaries.parquet",
    ]
    NUCLEUS_BOUNDARIES_INFORM: ClassVar[list[str]] = ["geom/inform"]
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
        "780": 512,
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
    #
    IMAGE_ATTRS: ClassVar[str] = "AstroPath"
    """Attribute group an AstroPath image store keeps its metadata under."""
    IMAGE_VERSION: ClassVar[str] = "ImageVersion"
    IMAGE_VERSION_UNSET: ClassVar[str] = "0.0"
    """Version reported for an image store that declares none."""
    IMAGE_VERSION_SUPPORTED: ClassVar[str] = "1.0"


@dataclass(frozen=True)
class ImageIOCONST:
    """Constants for the image file and store formats the image readers accept."""

    NIFTI_SUFFIXES: ClassVar[tuple[str, str]] = (".nii", ".nii.gz")
    NDPI_SUFFIX: ClassVar[str] = ".ndpi"
    OME_TIFF_SUFFIXES: ClassVar[tuple[str, str]] = (".ome.tif", ".ome.tiff")
    ZARR_SUFFIX: ClassVar[str] = ".zarr"
    NPY_SUFFIX: ClassVar[str] = ".npy"
    MAT_SUFFIX: ClassVar[str] = ".mat"
    CSV_SUFFIX: ClassVar[str] = ".csv"
    ZARR_METADATA_FILE: ClassVar[str] = "zarr.json"
    #
    OME: ClassVar[str] = "ome"
    MULTISCALES: ClassVar[str] = "multiscales"
    CHANNEL_NAMES: ClassVar[str] = "channel_names"
    OMERO: ClassVar[str] = "omero"
    OMERO_CHANNELS: ClassVar[str] = "channels"
    OMERO_LABEL: ClassVar[str] = "label"
    #
    SOURCE_PATH: ClassVar[str] = "source_path"
    """Image attribute recording the store an image was read from."""
    GROUP: ClassVar[str] = "group"
    """Image attribute recording the store group a scale was read from."""
    #
    NIFTI_NDIMS: ClassVar[int] = 5
    """Dimensionality of a NIfTI image stored with singleton axes, which the reader drops."""
    NIFTI_DIMS: ClassVar[tuple[str, str, str]] = (
        SpatialCONST.Y,
        SpatialCONST.X,
        SpatialCONST.C,
    )
    """Dimension order the NIfTI reader assigns to the array it loads."""
    DATAARRAY_ZARR_NARRAYS: ClassVar[int] = 4
    """Arrays in a zarr store written from an image ``DataArray``, which are the image and
    its ``c``, ``y`` and ``x`` coordinates."""
    #
    TIFF_RESOLUTION_UNIT: ClassVar[str] = "ResolutionUnit"
    TIFF_RESOLUTION_UNIT_TO_UM: ClassVar[dict[int, float | None]] = {
        1: None,
        2: 25_400,  # inches
        3: 10_000,  # centimeters
    }
    """Micrometers per TIFF ``ResolutionUnit`` value; ``None`` where the tag sets no unit."""
    TIFF_CHANNEL_AXIS: ClassVar[str] = "C"
    """The axis code tifffile gives a series' channel dimension."""
    TIFF_CHANNEL_FIRST_AXES: ClassVar[tuple[str, str]] = ("CYX", "YX")
    """The axes tifffile gives a channel-first series; it squeezes out a lone channel."""
    TIFF_RGB_AXES: ClassVar[str] = "YXS"
    """The axes tifffile gives an interleaved RGB series, its samples last."""
    #
    CHUNK_SIZE: ClassVar[int] = 2048
    """Pixels per chunk side when an image is opened lazily."""
    PYRAMID_SCALES: ClassVar[int] = 10
    """Scales an image pyramid is extended to when its file holds fewer."""
    PYRAMID_SCALE_FACTOR: ClassVar[int] = 2
    """Downsampling factor between consecutive scales added to a pyramid."""
