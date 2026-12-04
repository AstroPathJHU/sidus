# pylint: disable=line-too-long

"""Classes that hold static test data for tests.

Contains `ConfigSettings`, the reusable configuration settings for factory
functions that create real data elements. Also contains classes that hold information
related to loading types of data these are: `Data`, `VisiumData`, `XeniumData`, `AxesTestData`,
`AstroPathTestData`, `InFormData`, `SyntheticTestData`, and `SpatialFrameTestData`.

`TransformsTestData` holds synthetic OME-ZARR metadata for testing transforms.
"""

from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
from shapely.geometry import Polygon

from sidus.shared._constants.pathconst import VisiumCONST, XeniumCONST
from sidus.shared._constants.pkgconst import MODALITYCONST


class ConfigSettings:
    """Default sizes, counts, and seeds the factories draw on."""

    DEFAULT_SHAPE: tuple[int, int] = (512, 512)
    NDIM_2D: int = 3
    """Rank of a 2D spatial image with a channel axis (``c``, ``y``, ``x``)."""
    CHANNEL_VARIATIONS: tuple[int, ...] = (1, 3, 4)
    DEFAULT_RANDOM_SEED: int = 42
    DEFAULT_CELL_COUNT: int = 5
    LARGE_CELL_COUNT: int = 5000
    DEFAULT_FIELD_COUNT: int = 2
    LARGE_FIELD_COUNT: int = 10
    DEFAULT_REGION_COUNT: int = 2
    LARGE_REGION_COUNT: int = 5
    MULTISCALE_FACTORS: tuple[int, ...] = (2, 2)
    DEFAULT_REGIONS: tuple[str, ...] = ("tumor", "stroma")


class Data:
    """deterministic metadata for tests."""

    SAMPLEID = "test_sample"
    SAMPLEID_2 = "second_sample"
    SAMPLE_PATH_2 = "X:/sample_2"
    SAMPLE_PATH_1 = "X:/sample_1"
    SAMPLEID_NUM = "1"


class VisiumData:
    """Small deterministic metadata for Visium IR tests."""

    RNA_DATATYPE = MODALITYCONST.RNA_DATATYPE
    RNA_TABLE_KEY = f"{Data.SAMPLEID}_{RNA_DATATYPE}"

    OBS_NAMES = ("AAAC-1", "GGGT-1", "TTTA-1")
    AIRR_ONLY_OBS_NAME = "CCCC-1"
    VAR_NAMES = ("GeneA", "GeneB")

    REGION = f"{Data.SAMPLEID}_spots"
    REGION_KEY = VisiumCONST.REGION_KEY
    INSTANCE_KEY = VisiumCONST.INSTANCE_KEY
    IN_TISSUE = (1, 1, 0)
    SPOT_IDS = (10, 11, 12)

    RNA_X: ClassVar[tuple[tuple[int]]] = ((1, 2), (3, 4), (5, 6))


class XeniumData:
    """Static defaults for the XOA output the Xenium writer produces."""

    PIXEL_SIZE: ClassVar[float] = 0.2125
    """Microns per pixel of the focus image."""
    IMAGE_SHAPE: ClassVar[tuple[int, int]] = (512, 768)
    """The ``(y, x)`` pixel shape of the focus image and the masks."""
    CELL_GRID: ClassVar[tuple[int, int]] = (2, 4)
    """Rows and columns of grid slots, one cell per slot."""
    CELL_MARGIN: ClassVar[int] = 32
    """Pixels between a slot's edge and its cell rectangle."""
    NUCLEUS_MARGIN: ClassVar[int] = 48
    """Pixels between a cell rectangle's edge and its nucleus rectangle."""
    CELL_ID_SUFFIX: ClassVar[int] = 1
    """The dataset suffix shared by every cell id."""
    MULTINUCLEATE_CELL: ClassVar[int] = 0
    """The cell given two nuclei by :attr:`~.XeniumConfig.multinucleate`."""
    NUCLEUS_FREE_CELL: ClassVar[int] = 1
    """The cell given no nucleus by :attr:`~.XeniumConfig.nucleus_free`."""
    OPTS: ClassVar[dict[str, Any]] = {
        "photometric": "minisblack",
        "tile": (256, 256),
        "compression": "zlib",
    }
    MASK_CHUNKS: ClassVar[tuple[int, int]] = (200, 300)
    """The masks' ``(y, x)`` chunks, uneven against :attr:`~.XeniumData.IMAGE_SHAPE`."""
    ALIGNED_DATASET: ClassVar[str] = "dataset"
    """The dataset name that begins an aligned image's file names."""
    ALIGNMENT: ClassVar[tuple[tuple[int, ...], ...]] = ((0, 2, -16), (2, 0, -8), (0, 0, 1))
    """The ``(x, y)`` affine from aligned-image pixels to focus-image pixels.

    It swaps the axes, scales by 2, and translates by whole pixels, so its determinant is
    negative and every cell edge maps to a whole aligned-image pixel.
    """
    ALIGNED_SHAPE: ClassVar[tuple[int, int]] = (384, 256)
    """The ``(y, x)`` pixel shape of an aligned image, which holds every cell."""
    ALIGNED_CHANNEL_FIRST_KIND: ClassVar[str] = "if"
    """The aligned image kind written channel-first; every other kind is interleaved RGB."""
    ALIGNED_IF_CHANNELS: ClassVar[tuple[str, str]] = ("DAPI", "CD20")
    ALIGNED_RGB_SAMPLES: ClassVar[int] = 3
    ALIGNED_INTENSITIES: ClassVar[tuple[int, int, int]] = (10, 20, 30)
    """An aligned image's background, cytoplasm, and nucleus values at level 0."""
    ALIGNED_LEVEL_STAMP: ClassVar[int] = 50
    """The offset each stored aligned level adds per level, above every value level 0 holds."""
    GENE_CATEGORY: ClassVar[str] = "predesigned_gene"
    FEATURES: ClassVar[dict[str, str]] = {
        "Vim": GENE_CATEGORY,
        "Epcam": GENE_CATEGORY,
        "Actb": GENE_CATEGORY,
        "Ptprc": GENE_CATEGORY,
        "Cd3e": GENE_CATEGORY,
        "Krt20": GENE_CATEGORY,
        "UnassignedCodeword_0007": "unassigned_codeword",
        "NegControlProbe_00042": "negative_control_probe",
        "NegControlCodeword_0500": "negative_control_codeword",
    }
    """The panel's features out of sorted order, each mapped to its codeword category."""
    PROTEINS: ClassVar[tuple[str, str]] = ("CD45", "PanCK")
    """The protein features :attr:`~.XeniumConfig.protein` appends to the feature matrix."""
    PROTEIN_SCALING_FACTOR: ClassVar[float] = 1000.0
    """The fixed-point factor the feature matrix stores the protein counts multiplied by."""
    TRANSCRIPT_SPOTS: ClassVar[tuple[tuple[float, float], ...]] = (
        (0.5, 0.5),
        (0.25, 0.25),
        (0.25, 0.75),
        (0.875, 0.5),
    )
    """Where each cell's transcripts sit, as ``(y, x)`` fractions of its rectangle."""
    UNASSIGNED_TRANSCRIPTS: ClassVar[int] = 3
    """Transcripts written outside every cell."""
    XENIUM_TREE_FILES: ClassVar[tuple[str, ...]] = (
        XeniumCONST.XENIUM_SPECS,
        XeniumCONST.CELLS_TABLE_SPEC,
        XeniumCONST.CELLS_SUMMARY_SPEC,
        XeniumCONST.CELLS_SEGMENTATION_SPEC,
        XeniumCONST.CELLS_BOUNDARIES_SPEC,
        XeniumCONST.NUCLEUS_BOUNDARIES_SPEC,
        XeniumCONST.TRANSCRIPTS_SPEC,
    )

    CATEGORY_FEATURE_TYPES: ClassVar[dict[str, str]] = {
        GENE_CATEGORY: "Gene Expression",
        "unassigned_codeword": "Unassigned Codeword",
        "negative_control_probe": "Negative Control Probe",
        "negative_control_codeword": "Negative Control Codeword",
    }
    # the columns, each summing one feature type; total_counts sums them all
    COUNT_COLUMNS: ClassVar[dict[str, str]] = {
        "transcript_counts": "Gene Expression",
        "control_probe_counts": "Negative Control Probe",
        "genomic_control_counts": "Genomic Control",
        "control_codeword_counts": "Negative Control Codeword",
        "unassigned_codeword_counts": "Unassigned Codeword",
        "deprecated_codeword_counts": "Deprecated Codeword",
    }
    # the cell row of each nucleus polygon, row p painted p + 1 in the nucleus mask
    NUCLEUS_POLYGON_CELLS: str = "polygon_sets/0/cell_index"


class XeniumFocus:
    """Class to hold the focus image data for testing."""

    CHANNELS: ClassVar[tuple[str, ...]] = (
        "DAPI",
        "ATP1A1/CD45/E-Cadherin",
        "18S",
        "AlphaSMA/Vimentin",
    )
    """The focus image's channel names in order; a one-channel image holds the first."""
    XOA4_MAJOR: ClassVar[int] = 4
    """The first stamped XOA major given focus files named by channel index and name."""
    TILE: ClassVar[int] = 256
    LEVELS: ClassVar[int] = 3
    """The pyramid levels the focus image stores, level 0 included."""
    INTENSITIES: ClassVar[tuple[int, int, int]] = (100, 1000, 3000)
    """The focus image's background, cytoplasm, and nucleus values at level 0."""
    LEVEL_STAMP: ClassVar[int] = 10000
    """The offset each stored level adds per level, above every value level 0 holds."""
    CHANNELS_XML: ClassVar[str] = (
        '<Channel ID="Channel:{index}" Name={name} SamplesPerPixel="1"/>'
    )
    PLANES: ClassVar[str] = (
        '<TiffData FirstZ="0" FirstT="0" FirstC="{index}" PlaneCount="1">'
        "<UUID FileName={name}>{uuid}</UUID></TiffData>"
    )
    SCHEMA: ClassVar[str] = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
    PIXELS: ClassVar[str] = (
        f'<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
        f'SizeX="{XeniumData.IMAGE_SHAPE[1]}" SizeY="{XeniumData.IMAGE_SHAPE[0]}" SizeZ="1" '
        'SizeC="{size_c}" SizeT="1">{channels}{planes}</Pixels>'
    )
    """The ``Pixels`` element every focus file shares, ``size_c`` channels linked by UUID."""
    XML: ClassVar[str] = (
        f'<?xml version="1.0" encoding="UTF-8"?><OME xmlns="{SCHEMA}" '
        'UUID="{uuid}"><Image ID="Image:0">{pixels}</Image></OME>'
    )
    """One focus file's OME XML, which differs from the others only in its own ``uuid``."""


class AxesTestData:
    """Class to generate synthetic axes data for testing."""

    AXES2D: ClassVar[list[dict]] = [
        {"name": "c", "type": "channel"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]

    AXES3D: ClassVar[list[dict]] = [
        {"name": "c", "type": "channel"},
        {"name": "z", "type": "space", "unit": "micrometer"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]


# fmt: off
class AstroPathTestData:
    """Class to generate synthetic AstroPath data for testing."""

    MERGECONFIG: ClassVar[pd.DataFrame] = pd.DataFrame(

        [
            ["16", "10", "1", "1", "DAPI", "DNA", "Nucleus", "NA", "NA", "0", "0", "0", "NA", "0000FF"],
            ["16", "10", "1", "2", "520", "PDL1", "EntireCell", "Expression", "540,570,620,690", "1", "0", "2", "NA", "7BC043"],
            ["16", "10", "1", "3", "540", "FoxP3", "Nucleus", "Lineage", "570", "1", "1", "1", "NA", "F4E76F"],
            ["16", "10", "1", "4", "570", "CD8", "Membrane", "Lineage", "540", "1", "1", "1", "Immune", "EE4035"],
            ["16", "10", "1", "5", "620", "Tumor", "EntireCell", "Lineage", "NA", "3", "3", "1", "Tumor", "F37736"],
            ["16", "10", "1", "6", "650", "PD1", "Membrane", "Expression", "540,570", "1", "0", "1", "NA", "5EC1F5"],
            ["16", "10", "1", "7", "690", "CD163", "Membrane", "Lineage", "NA", "2", "2", "1", "NA", "B361B4"],
            ["16", "10", "1", "8", "780", "ATPase/CD44/CD45", "Membrane", "Lineage", "NA", "1", "4", "1", "membrane", "FFFFFF"],
            ["16", "10", "1", "9", "AF", "NA", "Nucleus", "NA", "NA", "0", "0", "0", "NA", "000000"]
        ],
        columns=[
            "Project", "Cohort", "BatchID", "layer", "Opal", "Target", "Compartment", "TargetType", "CoexpressionStatus", "SegmentationStatus", "SegmentationHierarchy", "NumberofSegmentations", "ImageQA", "Colors"
        ]
    )

    ANNOTATIONS: ClassVar[pd.DataFrame] = pd.DataFrame(
        [
            ["0", "1", "tissue", "FFFF00", "1", "poly"],
            ["0", "2", "disease", "00FF00", "1", "poly"],
            ["0", "3", "artifact", "FF0000", "0", "poly"],
        ],
        columns=["sampleid", "layer", "name", "color", "visible", "poly"],
    )

    FIELDS: ClassVar[pd.DataFrame] = pd.DataFrame(
        [
            ["1", "1000", "2000", "500", "400", "1250", "2200", "1638673174", "test_[1250,2200].im3", "10000", "20000", "1", "1500", "2400", "0.145", "0.001", "0.123", "1250", "1750", "2200", "2600", "1", "1"],
            ["2", "1500", "2000", "500", "400", "1750", "2200", "1638673214", "test_[1750,2200].im3", "11000", "20000", "1", "2000", "2400", "0.146", "0.001", "0.125", "1750", "2250", "2200", "2600", "2", "1"],
        ],
        columns=[
            "n", "x", "y", "w", "h", "cx", "cy", "t", "file", "ix", "iy", "gc", "px", "py", "cov_x_x", "cov_x_y", "cov_y_y", "mx1", "mx2", "my1", "my2", "gx", "gy"
        ]
    )

    REGIONS: ClassVar[pd.DataFrame] = pd.DataFrame(
        [
            ["101", "0", "1", "1", "0", "Polygon", "4", "POLYGON ((1000 1000,2000 1000,2000 2000,1000 2000,1000 1000))"],
            ["102", "0", "1", "2", "0", "Polygon", "4", "POLYGON ((2000 1000,3000 1000,3000 2000,2000 2000,2000 1000))"]
        ],
        columns=[
            "regionid", "sampleid", "layer", "rid", "isNeg", "type", "nvert", "poly"
        ]
    )

    CELLS: ClassVar[pa.Table] = pa.table(
        {
            "cellid": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
            "sampleid": pa.array([1, 1, 1, 1, 1], type=pa.int64()),
            "hpfid": pa.array([100, 100, 100, 200, 200], type=pa.int64()),
            "px": pa.array(
                [1250.5, 1350.7, 1450.2, 1750.1, 1850.3], type=pa.float64()
            ),
            "py": pa.array(
                [2200.4, 2300.8, 2400.1, 2200.5, 2300.2], type=pa.float64()
            ),
            "centirecell520": pa.array([1, 0, 1, 0, 1], type=pa.float64()),
            "cnucleus540": pa.array([0, 1, 0, 1, 0], type=pa.float64()),
            "cmembrane570": pa.array([1, 1, 0, 0, 1], type=pa.float64()),
            "centirecell620": pa.array([0, 1, 1, 0, 0], type=pa.float64()),
            "cmembrane650": pa.array([1, 0, 1, 0, 1], type=pa.float64()),
            "cmembrane690": pa.array([0, 1, 0, 1, 0], type=pa.float64()),
            "cmembrane780": pa.array([1, 0, 0, 1, 0], type=pa.float64()),
            "ptype": pa.array([1, 1, 2, 1, 2], type=pa.int64()),
            "exprPhenotype": pa.array([10, 11, 12, 10, 11], type=pa.int64()),
            "tdist": pa.array([5.1, 4.2, 6.3, 3.4, 7.5], type=pa.float64()),
            "region": pa.array(
                ["region_1", "region_1", "region_2", "region_1", "region_2"],
                type=pa.string(),
            ),
        }
    )
    #
    BOUNDARIES: ClassVar[pa.Table] = pa.table(
        {
            "cellid": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
            "hpfid": pa.array([100, 100, 100, 200, 200], type=pa.int64()),
            "geom": pa.array(
                [
                    "POLYGON ((1000 1000, 1100 1000, 1100 1100, 1000 1100, 1000 1000))",
                    "POLYGON ((1200 1000, 1300 1000, 1300 1100, 1200 1100, 1200 1000))",
                    "POLYGON ((1400 1000, 1500 1000, 1500 1100, 1400 1100, 1400 1000))",
                    "POLYGON ((1700 2000, 1800 2000, 1800 2100, 1700 2100, 1700 2000))",
                    "POLYGON ((1900 2000, 2000 2000, 2000 2100, 1900 2100, 1900 2000))",
                ],
                type=pa.string(),
            ),
        }
    )
    #
    NUCLEUS_BOUNDARIES: ClassVar[pa.Table] = pa.table(
        {
            "cellid": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
            "hpfid": pa.array([100, 100, 100, 200, 200], type=pa.int64()),
            "geom": pa.array(
                [
                    "POLYGON ((1010 1010, 1090 1010, 1090 1090, 1010 1090, 1010 1010))",
                    "POLYGON ((1210 1010, 1290 1010, 1290 1090, 1210 1090, 1210 1010))",
                    "POLYGON ((1410 1010, 1490 1010, 1490 1090, 1410 1090, 1410 1010))",
                    "POLYGON ((1710 2010, 1790 2010, 1790 2090, 1710 2090, 1710 2010))",
                    "POLYGON ((1910 2010, 1990 2010, 1990 2090, 1910 2090, 1910 2010))",
                ],
                type=pa.string(),
            ),
        }
    )
# fmt: on


class InFormData:
    """Class to hold metadata for generating InForm data for testing."""

    INFORM_BASE_CELL_COLUMNS: ClassVar[list[str]] = [
        "CellID",
        "SlideID",
        "fx",
        "fy",
        "CellNum",
        "Phenotype",
        "CellXPos",
        "CellYPos",
        "EntireCellArea",
        "ExprPhenotype",
    ]
    INFORM_EXPRESSION_COLUMNS: ClassVar[list[str]] = [
        "MeanNucleusXXX",
        "MeanMembraneXXX",
        "MeanEntireCellXXX",
        "MeanCytoplasmXXX",
        "TotalNucleusXXX",
        "TotalMembraneXXX",
        "TotalEntireCellXXX",
        "TotalCytoplasmXXX",
    ]
    INFORM_OPALS: ClassVar[list[str]] = [
        "DAPI",
        "480",
        "520",
        "540",
        "570",
        "620",
        "650",
        "690",
        "780",
    ]


class SyntheticTestData:
    """Class to generate synthetic data for testing."""

    POLYGONS: ClassVar[list[dict]] = [
        {
            "sampleid": "S1",
            "cell_id": "S1_cell_1",
            "phenotype": "CD8",
            "immune": True,
            "region": "tumor",
            "geometry": Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
        },
        {
            "sampleid": "S1",
            "cell_id": "S1_cell_2",
            "phenotype": "Treg",
            "immune": True,
            "region": "tumor",
            "geometry": Polygon([(1.5, 0), (2.5, 0), (2.5, 1), (1.5, 1)]),
        },
        {
            "sampleid": "S1",
            "cell_id": "S1_cell_3",
            "phenotype": "Tumor",
            "immune": False,
            "region": "stroma",
            "geometry": Polygon([(3, 0), (4, 0), (4, 1), (3, 1)]),
        },
        {
            "sampleid": "test",
            "cell_id": "S2_cell_1",
            "phenotype": "CD8",
            "immune": True,
            "region": "tumor",
            "geometry": Polygon([(0, 2), (1, 2), (1, 3), (0, 3)]),
        },
        {
            "sampleid": "test",
            "cell_id": "S2_cell_2",
            "phenotype": "Macrophage",
            "immune": True,
            "region": "stroma",
            "geometry": Polygon([(1.5, 2), (2.5, 2), (2.5, 3), (1.5, 3)]),
        },
        {
            "sampleid": "test",
            "cell_id": "S2_cell_3",
            "phenotype": "Tumor",
            "immune": False,
            "region": "tumor",
            "geometry": Polygon([(3, 2), (4, 2), (4, 3), (3, 3)]),
        },
    ]


class SpatialFrameTestData:
    """Literal rows the spatial frame fixtures share: six cells, their ids and columns."""

    CELL_IDS: ClassVar[list[str]] = [f"test_cell_{i}" for i in range(1, 7)]
    """The cell ids as the GeoDataFrame's index and the dask frame's ``cell_id`` column."""

    COLUMNS: ClassVar[dict[str, list | np.ndarray | pd.Categorical]] = {
        "score": [0.1, 0.5, 0.9, 0.3, 0.7, 0.2],
        "phenotype": ["CD8", "Tumor", "CD8", "Treg", "Tumor", "CD8"],
        "immune": [True, False, True, True, False, True],
        "count": np.array([1, 2, 3, 4, 5, 6], dtype="int32"),
        "cluster": pd.Categorical(
            ["b", "a", "c", "b", "a", "c"], categories=["c", "b", "d", "a"]
        ),
    }
    """Literal columns both frame fixtures carry, so expected values are shared.

    ``cluster`` is categorical with the unused category ``d``; its category order differs
    from both its value order and its first-seen order.
    """


class TransformsTestData:
    """Class to generate synthetic OME-ZARR metadata for testing transforms."""

    AFFINE: ClassVar[dict] = {
        "type": "affine",
        "affine": [
            [1.5, 0.0, 10.0],
            [0.0, 1.5, 10.0],
        ],
        "input": "intrinsic",
        "output": "global",
    }

    DISPLACEMENTS: ClassVar[dict] = {
        "coordinateSystems": [
            {
                "name": "global",
                "axes": [
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                    {"name": "d", "type": "displacement"},
                ],
            }
        ],
        "coordinateTransformations": [
            {
                "type": "sequence",
                "output": "global",
                "transformations": [
                    {
                        "type": "scale",
                        "scale": [4.0, 4.0],
                    },
                    {
                        "type": "translation",
                        "translation": [1.5, 1.5],
                    },
                ],
            }
        ],
    }

    BIJECTION: ClassVar[dict] = {
        "type": "bijection",
        "forward": {
            "type": "sequence",
            "transformations": [
                {
                    "type": "displacements",
                    "path": "displacements",
                    "input": "intrinsic",
                    "output": "deformed",
                },
                {
                    "type": "affine",
                    "affine": [
                        [1.5, 0.0, 10.0],
                        [0.0, 1.5, 10.0],
                    ],
                    "input": "deformed",
                    "output": "global",
                },
            ],
        },
        "inverse": {
            "type": "sequence",
            "transformations": [
                {
                    "type": "affine",
                    "affine": [
                        [1.5, 0.0, 10.0],
                        [0.0, 1.5, 10.0],
                    ],
                    "input": "global",
                    "output": "deformed",
                },
                {
                    "type": "displacements",
                    "path": "displacements",
                    "input": "deformed",
                    "output": "intrinsic",
                },
            ],
        },
    }
