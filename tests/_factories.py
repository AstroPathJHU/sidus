"""Configurable factories for generating deterministic test data.

This module provides dataclass configurations and factory functions for
creating test data with controlled variations (shapes, channels, scales,
sample sizes, etc.). All random generation uses a fixed seed for
reproducibility.
"""

from dataclasses import dataclass, field
from pathlib import Path

import dask.array as da
import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from multiscale_spatial_image import to_multiscale
from shapely.geometry import Polygon
from spatial_image import to_spatial_image
from spatialdata.transformations import (
    Affine,
    BaseTransformation,
    Identity,
    Sequence,
)
from spatialdata.transformations._utils import _set_transformations
from xarray import DataArray, DataTree

from sidus.shared._spatialdata_patch import Bijection, Displacements

from ._data import AstroPathTestData, TransformsTestData

# ============================================================================
# Constants
# ============================================================================

DEFAULT_SHAPE: tuple[int, int] = (512, 512)
CHANNEL_VARIATIONS: list[int] = [1, 3, 4]
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_CELL_COUNT: int = 5
LARGE_CELL_COUNT: int = 5000
DEFAULT_FIELD_COUNT: int = 2
LARGE_FIELD_COUNT: int = 10
DEFAULT_REGION_COUNT: int = 2
LARGE_REGION_COUNT: int = 5
MULTISCALE_FACTORS: list[int] = [2, 2]
DEFAULT_REGIONS: list[str] = ["tumor", "stroma"]


# ============================================================================
# Dataclass Configurations
# ============================================================================


@dataclass
class ImageConfig:
    """Configuration for generating synthetic spatial images.

    Attributes:
        shape: Spatial dimensions (height, width) for 2D, or (height, width)
            for 3D with z dimension added separately. Defaults to (512, 512).
        n_channels: Number of channels. Defaults to 3.
        ndim: Number of dimensions. 3 means 2D image + channel, 4 means 3D
            image + channel. Defaults to 3.
        multiscale: If True, return DataTree with multiscale levels.
            If False, return single DataArray. Defaults to False.
        scale: Physical scale for spatial dimensions. Defaults to None.
        dims: Dimension names. If None, defaults based on ndim. Defaults to
            None.
        channel_names: Names for channels. If None, generates generic names.
            Defaults to None.
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    shape: tuple[int, int] = DEFAULT_SHAPE
    n_channels: int = 3
    ndim: int = 3
    multiscale: bool = False
    scale: float | None = None
    dims: list[str] | None = None
    channel_names: list[str] | None = None
    transpose: bool = False
    seed: int = DEFAULT_RANDOM_SEED
    transform: dict | None = field(default_factory=dict)
    #
    image_data: np.ndarray | None = None

    def __post_init__(self):
        if not self.transform and self.transform is not None:
            self.transform = {"global": Identity()}


@dataclass
class AstroPathConfig:
    """Configuration for generating synthetic AstroPath test data.

    Attributes:
        cell_count: Number of cells to generate. Defaults to 5.
        field_count: Number of fields (HPFs) to generate. Defaults to 2.
        region_count: Number of regions to generate. Defaults to 2.
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    sampleid: str = "1"
    cell_count: int = DEFAULT_CELL_COUNT
    field_count: int = DEFAULT_FIELD_COUNT
    region_count: int = DEFAULT_REGION_COUNT
    unique_regions: list[str] = field(default_factory=lambda: DEFAULT_REGIONS)
    seed: int = DEFAULT_RANDOM_SEED
    width: int = 1000
    height: int = 1000


@dataclass
class PolygonConfig:
    """Configuration for generating synthetic polygon geometries.

    Attributes:
        count: Number of polygons to generate. Defaults to 6.
        seed: Random seed for reproducible data generation. Defaults to 42.
        sampleid: Sample ID to assign to all polygons. Defaults to "test".
        phenotypes: List of phenotype labels to cycle through. If None, uses
            defaults. Defaults to None.
        regions: List of region labels to cycle through. If None, uses
            defaults. Defaults to None.
    """

    count: int = 6
    seed: int = DEFAULT_RANDOM_SEED
    sampleid: str = "test"
    phenotypes: list[str] | None = None
    regions: list[str] | None = None


@dataclass
class TransformConfig:
    """Configuration for generating synthetic coordinate transforms.

    Attributes:
        transform_type: Type of transform ("translation", "affine",
            "displacement"). Defaults to "affine".
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    transform_type: str = "affine"
    seed: int = DEFAULT_RANDOM_SEED
    name: str = "global"


@dataclass
class OMETransformConfig:
    """Configuration for generating synthetic coordinate transforms.

    Attributes:
        transform_type: Type of transform ("displacement", "affine",
            "bijection"). Defaults to "affine".
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    transform_type: str = "affine"
    seed: int = DEFAULT_RANDOM_SEED


# ============================================================================
# Factory Functions
# ============================================================================


def create_axes(
    ndim: int = 3, dim_names: list[str] | None = None
) -> list[dict]:
    """Create OME-ZARR axis metadata.

    Args:
        ndim: Number of dimensions (3 for 2D spatial + channel, 4 for 3D
            spatial + channel). Defaults to 3.
        dim_names: Custom dimension names. If None, defaults based on ndim.
            Defaults to None.

    Returns:
        List of axis metadata dictionaries following OME-ZARR format.
    """
    if dim_names is None:
        dim_names = ["c", "y", "x"] if ndim == 3 else ["c", "z", "y", "x"]

    axes = []
    for name in dim_names:
        if name == "c":
            axes.append({"name": name, "type": "channel"})
        else:
            axes.append({"name": name, "type": "space", "unit": "micrometer"})

    return axes


def _get_config_dims(config: ImageConfig) -> list[str]:
    if config.ndim == 3:
        if config.transpose:
            return ["y", "x", "c"]
        return ["c", "y", "x"]
    if config.transpose:
        return ["z", "y", "x", "c"]
    return ["c", "z", "y", "x"]


def create_image(config: ImageConfig) -> DataArray | DataTree:
    """Create a synthetic spatial image as DataArray or multiscale DataTree.

    Args:
        config: Configuration specifying shape, channels, dimensions,
            multiscale, etc.

    Returns:
        Single-scale DataArray if config.multiscale=False, else multiscale
        DataTree.
    """
    rng = np.random.default_rng(seed=config.seed)

    # Determine dimension names
    if config.dims is None:
        config.dims = _get_config_dims(config)

    # Determine channel names
    if config.channel_names is None:
        config.channel_names = [
            str(f"Channel_{i}") for i in range(config.n_channels)
        ]

    # Build shape
    if config.ndim == 3:
        # 2D spatial + channel
        shape = (config.n_channels, config.shape[0], config.shape[1])
    else:
        # 3D spatial + channel (add z dimension)
        shape = (config.n_channels, 64, config.shape[0], config.shape[1])
    # Generate random image data
    if config.image_data is None:
        image_data = rng.random(shape)
    else:
        image_data = config.image_data
    #
    if config.transpose:
        image_data = np.moveaxis(image_data, 0, -1)
    image_data = da.from_array(image_data.astype(np.float64), chunks="auto")
    # Create spatial image
    image = to_spatial_image(
        image_data,
        dims=config.dims,
        scale=config.scale,
        c_coords=config.channel_names,
    )
    if config.multiscale:
        image = to_multiscale(image, scale_factors=MULTISCALE_FACTORS)
    #
    if config.transform is not None and not config.transpose:
        _set_transformations(image, config.transform)
    #
    return image


def create_transforms(config: TransformConfig) -> dict[str, BaseTransformation]:
    """Create synthetic coordinate transform based on configuration.

    Args:
        config: Configuration specifying transform type and seed.

    Returns:
        Coordinate transformation object following spatialdata format.
    """
    if config.transform_type == "translation":
        m = np.array(
            [
                [1.0, 0.0, 10.0],
                [0.0, 1.0, 20.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return {
            config.name: Affine(
                m, input_axes=("y", "x"), output_axes=("y", "x")
            )
        }
    if config.transform_type == "affine":
        m = np.array(
            [
                [0.5, 0.2, 10.0],
                [-0.1, 0.8, 20.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return {
            config.name: Affine(
                m, input_axes=("y", "x"), output_axes=("y", "x")
            )
        }
    if config.transform_type == "displacement":
        image = create_image(
            ImageConfig(
                n_channels=2, seed=config.seed, transform={"global": Identity()}
            )
        )
        return {config.name: Displacements(displacements=image)}
    if config.transform_type == "bijection":
        image_fwd = create_image(
            ImageConfig(
                n_channels=2, seed=config.seed, transform={"global": Identity()}
            )
        )
        image_inv = create_image(
            ImageConfig(
                n_channels=2,
                seed=config.seed + 1,
                transform={"global": Identity()},
            )
        )
        input_axes = ("y", "x")
        output_axes = ("y", "x")
        forward = Sequence(
            [
                image_fwd,
                Affine(
                    np.array(
                        [
                            [1.0, 0.0, 5.0],
                            [0.0, 1.0, -5.0],
                            [0.0, 0.0, 1.0],
                        ]
                    ),
                    input_axes=input_axes,
                    output_axes=output_axes,
                ),
            ]
        )
        inverse = Sequence(
            [
                Affine(
                    np.array(
                        [
                            [1.0, 0.0, -5.0],
                            [0.0, 1.0, 5.0],
                            [0.0, 0.0, 1.0],
                        ]
                    ),
                    input_axes=input_axes,
                    output_axes=output_axes,
                ),
                image_inv,
            ]
        )
        return {config.name: Bijection(forward=forward, inverse=inverse)}
    msg = f"Unknown transform type: {config.transform_type}"
    raise ValueError(msg)


def _create_cell_geoms(
    cell_ids: np.ndarray,
    field_ids: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    radius: float,
) -> list[str]:
    """Create synthetic cell boundary geometries as WKT polygons.

    Args:
        cell_ids: Array of cell IDs.
        field_ids: Array of field IDs.
        px: Array of x-coordinates for cell centers.
        py: Array of y-coordinates for cell centers.
        radius: Radius for creating square boundaries around cell centers.
    """
    cell_geoms = []
    for i, _ in enumerate(cell_ids):
        cx, cy = px[i], py[i]
        # Create a simple square boundary
        geom_wkt = (
            f"POLYGON (({cx - radius} {cy - radius}, "
            f"{cx + radius} {cy - radius}, "
            f"{cx + radius} {cy + radius}, "
            f"{cx - radius} {cy + radius}, "
            f"{cx - radius} {cy - radius}))"
        )
        cell_geoms.append(geom_wkt)

    return pa.table(
        {
            "cellid": pa.array(cell_ids, type=pa.int64()),
            "hpfid": pa.array(field_ids, type=pa.int64()),
            "geom": pa.array(cell_geoms, type=pa.string()),
        }
    )


MARKERS = [
    "centirecell520",
    "cnucleus540",
    "cmembrane570",
    "centirecell620",
    "cmembrane650",
    "cmembrane690",
    "cmembrane780",
]


def create_astropath_hpf(config: AstroPathConfig, field_id: int = 100) -> tuple:
    """Create synthetic AstroPath HPF data (cells, boundaries, regions).

    Args:
        config: Configuration specifying cell count, field count, region count,
            and seed.
        field_id: ID to assign to the generated field. Defaults to 100.
    """
    rng = np.random.default_rng(seed=config.seed)

    # Generate cells
    cell_ids = np.arange(1, config.cell_count + 1, dtype=np.int64)
    # make cell_id unique across fields by offsetting with field_id
    cell_ids = cell_ids + (field_id * 1000)
    sample_ids = np.ones(config.cell_count, dtype=np.int64)
    field_ids = [field_id] * config.cell_count
    # n is cell ids, w and h are field size
    # px and py are field corners (UL) in global coordinates
    # should be offset by w and h
    px = config.width * (field_id - 1)
    py = config.height * (field_id - 1)
    # mx1, mx2, my1, my2 are field overlap centers, should be
    # (px+w/2,px+w/2+w, py+h/2,py+h/2+h) noqa: ERA001
    # file is the file name "sampleid_[mx1, my1].im3"
    fields = pa.table(
        {
            "n": pa.array(cell_ids, type=pa.int64()),
            "w": pa.array([config.width] * config.cell_count, type=pa.int64()),
            "h": pa.array([config.height] * config.cell_count, type=pa.int64()),
            "px": pa.array([px] * config.cell_count, type=pa.float64()),
            "py": pa.array([py] * config.cell_count, type=pa.float64()),
            "mx1": pa.array(
                [px + config.width / 2] * config.cell_count, type=pa.float64()
            ),
            "my1": pa.array(
                [py + config.height / 2] * config.cell_count, type=pa.float64()
            ),
            "mx2": pa.array(
                [px + config.width / 2 + config.width] * config.cell_count,
                type=pa.float64(),
            ),
            "my2": pa.array(
                [py + config.height / 2 + config.height] * config.cell_count,
                type=pa.float64(),
            ),
            "file": pa.array(
                [f"{config.sampleid}_{px}_{py}.im3"] * config.cell_count,
                type=pa.string(),
            ),
        }
    )
    # x and y are cell centers in global coordinates
    # (field x+rand, field y+rand)
    px = px + rng.uniform(0, config.width, size=config.cell_count)
    py = py + rng.uniform(0, config.height, size=config.cell_count)
    #
    regions = np.array(
        [
            f"region_{(i % len(config.unique_regions)) + 1}"
            for i in range(config.cell_count)
        ],
        dtype="object",
    )
    #
    cells = pa.table(
        {
            "cellid": pa.array(cell_ids, type=pa.int64()),
            "sampleid": pa.array(sample_ids, type=pa.int64()),
            "hpfid": pa.array(field_ids, type=pa.int64()),
            "px": pa.array(px, type=pa.float64()),
            "py": pa.array(py, type=pa.float64()),
            "ptype": pa.array(
                rng.integers(1, 3, size=config.cell_count, dtype=np.int64),
                type=pa.int64(),
            ),
            "exprPhenotype": pa.array(
                rng.choice([0, 4, 64, 68], size=config.cell_count),
                type=pa.int64(),
            ),
            "tdist": pa.array(
                rng.uniform(3, 8, size=config.cell_count), type=pa.float64()
            ),
            "region": pa.array(regions, type=pa.string()),
            **{
                marker: pa.array(
                    rng.binomial(1, 0.6, size=config.cell_count),
                    size=config.cell_count,
                    type=pa.float64(),
                )
                for marker in MARKERS
            },
        }
    )
    #
    boundaries = _create_cell_geoms(cell_ids, field_ids, px, py, radius=50)
    nucleus_boundaries = _create_cell_geoms(
        cell_ids, field_ids, px, py, radius=25
    )
    #
    return cells, boundaries, nucleus_boundaries, fields


# fmt: off
def create_astropath_data(config: AstroPathConfig) -> dict:
    """Create AstroPath test data (cells, boundaries, regions, fields).

    Args:
        config: Configuration specifying cell count, field count, region count,
            and seed.

    Returns:
        Dictionary with keys "cells", "boundaries", "nucleus_boundaries",
        "fields", "regions" containing PyArrow Tables or GeoDataFrames.
    """
    cells, boundaries, nucleus_boundaries, fields = [], [], [], []
    for field_id in range(100, 100 + config.field_count):
        c, b, n, f = create_astropath_hpf(config, field_id=field_id)
        cells.append(c)
        boundaries.append(b)
        nucleus_boundaries.append(n)
        fields.append(f)
    #
    cells = pa.concat_tables(cells)
    boundaries = pa.concat_tables(boundaries)
    nucleus_boundaries = pa.concat_tables(nucleus_boundaries)
    fields = pa.concat_tables(fields)
    # Generate regions
    region_ids = np.arange(1, config.region_count + 1, dtype=np.int64)
    region_geoms = []
    #
    for i in range(config.region_count):
        x_offset = i * 1000
        geom_wkt = (
            f"POLYGON (({1000 + x_offset} 1000, {2000 + x_offset} 1000, "
            f"{2000 + x_offset} 2000, {1000 + x_offset} 2000, "
            f"{1000 + x_offset} 1000))"
        )
        region_geoms.append(geom_wkt)
    #
    layers = np.array(
        [
            (i % len(config.unique_regions)) + 1
            for i in range(config.region_count)
        ],
        dtype=np.int64,
    )
    names = np.array(
        [
            config.unique_regions[i % len(config.unique_regions)]
            for i in range(config.region_count)
        ],
        dtype=np.bytes_,
    )

    regions = pa.table(
        {
            "regionid": pa.array(
                np.arange(101, 101 + config.region_count), type=pa.int64()
            ),
            "sampleid": pa.array([0] * config.region_count, type=pa.int64()),
            "layer": pa.array(layers, type=pa.int64()),
            "rid": pa.array(region_ids, type=pa.int64()),
            "isNeg": pa.array([0] * config.region_count, type=pa.int64()),
            "type": pa.array(
                ["Polygon"] * config.region_count, type=pa.string()
            ),
            "nvert": pa.array([4] * config.region_count, type=pa.int64()),
            "poly": pa.array(region_geoms, type=pa.string()),
        }
    )
    # has columns: sampleid, layer, name (unique layer gets its own name),
    # color is (hex); visible is either (0/1); and poly is ("poly")
    annotations = pa.table(
        {
            "sampleid": pa.array([0] * config.region_count, type=pa.int64()),
            "layer": pa.array(layers, type=pa.int64()),
            "name": pa.array(names, type=pa.string()),
            "color": pa.array(
                ["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF"][
                    : config.region_count
                ],
                type=pa.string(),
            ),
            "visible": pa.array([1] * config.region_count, type=pa.int64()),
            "poly": pa.array(region_geoms, type=pa.string()),
        }
    )

    return {
        "cells": cells,
        "boundaries": boundaries,
        "nucleus_boundaries": nucleus_boundaries,
        "fields": fields,
        "regions": regions,
        "annotations": annotations,
    }


def create_polygons(
    config: PolygonConfig, offset: float = 0.0
) -> gpd.GeoDataFrame:
    """Create synthetic polygon geometries with cell metadata.

    Args:
        config: Configuration specifying count, seed, and metadata.
        offset: Offset for randomization.

    Returns:
        GeoDataFrame with geometry column and cell metadata columns.
    """
    rng = np.random.default_rng(seed=config.seed)

    if config.phenotypes is None:
        config.phenotypes = ["CD8", "Treg", "Tumor", "Macrophage"]

    if config.regions is None:
        config.regions = ["tumor", "stroma"]
    #
    rng_config = (1 / len(config.sampleid)) + offset
    #
    records = []
    for i in range(config.count):
        # Generate random coordinates for polygon corners
        x_base = i % 5
        y_base = i // 5
        x_offset = x_base + rng.uniform(rng_config, 2 * rng_config)
        y_offset = y_base + rng.uniform(rng_config, 2 * rng_config)

        # Create a simple square polygon
        coords = [
            (x_offset, y_offset),
            (x_offset + 1, y_offset),
            (x_offset + 1, y_offset + 1),
            (x_offset, y_offset + 1),
        ]
        geom = Polygon(coords)

        phenotype = config.phenotypes[i % len(config.phenotypes)]
        region = config.regions[i % len(config.regions)]

        records.append(
            {
                "sampleid": config.sampleid,
                "cell_id": f"{config.sampleid}_cell_{i + 1}",
                "phenotype": phenotype,
                "immune": phenotype != "Tumor",
                "region": region,
                "geometry": geom,
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry").set_index("cell_id")
    gdf.index.name = "cell_id"
    gdf.attrs = {"transform": {"global": Identity()}}
    return gdf


def create_ome_transforms(config: OMETransformConfig) -> dict:
    """Create synthetic coordinate transform metadata.

    Args:
        config: Configuration specifying transform type and seed.

    Returns:
        Dictionary with transform metadata following OME-ZARR format.
    """
    if config.transform_type == "affine":
        return TransformsTestData.AFFINE

    if config.transform_type == "displacement":
        return TransformsTestData.DISPLACEMENTS

    if config.transform_type == "bijection":
        return TransformsTestData.BIJECTION

    msg = f"Unknown transform type: {config.transform_type}"
    raise ValueError(msg)


# ============================================================================
# Materialization Helpers
# ============================================================================


def materialize_mergeconfig_file(data_path):
    """A mergeconfig file for testing."""
    mergeconfig = AstroPathTestData.MERGECONFIG
    #
    batch_path = data_path / "Batch" / "MergeConfig_01.csv"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    mergeconfig.to_csv(batch_path, index=False)


def materialize_astropath_to_disk(
    astropath_data: dict,
    tmp_path: Path,
    sampleid: str = "test_sample",
    *,
    cells=False,
    dbload=False,
    batchid=True,
    mergeconfig=True,
) -> Path:
    """Materialize AstroPath data to disk with realistic directory structure.

    Args:
        astropath_data: Dictionary from create_astropath_data() with keys
            "cells", "boundaries", "nucleus_boundaries", "fields", "regions".
        tmp_path: Temporary path for creating sample data.
        sampleid: Sample ID for file naming. Defaults to "test_sample".
        cells: Whether to save cells and boundaries as parquet files.
            Defaults to False.
        dbload: Whether to save regions, fields, and annotations as CSV files
            in a dbload directory. Defaults to False.
        batchid: Whether to create im3/Scan3 structure with batchid.txt.
            Defaults to True.
        mergeconfig: Whether to create a Batch/MergeConfig_01.csv file. Defaults
            to True.

    Returns:
        Path to the created sample directory.
    """
    sample_root = Path(tmp_path) / sampleid
    sample_root.mkdir(parents=True, exist_ok=True)

    # Create dbload folder with CSV files
    dbload_root = sample_root / "dbload"
    dbload_root.mkdir(exist_ok=True)

    # Save regions (required)
    regions_df = astropath_data["regions"].to_pandas()
    regions_df.to_csv(dbload_root / f"{sampleid}_regions.csv", index=False)
    #
    if dbload:
        # Save fields
        fields_df = astropath_data["fields"].to_pandas()
        fields_df.to_csv(dbload_root / f"{sampleid}_fields.csv", index=False)

        # Save annotations
        annotations_df = astropath_data["annotations"].to_pandas()
        annotations_df.to_csv(
            dbload_root / f"{sampleid}_annotations.csv", index=False
        )

    if cells:
        # Save cells and boundaries as parquet
        cells_df = astropath_data["cells"]
        pq.write_table(cells_df, sample_root / "cells.parquet")

        boundaries_df = astropath_data["boundaries"]
        pq.write_table(boundaries_df, sample_root / "cells_boundaries.parquet")

        nucleus_boundaries_df = astropath_data["nucleus_boundaries"]
        pq.write_table(
            nucleus_boundaries_df, sample_root / "nuclei_boundaries.parquet"
        )

    if batchid:
        # Create im3/Scan3 structure with batchid
        scan = sample_root / "im3" / "Scan3"
        scan.mkdir(parents=True, exist_ok=True)
        (scan / "batchid.txt").write_text("1")

    if mergeconfig:
        # Batch MergeConfig
        materialize_mergeconfig_file(tmp_path)

    return sample_root
