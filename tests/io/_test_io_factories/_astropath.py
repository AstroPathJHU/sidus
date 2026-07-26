"""Test I/O factories for AstroPath data."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tests._data import ConfigSettings, InFormData
from tests._factories import materialize_mergeconfig_file


def _create_astropath_sample_tree(tmp_path: Path, sampleid: str) -> Path:
    """Create a fake AstroPath sample tree with default-matching files."""
    sample_path = tmp_path / sampleid

    sample_path.mkdir(parents=True)
    (sample_path / "image.zarr").mkdir()
    (sample_path / "cells.parquet").touch()
    (sample_path / "cells_boundaries.parquet").touch()
    #
    dbload = sample_path / "dbload"

    dbload.mkdir(parents=True)
    (dbload / f"{sampleid}_regions.csv").touch()
    (dbload / f"{sampleid}_annotations.csv").touch()
    (dbload / f"{sampleid}_fields.csv").touch()

    im3_scan = sample_path / "im3" / "Scan3"
    im3_scan.mkdir(parents=True)
    (im3_scan / "batchid.txt").write_text("1")

    batch_dir = tmp_path / "Batch"
    batch_dir.mkdir(parents=True)
    (batch_dir / "MergeConfig_01.csv").touch()

    return sample_path


def materialize_astropath_to_disk(
    astropath_data: dict[str, pa.Table],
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
        annotations_df.to_csv(dbload_root / f"{sampleid}_annotations.csv", index=False)

    if cells:
        # Save cells and boundaries as parquet
        cells_df = astropath_data["cells"]
        pq.write_table(cells_df, sample_root / "cells.parquet")

        boundaries_df = astropath_data["boundaries"]
        pq.write_table(boundaries_df, sample_root / "cells_boundaries.parquet")

        nucleus_boundaries_df = astropath_data["nucleus_boundaries"]
        pq.write_table(nucleus_boundaries_df, sample_root / "nuclei_boundaries.parquet")

    if batchid:
        # Create im3/Scan3 structure with batchid
        scan = sample_root / "im3" / "Scan3"
        scan.mkdir(parents=True, exist_ok=True)
        (scan / "batchid.txt").write_text("1")

    if mergeconfig:
        # Batch MergeConfig
        materialize_mergeconfig_file(tmp_path)

    return sample_root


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
    field_start: int = 100
    field_end: int = 100 + ConfigSettings.DEFAULT_FIELD_COUNT
    cell_count: int = ConfigSettings.DEFAULT_CELL_COUNT
    field_count: int = ConfigSettings.DEFAULT_FIELD_COUNT
    region_count: int = ConfigSettings.DEFAULT_REGION_COUNT
    unique_regions: list[str] = field(default_factory=lambda: ConfigSettings.DEFAULT_REGIONS)
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    width: int = 1000
    height: int = 1000
    area: int = (1000 * 1000) / 2
    ptype_range: tuple[int, int] = (1, 3)
    marker_expressions: tuple[str, ...] = (
        "centirecell520",
        "cnucleus540",
        "cmembrane570",
        "centirecell620",
        "cmembrane650",
        "cmembrane690",
        "cmembrane780",
    )
    exprphenotype_values: tuple[int, ...] = (0, 4, 64, 68)
    colors: tuple[str, ...] = ("#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF")


def _create_cell_geoms(
    cell_ids: np.ndarray, field_ids: np.ndarray, px: np.ndarray, py: np.ndarray, radius: float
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
            f"POLYGON (({cx - radius} {cy - radius}, {cx + radius} {cy - radius}, "
            f"{cx + radius} {cy + radius}, {cx - radius} {cy + radius}, "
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


def get_fields(
    config: AstroPathConfig, cell_ids: np.ndarray, px: np.ndarray, py: np.ndarray
) -> pa.Table:
    """Create synthetic fields table for AstroPath data."""
    px_lower = np.array([px] * config.cell_count).astype(np.float64)
    px_upper = np.array([px + config.width / 2] * config.cell_count).astype(np.float64)
    py_lower = np.array([py] * config.cell_count).astype(np.float64)
    py_upper = np.array([py + config.height / 2] * config.cell_count).astype(np.float64)
    #
    return pa.table(
        {
            "n": pa.array(cell_ids, type=pa.int64()),
            "w": pa.array([config.width] * config.cell_count, type=pa.int64()),
            "h": pa.array([config.height] * config.cell_count, type=pa.int64()),
            "px": pa.array(px_lower, type=pa.float64()),
            "py": pa.array(py_lower, type=pa.float64()),
            "mx1": pa.array(px_upper, type=pa.float64()),
            "my1": pa.array(py_upper, type=pa.float64()),
            "mx2": pa.array(
                [px + config.width / 2 + config.width] * config.cell_count, type=pa.float64()
            ),
            "my2": pa.array(
                [py + config.height / 2 + config.height] * config.cell_count, type=pa.float64()
            ),
            "file": pa.array(
                [f"{config.sampleid}_{px}_{py}.im3"] * config.cell_count, type=pa.string()
            ),
        }
    )


def get_cells_table(
    config: AstroPathConfig,
    sample_ids: np.ndarray,
    cell_ids: np.ndarray,
    field_ids: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    rng: np.random.Generator,
) -> pa.Table:
    """Create synthetic cells table for AstroPath data."""
    regions = np.array(
        [f"region_{(i % len(config.unique_regions)) + 1}" for i in range(config.cell_count)],
        dtype="object",
    )
    return pa.table(
        {
            "cellid": pa.array(cell_ids, type=pa.int64()),
            "sampleid": pa.array(sample_ids, type=pa.int64()),
            "hpfid": pa.array(field_ids, type=pa.int64()),
            "px": pa.array(px, type=pa.float64()),
            "py": pa.array(py, type=pa.float64()),
            "ptype": pa.array(
                rng.integers(*config.ptype_range, size=config.cell_count, dtype=np.int64),
                type=pa.int64(),
            ),
            "exprPhenotype": pa.array(
                rng.choice(config.exprphenotype_values, size=config.cell_count), type=pa.int64()
            ),
            "tdist": pa.array(rng.uniform(3, 8, size=config.cell_count), type=pa.float64()),
            "region": pa.array(regions, type=pa.string()),
            **{
                marker: pa.array(
                    rng.binomial(1, 0.6, size=config.cell_count),
                    size=config.cell_count,
                    type=pa.float64(),
                )
                for marker in config.marker_expressions
            },
        }
    )


def create_astropath_hpf(config: AstroPathConfig, field_id: int) -> tuple:
    """Create synthetic AstroPath HPF data (cells, boundaries, regions).

    Args:
        config: Configuration specifying cell count, field count, region count,
            and seed.
        field_id: ID to assign to the generated field. Defaults to 100.
    """
    rng = np.random.default_rng(seed=config.seed)
    cell_ids = np.arange(1, config.cell_count + 1, dtype=np.int64)
    #
    cell_ids = (cell_ids + (field_id * 1000)).astype(np.int64)
    sample_ids = np.ones(config.cell_count, dtype=np.int64)
    field_ids = [field_id] * config.cell_count
    #
    px = config.width * (field_id - 1)
    py = config.height * (field_id - 1)
    #
    fields = get_fields(config, cell_ids, px, py)
    #
    px = px + rng.uniform(0, config.width, size=config.cell_count)
    py = py + rng.uniform(0, config.height, size=config.cell_count)
    #
    cells = get_cells_table(config, sample_ids, cell_ids, field_ids, px, py, rng)
    #
    boundaries = _create_cell_geoms(cell_ids, field_ids, px, py, radius=50)
    nucleus_boundaries = _create_cell_geoms(cell_ids, field_ids, px, py, radius=25)
    #
    return cells, boundaries, nucleus_boundaries, fields


def get_geoms(config: AstroPathConfig) -> pa.array:
    """Create synthetic regions table for AstroPath data."""
    region_geoms = []
    for i in range(config.region_count):
        x_offset = i * config.area
        geom_wkt = (
            f"POLYGON (({config.width + x_offset} 1000, {2 * config.width + x_offset} 1000, "
            f"{2 * config.width + x_offset} 2000, {config.width + x_offset} 2000, "
            f"{config.width + x_offset} 1000))"
        )
        region_geoms.append(geom_wkt)
    return pa.array(region_geoms, type=pa.string())


def get_layers_names(config: AstroPathConfig) -> tuple[np.ndarray, np.ndarray]:
    """Create synthetic layers names for AstroPath data."""
    layers = np.array(
        [(i % len(config.unique_regions)) + 1 for i in range(config.region_count)],
        dtype=np.int64,
    )
    names = np.array(
        [config.unique_regions[i % len(config.unique_regions)] for i in range(config.region_count)],
        dtype=np.bytes_,
    )
    return layers, names


def get_regions(config: AstroPathConfig, layers: np.ndarray, region_geoms: pa.array) -> pa.Table:
    """Create synthetic regions table for AstroPath data."""
    region_ids = np.arange(1, config.region_count + 1, dtype=np.int64)
    #
    return (
        pa.table(
            {
                "regionid": pa.array(
                    np.arange(config.field_start + 1, config.field_start + 1 + config.region_count),
                    type=pa.int64(),
                ),
                "sampleid": pa.array([0] * config.region_count, type=pa.int64()),
                "layer": pa.array(layers, type=pa.int64()),
                "rid": pa.array(region_ids, type=pa.int64()),
                "isNeg": pa.array([0] * config.region_count, type=pa.int64()),
                "type": pa.array(["Polygon"] * config.region_count, type=pa.string()),
                "nvert": pa.array([4] * config.region_count, type=pa.int64()),
                "poly": region_geoms,
            }
        ),
        layers,
    )


def get_annotations(
    config: AstroPathConfig, layers: np.ndarray, names: np.ndarray, region_geoms: pa.array
) -> pa.Table:
    """Create synthetic annotations table for AstroPath data."""
    return pa.table(
        {
            "sampleid": pa.array([0] * config.region_count, type=pa.int64()),
            "layer": pa.array(layers, type=pa.int64()),
            "name": pa.array(names, type=pa.string()),
            "color": pa.array(config.colors[: config.region_count], type=pa.string()),
            "visible": pa.array([1] * config.region_count, type=pa.int64()),
            "poly": region_geoms,
        }
    )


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
    for field_id in range(config.field_start, config.field_end):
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
    # Generate regions and annotations
    layers, names = get_layers_names(config)
    region_geoms = get_geoms(config)
    regions, layers = get_regions(config, layers, region_geoms)
    annotations = get_annotations(config, layers, names, region_geoms)

    return {
        "cells": cells,
        "boundaries": boundaries,
        "nucleus_boundaries": nucleus_boundaries,
        "fields": fields,
        "regions": regions,
        "annotations": annotations,
    }


def create_astropath_sample(
    tmp_path,
    sampleid,
    slideid=None,
    *,
    cells=False,
    dbload=False,
    batchid=True,
    mergeconfig=True,
):
    """Create a complete synthetic AstroPath sample with realistic structure.

    Creates:
        - image.zarr directory
        - dbload/ folder with annotations, fields, regions CSVs
        - cells.parquet and cells_boundaries.parquet with realistic data
        - nuclei_boundaries.parquet
        - im3/Scan3/ structure with batchid.txt
        - Batch/ folder with MergeConfig_01.csv

    Returns:
        Path: The root sample directory path.
    """
    slideid = slideid if slideid is not None else sampleid
    config = AstroPathConfig(sampleid=str(sampleid))
    sample_data = create_astropath_data(config)
    return materialize_astropath_to_disk(
        sample_data,
        tmp_path,
        str(slideid),
        cells=cells,
        dbload=dbload,
        batchid=batchid,
        mergeconfig=mergeconfig,
    )


@dataclass
class InFormConfig:
    """Configuration for generating synthetic InForm test data.

    Attributes:
        cell_count: Number of cells to generate. Defaults to 5.
        field_count: Number of fields (HPFs) to generate. Defaults to 10.
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    sampleid: str = "1"
    field_start: int = 100
    field_end: int = 100 + 10
    cell_count: int = ConfigSettings.DEFAULT_CELL_COUNT
    field_count: int = 10
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    width: int = 1500
    height: int = 1500
    area: int = (1500 * 1500) / 2
    opals: tuple[str, ...] = tuple(InFormData.INFORM_OPALS)
    exprphenotype_values: tuple[int, ...] = (0, 4, 64, 68)
    colors: tuple[str, ...] = (
        "#0000FF",
        "#00FF00",
        "#FFFF00",
        "#FF0000",
        "#FF5900",
        "#00ffff",
        "#FF00FF",
    )
    phenotypes: tuple[str, ...] = ("CD8", "Treg", "Tumor", "Macrophage")


def get_inform_data(
    config: InFormConfig,
    field_id: int,
    fx: int,
    fy: int,
    cell_ids: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
) -> pa.Table:
    """Create synthetic inform data for a single field.

    Args:
        config: Configuration specifying cell count, field dimensions, and seed.
        field_id: ID used to derive deterministic field-specific values.
        fx: Global x-coordinate of the field origin, used in the InForm file name.
        fy: Global y-coordinate of the field origin, used in the InForm file name.
        cell_ids: Global cell IDs shared with the corresponding processed data.
        px: Global x-coordinates shared with the corresponding processed data.
        py: Global y-coordinates shared with the corresponding processed data.

    Returns:
        A table with the InForm cleaned-phenotype schema for one field.

    Raises:
        ValueError: If the cell IDs or coordinates are not one-dimensional,
            do not match ``config.cell_count``, or do not fall within the field.
    """
    arrays = {"cell_ids": cell_ids, "px": px, "py": py}
    for name, values in arrays.items():
        if values.ndim != 1:
            msg = f"{name} must be a one-dimensional array."
            raise ValueError(msg)
        if len(values) != config.cell_count:
            msg = f"{name} must contain exactly {config.cell_count} values."
            raise ValueError(msg)

    local_x = px - fx
    local_y = py - fy
    if np.any((local_x < 0) | (local_x > config.width)):
        msg = "px values must fall within the field defined by fx and width."
        raise ValueError(msg)
    if np.any((local_y < 0) | (local_y > config.height)):
        msg = "py values must fall within the field defined by fy and height."
        raise ValueError(msg)

    rng = np.random.default_rng(seed=np.random.SeedSequence([config.seed, field_id]))
    expression_columns = [
        template.replace("XXX", opal)
        for template in InFormData.INFORM_EXPRESSION_COLUMNS
        for opal in config.opals
    ]
    expression_data = {
        column: pa.array(
            rng.uniform(0, 1_000 if column.startswith("Total") else 50, size=config.cell_count),
            type=pa.float64(),
        )
        for column in expression_columns
    }
    cell_ids = (cell_ids - (field_id * 1000)).astype(np.int64)
    return pa.table(
        {
            "CellID": pa.array(cell_ids, type=pa.int64()),
            "SlideID": pa.array([config.sampleid] * config.cell_count, type=pa.string()),
            "fx": pa.array([fx] * config.cell_count, type=pa.int64()),
            "fy": pa.array([fy] * config.cell_count, type=pa.int64()),
            "CellNum": pa.array(np.arange(1, config.cell_count + 1), type=pa.int64()),
            "Phenotype": pa.array(
                rng.choice(config.phenotypes, size=config.cell_count), type=pa.string()
            ),
            "CellXPos": pa.array(local_x, type=pa.float64()),
            "CellYPos": pa.array(local_y, type=pa.float64()),
            "EntireCellArea": pa.array(
                rng.uniform(100, config.area, size=config.cell_count), type=pa.float64()
            ),
            **expression_data,
            "ExprPhenotype": pa.array(
                rng.choice(config.exprphenotype_values, size=config.cell_count), type=pa.int64()
            ),
        }
    )
