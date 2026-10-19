"""Test I/O factories for AstroPath data."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sidus.testing._data import AstroPathTestData, ConfigSettings, InFormData


def materialize_mergeconfig_file(data_path: Path) -> None:
    """Write the AstroPath ``Batch/MergeConfig_01.csv`` file under ``data_path``."""
    mergeconfig = AstroPathTestData.MERGECONFIG
    batch_path = data_path / "Batch" / "MergeConfig_01.csv"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    mergeconfig.to_csv(batch_path, index=False)


def create_astropath_sample_tree(tmp_path: Path, sampleid: str) -> Path:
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
    cells: bool = False,
    dbload: bool = False,
    batchid: bool = True,
    mergeconfig: bool = True,
    inform_data: bool = False,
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
        inform_data: Whether to include InForm output data. Defaults to False.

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
        pq.write_table(astropath_data["cells"], sample_root / "cells.parquet")
        pq.write_table(astropath_data["boundaries"], sample_root / "cells_boundaries.parquet")
        pq.write_table(
            astropath_data["nucleus_boundaries"], sample_root / "nuclei_boundaries.parquet"
        )

    if inform_data:
        # Save one InForm CSV per field.
        inform_root = sample_root / "inform_data/Phenotyped/Results/Tables"
        inform_root.mkdir(parents=True, exist_ok=True)
        inform_data = astropath_data["inform_data"].to_pandas()
        for (fx, fy), field_data in inform_data.groupby(["fx", "fy"], sort=False):
            slideid = field_data["SlideID"].iloc[0]
            field_data.to_csv(
                inform_root / f"{slideid}_[{int(fx)},{int(fy)}]_cleaned_phenotype_table.csv",
                index=False,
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
    field_count: int = ConfigSettings.DEFAULT_FIELD_COUNT
    field_end: int = 100 + field_count
    cell_count: int = ConfigSettings.DEFAULT_CELL_COUNT
    region_count: int = ConfigSettings.DEFAULT_REGION_COUNT
    unique_regions: list[str] = field(default_factory=lambda: ConfigSettings.DEFAULT_REGIONS)
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    width: int = 1000
    height: int = 1000
    area: int = (1000 * 1000) / 2
    opals: tuple[str, ...] = tuple(InFormData.INFORM_OPALS)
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
    rand: np.random.Generator = field(
        default_factory=lambda: np.random.default_rng(seed=ConfigSettings.DEFAULT_RANDOM_SEED)
    )
    phenotypes: tuple[str, ...] = ("CD8", "Treg", "Tumor", "Macrophage")
    exprphenotype_values: tuple[int, ...] = (0, 4, 64, 68)
    colors: tuple[str, ...] = ("#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF")


def get_cells_table(
    config: AstroPathConfig,
    sample_ids: np.ndarray,
    cell_ids: np.ndarray,
    field_ids: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
) -> pa.Table:
    """Create synthetic cells table for AstroPath data."""
    regions = np.array(
        [f"region_{(i % len(config.unique_regions)) + 1}" for i in range(config.cell_count)],
        dtype="object",
    )

    return pa.table(
        {
            "cellid": pa.array(cell_ids, type=pa.string()),
            "sampleid": pa.array(sample_ids, type=pa.int64()),
            "hpfid": field_ids,
            "px": pa.array(px, type=pa.float64()),
            "py": pa.array(py, type=pa.float64()),
            "ptype": pa.array(
                config.rand.integers(
                    *config.ptype_range, size=config.cell_count, dtype=np.int64
                ),
                type=pa.int64(),
            ),
            "exprPhenotype": pa.array(
                config.rand.choice(config.exprphenotype_values, size=config.cell_count),
                type=pa.int64(),
            ),
            "tdist": pa.array(
                config.rand.uniform(3, 8, size=config.cell_count), type=pa.float64()
            ),
            "region": pa.array(regions, type=pa.string()),
            **{
                marker: pa.array(
                    config.rand.binomial(1, 0.6, size=config.cell_count),
                    size=config.cell_count,
                    type=pa.float64(),
                )
                for marker in config.marker_expressions
            },
        }
    )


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
            "cellid": pa.array(cell_ids, type=pa.string()),
            "hpfid": pa.array(field_ids, type=pa.int64()),
            "geom": pa.array(cell_geoms, type=pa.string()),
        }
    )


def create_astropath_hpf(config: AstroPathConfig, field_id: int, cx: int, cy: int) -> tuple:
    """Create synthetic AstroPath HPF data (cells, boundaries, regions)."""
    field_ids = pa.array([field_id] * config.cell_count, type=pa.int64())
    #
    px = cx + config.rand.uniform(0, config.width, size=config.cell_count)
    py = cy + config.rand.uniform(0, config.height, size=config.cell_count)
    #
    sample_ids = np.ones(config.cell_count, dtype=np.int64)
    cell_ids = np.arange(1, config.cell_count + 1, dtype=np.int64)
    cell_ids = (
        config.sampleid + str(field_id).zfill(4) + np.char.zfill(cell_ids.astype(str), 5)
    )
    #
    cells = get_cells_table(config, sample_ids, cell_ids, field_ids, px, py)
    boundaries = _create_cell_geoms(cell_ids, field_ids, px, py, radius=50)
    nucleus_boundaries = _create_cell_geoms(cell_ids, field_ids, px, py, radius=25)
    #
    return cells, boundaries, nucleus_boundaries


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
        [
            config.unique_regions[i % len(config.unique_regions)]
            for i in range(config.region_count)
        ],
        dtype=np.bytes_,
    )
    return layers, names


def get_regions(
    config: AstroPathConfig, layers: np.ndarray, region_geoms: pa.array
) -> pa.Table:
    """Create synthetic regions table for AstroPath data."""
    region_ids = np.arange(1, config.region_count + 1, dtype=np.int64)
    #
    return (
        pa.table(
            {
                "regionid": pa.array(
                    np.arange(
                        config.field_start + 1, config.field_start + 1 + config.region_count
                    ),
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


def get_fields(
    config: AstroPathConfig, new_data: dict[str, list[int] | list[float]]
) -> pa.Table:
    """Create synthetic fields table for AstroPath data."""
    n, cx, cy = (
        np.array(new_data["n"]).astype(np.int64),
        np.array(new_data["px"]).astype(np.int64),
        np.array(new_data["py"]).astype(np.int64),
    )
    #
    file = np.array(
        [f"{config.sampleid}_[{x},{y}].im3" for x, y in zip(cx, cy, strict=True)],
        dtype=np.bytes_,
    )
    #
    return pa.table(
        {
            "n": pa.array(n, type=pa.int64()),
            "w": pa.array([config.width] * config.field_count, type=pa.int64()),
            "h": pa.array([config.height] * config.field_count, type=pa.int64()),
            "px": pa.array(cx, type=pa.float64()),
            "py": pa.array(cy, type=pa.float64()),
            "cx": pa.array(cx, type=pa.int64()),
            "cy": pa.array(cy, type=pa.int64()),
            "mx1": pa.array(cx, type=pa.float64()),
            "my1": pa.array(cy, type=pa.float64()),
            "mx2": pa.array(cx + config.width, type=pa.float64()),
            "my2": pa.array(cy + config.height, type=pa.float64()),
            "file": pa.array(file, type=pa.string()),
        }
    )


def get_inform_data(config: AstroPathConfig, fields: pa.Table, cells: pa.Table) -> pa.Table:
    """Create synthetic InForm data for all fields in an AstroPath sample.

    Args:
        config: Configuration specifying synthetic field and cell data.
        fields: Fields table containing each field's identifier and origin.
        cells: Processed cell table containing global positions and field IDs.

    Returns:
        A table with the InForm cleaned-phenotype schema for all fields.
    """
    field_data = fields.select(["n", "cx", "cy"])
    eff = cells.join(field_data, "hpfid", right_keys="n", coalesce_keys=True)
    #
    cx, cy = eff["cx"].to_numpy(), eff["cy"].to_numpy()
    cell_px = eff["px"].to_numpy() - cx
    cell_py = eff["py"].to_numpy() - cy
    cell_ids = np.array([int(cellid[-5:]) for cellid in eff["cellid"].to_pylist()])
    #
    size = eff.num_rows
    #
    expression_columns = [
        template.replace("XXX", opal)
        for template in InFormData.INFORM_EXPRESSION_COLUMNS
        for opal in config.opals
    ]

    #
    expression_data = {
        column: pa.array(
            config.rand.uniform(0, 1_000 if column.startswith("Total") else 50, size=size),
            type=pa.float64(),
        )
        for column in expression_columns
    }

    return pa.table(
        {
            "CellID": pa.array(cell_ids, type=pa.int64()),
            "SlideID": pa.array([config.sampleid] * size, type=pa.string()),
            "fx": pa.array(cx, type=pa.int64()),
            "fy": pa.array(cy, type=pa.int64()),
            "CellNum": pa.array(np.arange(1, size + 1), type=pa.int64()),
            "Phenotype": pa.array(
                config.rand.choice(config.phenotypes, size=size), type=pa.string()
            ),
            "CellXPos": pa.array(cell_px, type=pa.float64()),
            "CellYPos": pa.array(cell_py, type=pa.float64()),
            "EntireCellArea": pa.array(
                config.rand.uniform(100, config.area, size=size), type=pa.float64()
            ),
            **expression_data,
            "ExprPhenotype": pa.array(
                config.rand.choice(config.exprphenotype_values, size=size), type=pa.int64()
            ),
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
    new_data = defaultdict(list)
    cells, boundaries, nucleus_boundaries = [], [], []
    for field_id in range(config.field_start, config.field_end):
        px = config.width * (field_id - 1)
        py = config.height * (field_id - 1)
        new_data["n"].append(field_id)
        new_data["py"].append(py)
        new_data["px"].append(px)
        #
        c, b, n = create_astropath_hpf(config, field_id, px, py)
        #
        cells.append(c)
        boundaries.append(b)
        nucleus_boundaries.append(n)

    #
    cells = pa.concat_tables(cells)
    boundaries = pa.concat_tables(boundaries)
    nucleus_boundaries = pa.concat_tables(nucleus_boundaries)
    # Generate regions and annotations
    fields = get_fields(config, new_data)
    layers, names = get_layers_names(config)
    region_geoms = get_geoms(config)
    regions, layers = get_regions(config, layers, region_geoms)
    annotations = get_annotations(config, layers, names, region_geoms)
    inform_data = get_inform_data(config, fields, cells)

    return {
        "cells": cells,
        "boundaries": boundaries,
        "nucleus_boundaries": nucleus_boundaries,
        "fields": fields,
        "regions": regions,
        "annotations": annotations,
        "inform_data": inform_data,
    }


def create_astropath_sample(
    tmp_path: Path,
    sampleid: str | int,
    slideid: str | int | None = None,
    *,
    cells: bool = False,
    dbload: bool = False,
    batchid: bool = True,
    mergeconfig: bool = True,
    inform_data: bool = False,
) -> Path:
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
    inform_slideid = f"AP{sampleid}" if inform_data else str(sampleid)
    config = AstroPathConfig(sampleid=inform_slideid)
    sample_data = create_astropath_data(config)
    return materialize_astropath_to_disk(
        sample_data,
        tmp_path,
        str(slideid),
        cells=cells,
        dbload=dbload,
        batchid=batchid,
        mergeconfig=mergeconfig,
        inform_data=inform_data,
    )
