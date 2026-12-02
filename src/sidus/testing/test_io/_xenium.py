"""Test I/O factories for Xenium data.

`create_xenium_sample` writes a synthetic Xenium Onboard Analysis (XOA) output whose layout
mirrors XOA 3.0.0. Every file it writes is drawn from one deterministic grid of cells, so the
files agree with each other by construction. `create_xenium_tree` writes a touch-only stand-in
for path tests.
"""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tifffile
import zarr
from orjson import dumps
from spatialdata_io.readers.xenium import cell_id_str_from_prefix_suffix_uint32
from zarr.storage import ZipStore

from sidus.shared._constants import PathCONST, XeniumCONST
from sidus.testing._data import XeniumData

_XENIUM_TREE_FILES = (
    XeniumCONST.XENIUM_SPECS,
    XeniumCONST.CELLS_TABLE_SPEC,
    XeniumCONST.CELLS_SUMMARY_SPEC,
    XeniumCONST.CELLS_SEGMENTATION_SPEC,
    XeniumCONST.CELLS_BOUNDARIES_SPEC,
    XeniumCONST.NUCLEUS_BOUNDARIES_SPEC,
    XeniumCONST.TRANSCRIPTS_SPEC,
)


def create_xenium_tree(tmp_path: Path, sampleid: str, omit: Collection[str] = ()) -> Path:
    """Create a touch-only Xenium sample tree for path tests.

    The tree's ``spatial_rna`` folder holds empty stand-ins for the XOA output entries that
    the paths class resolves: the manifest, the three cells table files, the three parquets,
    and a focus directory holding one file.

    Args:
        tmp_path: The directory the sample tree is written into.
        sampleid: The sample folder's name.
        omit: The :class:`~sidus.shared._constants.XeniumCONST` file or directory names to
            leave out of the tree.

    Returns:
        The sample path.
    """
    sample_path = tmp_path / sampleid
    spatial_rna = sample_path / PathCONST.SPATIAL_RNA
    spatial_rna.mkdir(parents=True)
    #
    for name in _XENIUM_TREE_FILES:
        if name not in omit:
            (spatial_rna / name).touch()
    #
    if XeniumCONST.MORPHOLOGY_FOCUS_SPEC not in omit:
        focus = spatial_rna / XeniumCONST.MORPHOLOGY_FOCUS_SPEC
        focus.mkdir()
        (focus / XeniumCONST.MORPHOLOGY_FOCUS_FILE_SPEC).touch()
    #
    return sample_path


@dataclass
class XeniumConfig:
    """Configuration for a synthetic XOA output.

    Args:
        multinucleate: Whether the cell :attr:`~.XeniumData.MULTINUCLEATE_CELL` has two
            nuclei.
        nucleus_free: Whether the cell :attr:`~.XeniumData.NUCLEUS_FREE_CELL` has no nucleus.
        analysis_sw_version: The original run's analysis software version, written raw into
            the manifest. ``None`` omits the key.
        xenium_ranger_version: The version of a xeniumranger rerun, written raw as the
            manifest's rerun entry. ``None`` omits the entry.
    """

    multinucleate: bool = False
    nucleus_free: bool = False
    analysis_sw_version: str | None = XeniumData.ANALYSIS_SW_VERSION
    xenium_ranger_version: str | None = None


@dataclass(frozen=True)
class _XeniumGrid:
    """The cells every file of a synthetic XOA output is drawn from.

    Rectangles are ``(y0, x0, y1, x1)`` rows in pixel space, half-open, in cell order. The
    values are pixel edges: a mask paints ``[y0:y1, x0:x1]`` and a polygon vertex in microns
    is the edge times the pixel size.
    """

    cells: np.ndarray
    """The cell rectangles, one row per cell."""
    nuclei: np.ndarray
    """The nucleus rectangles, one row per nucleus, each inside its cell's rectangle."""
    nucleus_cells: np.ndarray
    """The cell row of each nucleus."""
    cell_id_pairs: np.ndarray
    """The ``(prefix, suffix)`` ``uint32`` pair of each cell id."""
    cell_ids: np.ndarray
    """The string form of each cell id."""


def _layout_grid(config: XeniumConfig) -> _XeniumGrid:
    """Lay out one cell per grid slot, row-major, with a nucleus inset in each cell.

    The multinucleate cell's two nuclei are the top and bottom thirds of its inset nucleus.
    """
    rows, cols = XeniumData.CELL_GRID
    slot_y = XeniumData.IMAGE_SHAPE[0] // rows
    slot_x = XeniumData.IMAGE_SHAPE[1] // cols
    row, col = np.divmod(np.arange(rows * cols), cols)
    slots = np.stack([row * slot_y, col * slot_x, (row + 1) * slot_y, (col + 1) * slot_x], 1)
    inset = np.array([1, 1, -1, -1])
    cells = slots + inset * XeniumData.CELL_MARGIN
    #
    nucleus_count = np.ones(rows * cols, dtype=int)
    nucleus_count[XeniumData.MULTINUCLEATE_CELL] += config.multinucleate
    nucleus_count[XeniumData.NUCLEUS_FREE_CELL] -= config.nucleus_free
    nucleus_cells = np.repeat(np.arange(rows * cols), nucleus_count)
    nuclei = cells[nucleus_cells] + inset * XeniumData.NUCLEUS_MARGIN
    if config.multinucleate:
        top, bottom = np.flatnonzero(nucleus_cells == XeniumData.MULTINUCLEATE_CELL)
        two_thirds = (nuclei[top, 2] - nuclei[top, 0]) * 2 // 3
        nuclei[top, 2] -= two_thirds
        nuclei[bottom, 0] += two_thirds
    #
    prefix = np.arange(1, rows * cols + 1, dtype=np.uint32)
    suffix = np.full_like(prefix, XeniumData.CELL_ID_SUFFIX)
    return _XeniumGrid(
        cells=cells,
        nuclei=nuclei,
        nucleus_cells=nucleus_cells,
        cell_id_pairs=np.stack([prefix, suffix], 1),
        cell_ids=cell_id_str_from_prefix_suffix_uint32(prefix, suffix),
    )


def _write_manifest(spatial_rna: Path, config: XeniumConfig) -> None:
    """Write the *experiment.xenium* manifest with the stamped pixel size and versions."""
    manifest: dict = {XeniumCONST.PIXEL_SIZE: XeniumData.PIXEL_SIZE}
    if config.analysis_sw_version is not None:
        manifest[XeniumCONST.ANALYSIS_SW_VERSION] = config.analysis_sw_version
    if config.xenium_ranger_version is not None:
        manifest[XeniumCONST.XENIUM_RANGER] = {
            XeniumCONST.XENIUM_RANGER_VERSION: config.xenium_ranger_version
        }
    (spatial_rna / XeniumCONST.XENIUM_SPECS).write_bytes(dumps(manifest))


def _paint_mask(rectangles: np.ndarray) -> np.ndarray:
    """Paint each rectangle with its row + 1 over a background of 0."""
    mask = np.zeros(XeniumData.IMAGE_SHAPE, dtype=np.uint32)
    for value, (y0, x0, y1, x1) in enumerate(rectangles, start=1):
        mask[y0:y1, x0:x1] = value
    return mask


def _write_cells_segmentation(spatial_rna: Path, grid: _XeniumGrid) -> None:
    """Write *cells.zarr.zip*, a zarr v2 zip store, holding the nucleus and cells masks."""
    masks = {XeniumCONST.NUCLEUS_MASK: grid.nuclei, XeniumCONST.CELLS_MASK: grid.cells}
    with ZipStore(spatial_rna / XeniumCONST.CELLS_SEGMENTATION_SPEC, mode="w") as store:
        root = zarr.open_group(store, mode="w", zarr_format=2)
        for key, rectangles in masks.items():
            root.create_array(key, data=_paint_mask(rectangles), chunks=XeniumData.MASK_CHUNKS)


def _write_boundaries(spatial_rna: Path, grid: _XeniumGrid) -> None:
    """Write both boundary parquets, one closed rectangle in microns per cell and nucleus.

    A polygon's ``label_id`` is its row + 1, the value the masks paint it with.
    """
    cell_rows = np.arange(len(grid.cells))
    for name, rectangles, cells in (
        (XeniumCONST.CELLS_BOUNDARIES_SPEC, grid.cells, cell_rows),
        (XeniumCONST.NUCLEUS_BOUNDARIES_SPEC, grid.nuclei, grid.nucleus_cells),
    ):
        y0, x0, y1, x1 = (rectangles * XeniumData.PIXEL_SIZE).astype(np.float32).T
        label_id = np.arange(1, len(rectangles) + 1, dtype=np.uint32)
        boundaries = pa.table(
            {
                XeniumCONST.CELL_ID: np.repeat(grid.cell_ids[cells], 5),
                XeniumCONST.VERTEX_X: np.stack([x0, x1, x1, x0, x0], 1).ravel(),
                XeniumCONST.VERTEX_Y: np.stack([y0, y0, y1, y1, y0], 1).ravel(),
                XeniumCONST.LABEL_ID: np.repeat(label_id, 5),
            }
        )
        pq.write_table(boundaries, spatial_rna / name)


def _write_focus_image(spatial_rna: Path, grid: _XeniumGrid) -> None:
    """Write the focus image, drawn from the masks, as a tiled OME-TIFF storing its pyramid.

    Level ``n`` subsamples level 0 by ``2**n`` and adds ``n`` stamps, so its values differ from
    any pyramid computed from level 0.
    """
    # 0 is background, 1 cytoplasm, and 2 nucleus, since every nucleus lies inside its cell
    region = np.sign(_paint_mask(grid.cells)) + np.sign(_paint_mask(grid.nuclei))
    level0 = np.asarray(XeniumData.FOCUS_INTENSITIES, dtype=np.uint16)[region]
    #
    focus = spatial_rna / XeniumCONST.MORPHOLOGY_FOCUS_SPEC
    focus.mkdir()
    options = {"tile": (XeniumData.FOCUS_TILE,) * 2, "compression": "zlib"}
    metadata = {"axes": "YX", "Channel": {"Name": XeniumData.FOCUS_CHANNEL}}
    path = focus / XeniumCONST.MORPHOLOGY_FOCUS_FILE_SPEC
    with tifffile.TiffWriter(path, kind="ome") as tiff:
        tiff.write(level0, subifds=XeniumData.FOCUS_LEVELS - 1, metadata=metadata, **options)
        for level in range(1, XeniumData.FOCUS_LEVELS):
            stamped = level0[:: 2**level, :: 2**level] + level * XeniumData.FOCUS_LEVEL_STAMP
            tiff.write(stamped, subfiletype=1, **options)


def _write_transcripts(spatial_rna: Path, grid: _XeniumGrid) -> None:
    """Write *transcripts.parquet* with the thirteen XOA columns, as one row group.

    Every cell holds a transcript at each spot, the first at its centre, and the unassigned
    transcripts sit in the margin beside the first cells' corners. ``overlaps_nucleus`` and
    ``nucleus_distance`` are measured to the nearest nucleus, whichever cell holds it.
    Features cycle through the panel in its written order, so ``feature_name`` is out of
    sorted order.
    """
    spots = np.array(XeniumData.TRANSCRIPT_SPOTS)
    origins, sizes = grid.cells[:, :2], grid.cells[:, 2:] - grid.cells[:, :2]
    assigned = (origins[:, None] + spots * sizes[:, None]).reshape(-1, 2)
    unassigned = origins[: XeniumData.UNASSIGNED_TRANSCRIPTS] - XeniumData.CELL_MARGIN / 2
    points = np.concatenate([assigned, unassigned])
    count = len(points)
    cell_ids = np.repeat(grid.cell_ids, len(spots)).tolist()
    cell_ids += [XeniumCONST.UNASSIGNED] * len(unassigned)
    #
    before, after = grid.nuclei[:, :2] - points[:, None], points[:, None] - grid.nuclei[:, 2:]
    gaps = np.maximum(before, after).clip(min=0)
    nucleus_distance = np.linalg.norm(gaps, axis=2).min(axis=1)
    codewords = np.arange(count, dtype=np.int32) % len(XeniumData.FEATURES)
    features = np.array(list(XeniumData.FEATURES))[codewords]
    categories = np.array([XeniumData.FEATURES[name] for name in features])
    microns = points * XeniumData.PIXEL_SIZE
    #
    table = pa.table(
        {
            "transcript_id": np.arange(count, dtype=np.uint64),
            "cell_id": pa.array(cell_ids, pa.string()),
            "overlaps_nucleus": (nucleus_distance == 0).astype(np.uint8),
            "feature_name": pa.array(features, pa.string()),
            "x_location": microns[:, 1].astype(np.float32),
            "y_location": microns[:, 0].astype(np.float32),
            "z_location": np.full(count, 10.0, np.float32),
            "qv": np.full(count, 40.0, np.float32),
            "fov_name": pa.array(["A1"] * count, pa.string()),
            "nucleus_distance": (nucleus_distance * XeniumData.PIXEL_SIZE).astype(np.float32),
            "codeword_index": codewords,
            "codeword_category": pa.array(categories, pa.string()),
            "is_gene": categories == XeniumData.GENE_CATEGORY,
        }
    )
    pq.write_table(table, spatial_rna / XeniumCONST.TRANSCRIPTS_SPEC, row_group_size=count)


def create_xenium_sample(
    tmp_path: Path, sampleid: str, config: XeniumConfig | None = None
) -> Path:
    """Write a synthetic XOA output into a new sample tree.

    Args:
        tmp_path: The directory the sample tree is written into.
        sampleid: The sample folder's name.
        config: The output's configuration. Defaults to :class:`XeniumConfig`.

    Returns:
        The sample path; the XOA output sits in its ``spatial_rna`` folder.
    """
    config = XeniumConfig() if config is None else config
    sample_path = tmp_path / sampleid
    spatial_rna = sample_path / PathCONST.SPATIAL_RNA
    spatial_rna.mkdir(parents=True)
    #
    grid = _layout_grid(config)
    _write_manifest(spatial_rna, config)
    _write_cells_segmentation(spatial_rna, grid)
    _write_boundaries(spatial_rna, grid)
    _write_focus_image(spatial_rna, grid)
    _write_transcripts(spatial_rna, grid)
    return sample_path
