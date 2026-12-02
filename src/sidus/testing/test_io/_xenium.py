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
import tifffile
from orjson import dumps
from spatialdata_io.readers.xenium import cell_id_str_from_prefix_suffix_uint32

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
        analysis_sw_version: The original run's analysis software version, written raw into
            the manifest. ``None`` omits the key.
        xenium_ranger_version: The version of a xeniumranger rerun, written raw as the
            manifest's rerun entry. ``None`` omits the entry.
    """

    analysis_sw_version: str | None = XeniumData.ANALYSIS_SW_VERSION
    xenium_ranger_version: str | None = None


@dataclass(frozen=True)
class _XeniumGrid:
    """The cells every file of a synthetic XOA output is drawn from.

    Rectangles are ``(y0, x0, y1, x1)`` rows in pixel space, half-open, one row per cell in
    cell order. The values are pixel edges: a mask paints ``[y0:y1, x0:x1]`` and a polygon
    vertex in microns is the edge times the pixel size.
    """

    cells: np.ndarray
    """The cell rectangles."""
    nuclei: np.ndarray
    """The nucleus rectangles, each inside its cell's rectangle."""
    cell_id_pairs: np.ndarray
    """The ``(prefix, suffix)`` ``uint32`` pair of each cell id."""
    cell_ids: np.ndarray
    """The string form of each cell id."""


def _layout_grid() -> _XeniumGrid:
    """Lay out one cell per grid slot, row-major, with a nucleus inset in each cell."""
    rows, cols = XeniumData.CELL_GRID
    slot_y = XeniumData.IMAGE_SHAPE[0] // rows
    slot_x = XeniumData.IMAGE_SHAPE[1] // cols
    row, col = np.divmod(np.arange(rows * cols), cols)
    slots = np.stack([row * slot_y, col * slot_x, (row + 1) * slot_y, (col + 1) * slot_x], 1)
    inset = np.array([1, 1, -1, -1])
    cells = slots + inset * XeniumData.CELL_MARGIN
    nuclei = cells + inset * XeniumData.NUCLEUS_MARGIN
    #
    prefix = np.arange(1, rows * cols + 1, dtype=np.uint32)
    suffix = np.full_like(prefix, XeniumData.CELL_ID_SUFFIX)
    return _XeniumGrid(
        cells=cells,
        nuclei=nuclei,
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


def _write_focus_image(spatial_rna: Path, grid: _XeniumGrid) -> None:
    """Write the focus image as a tiled, single-channel OME-TIFF that stores its pyramid.

    Level ``n`` subsamples level 0 by ``2**n`` and adds ``n`` stamps, so its values differ from
    any pyramid computed from level 0.
    """
    background, cytoplasm, nucleus = XeniumData.FOCUS_INTENSITIES
    level0 = np.full(XeniumData.IMAGE_SHAPE, background, dtype=np.uint16)
    for y0, x0, y1, x1 in grid.cells:
        level0[y0:y1, x0:x1] = cytoplasm
    for y0, x0, y1, x1 in grid.nuclei:
        level0[y0:y1, x0:x1] = nucleus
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
    grid = _layout_grid()
    _write_manifest(spatial_rna, config)
    _write_focus_image(spatial_rna, grid)
    return sample_path
