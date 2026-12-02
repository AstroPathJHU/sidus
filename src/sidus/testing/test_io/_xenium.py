"""Test I/O factories for Xenium data.

:func:`~.create_xenium_sample` writes a synthetic Xenium Onboard Analysis (XOA) output
whose layout mirrors XOA 3.0.0, its focus files named as the stamped XOA major names them.
Every file it writes is drawn from one deterministic grid of cells, so the files agree with
each other by construction. :func:`~.create_xenium_tree` writes a touch-only stand-in for
path tests.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID
from xml.sax.saxutils import quoteattr

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tifffile
import zarr
from orjson import dumps
from packaging.version import Version
from scipy.sparse import csc_array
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
# the feature matrix's feature type of each codeword category, and of each panel feature
_CATEGORY_FEATURE_TYPES = {
    XeniumData.GENE_CATEGORY: "Gene Expression",
    "unassigned_codeword": "Unassigned Codeword",
    "negative_control_probe": "Negative Control Probe",
    "negative_control_codeword": "Negative Control Codeword",
}
_FEATURE_TYPES = np.array(
    [_CATEGORY_FEATURE_TYPES[category] for category in XeniumData.FEATURES.values()]
)
# the cells.parquet count columns, each summing one feature type; total_counts sums them all
_COUNT_COLUMNS = {
    "transcript_counts": "Gene Expression",
    "control_probe_counts": "Negative Control Probe",
    "genomic_control_counts": "Genomic Control",
    "control_codeword_counts": "Negative Control Codeword",
    "unassigned_codeword_counts": "Unassigned Codeword",
    "deprecated_codeword_counts": "Deprecated Codeword",
}
# the cell row of each nucleus polygon, the polygon at row p painted p + 1 in the nucleus mask
_NUCLEUS_POLYGON_CELLS = "polygon_sets/0/cell_index"


def create_xenium_tree(tmp_path: Path, sampleid: str, omit: Collection[str] = ()) -> Path:
    """Create a touch-only Xenium sample tree for path tests.

    The tree's ``spatial_rna`` folder holds empty stand-ins for the XOA output entries that
    the paths class resolves: the manifest, the three cells table files, the three parquets,
    and a focus directory holding one file.

    Args:
        tmp_path: The directory the sample tree is written into.
        sampleid: The sample folder's name.
        omit: The :class:`~.XeniumCONST` file or directory names to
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
        (focus / XeniumCONST.MORPHOLOGY_FOCUS_FILE_SPEC.format(index=0)).touch()
    #
    return sample_path


@dataclass
class XeniumConfig:
    """Configuration for a synthetic XOA output.

    Args:
        multinucleate: Whether the cell :attr:`~.XeniumData.MULTINUCLEATE_CELL` has two
            nuclei.
        nucleus_free: Whether the cell :attr:`~.XeniumData.NUCLEUS_FREE_CELL` has no nucleus.
        protein: Whether the feature matrix holds the :attr:`~.XeniumData.PROTEINS` features,
            their counts stored multiplied by the scaling factor the file records.
        analysis_sw_version: The original run's analysis software version, written raw into
            the manifest. ``None`` omits the key.
        xenium_ranger_version: The version of a xeniumranger rerun, written raw as the
            manifest's rerun entry. ``None`` omits the entry.
        focus_channels: The focus image's channel count. Each channel is one file, named as
            the stamped XOA major names it, and the files are linked through their OME XML.
        cells_table: Whether to write the *cell_feature_matrix.h5* feature matrix.
        cells_summary: Whether to write the *cells.parquet* cell summary.
        cells_segmentation: Whether to write the *cells.zarr.zip* cell segmentation, which
            holds both masks.
        aligned_images: The kinds of the aligned images written at the top of the XOA output,
            each mapped onto the focus image by :attr:`~.XeniumData.ALIGNMENT`. ``"he"`` and
            ``"ihc"`` are interleaved RGB ``uint8``, and ``"if"`` is channel-first ``uint16``
            with the :attr:`~.XeniumData.ALIGNED_IF_CHANNELS` named in its OME metadata.
        alignment_files: Whether each aligned image has its alignment file beside it.
        aligned_levels: The pyramid levels each aligned image stores, level 0 included.
    """

    multinucleate: bool = False
    nucleus_free: bool = False
    protein: bool = False
    analysis_sw_version: str | None = XeniumData.ANALYSIS_SW_VERSION
    xenium_ranger_version: str | None = None
    focus_channels: Literal[1, 4] = 1
    cells_table: bool = True
    cells_summary: bool = True
    cells_segmentation: bool = True
    aligned_images: tuple[Literal["he", "if", "ihc"], ...] = ()
    alignment_files: bool = True
    aligned_levels: int = 3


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
    counts: np.ndarray
    """The counts of each cell, one column per feature of :attr:`~.XeniumData.FEATURES`."""
    proteins: np.ndarray
    """The unscaled protein counts per cell, one column per :attr:`~.XeniumData.PROTEINS`."""


def _layout_grid(config: XeniumConfig) -> _XeniumGrid:
    """Lay out one cell per grid slot, row-major, with a nucleus inset in each cell.

    The multinucleate cell's two nuclei are the top and bottom thirds of its inset nucleus.
    Cell ``i`` counts ``(i + 2j) % 5`` of feature ``j`` and ``(i + k) % 4 + 0.5`` of protein
    ``k``.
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
    cell_rows = np.arange(rows * cols)[:, None]
    features = np.arange(len(XeniumData.FEATURES))
    return _XeniumGrid(
        cells=cells,
        nuclei=nuclei,
        nucleus_cells=nucleus_cells,
        cell_id_pairs=np.stack([prefix, suffix], 1),
        cell_ids=cell_id_str_from_prefix_suffix_uint32(prefix, suffix),
        counts=(cell_rows + 2 * features) % 5,
        proteins=(cell_rows + np.arange(len(XeniumData.PROTEINS))) % 4 + 0.5,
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


def _paint_mask(
    rectangles: np.ndarray, shape: tuple[int, int] = XeniumData.IMAGE_SHAPE
) -> np.ndarray:
    """Paint each rectangle with its row + 1 over a background of 0."""
    mask = np.zeros(shape, dtype=np.uint32)
    for value, (y0, x0, y1, x1) in enumerate(rectangles, start=1):
        mask[y0:y1, x0:x1] = value
    return mask


def _paint_regions(
    cells: np.ndarray, nuclei: np.ndarray, shape: tuple[int, int] = XeniumData.IMAGE_SHAPE
) -> np.ndarray:
    """Paint 0 for background, 1 for cytoplasm, and 2 for nucleus.

    Every nucleus lies inside its cell, so the two masks' signs add up to the region.
    """
    return np.sign(_paint_mask(cells, shape)) + np.sign(_paint_mask(nuclei, shape))


def _align_rectangles(rectangles: np.ndarray) -> np.ndarray:
    """Map focus-image rectangles into aligned-image pixels through the inverse alignment."""
    inverse = np.linalg.inv(XeniumData.ALIGNMENT)
    y0, x0, y1, x1 = rectangles.T
    ones = np.ones_like(y0)
    (xa0, ya0, _), (xa1, ya1, _) = (inverse @ [x0, y0, ones], inverse @ [x1, y1, ones])
    # a swap or reflection can reverse an edge pair, so each pair is sorted
    (top, bottom), (left, right) = np.sort([ya0, ya1], axis=0), np.sort([xa0, xa1], axis=0)
    return np.rint(np.stack([top, left, bottom, right], axis=1)).astype(int)


def _measure_cells(grid: _XeniumGrid) -> dict[str, np.ndarray]:
    """Measure each cell in microns, under the eight ``cell_summary`` column names in order.

    Every nucleus is centred in its cell, so a nucleus centroid is its cell's, or NaN.
    """
    y0, x0, y1, x1 = (grid.cells * XeniumData.PIXEL_SIZE).T
    ny0, nx0, ny1, nx1 = (grid.nuclei * XeniumData.PIXEL_SIZE).T
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    nucleus_count = np.bincount(grid.nucleus_cells, minlength=len(grid.cells))
    nucleus_areas = (ny1 - ny0) * (nx1 - nx0)
    centroid_x, centroid_y = XeniumCONST.CELL_SUMMARY_CENTROIDS
    cell_area, nucleus_area = XeniumCONST.CELL_AREAS
    return {
        centroid_x: x,
        centroid_y: y,
        cell_area: (y1 - y0) * (x1 - x0),
        "nucleus_centroid_x": np.where(nucleus_count > 0, x, np.nan),
        "nucleus_centroid_y": np.where(nucleus_count > 0, y, np.nan),
        nucleus_area: np.bincount(
            grid.nucleus_cells, weights=nucleus_areas, minlength=len(grid.cells)
        ),
        XeniumCONST.Z_LEVEL: np.full(len(grid.cells), 4.0),
        XeniumCONST.NUCLEUS_COUNT: nucleus_count,
    }


def _write_feature_matrix(spatial_rna: Path, grid: _XeniumGrid, config: XeniumConfig) -> None:
    """Write *cell_feature_matrix.h5*, the features by barcodes counts as sparse columns.

    A barcode is a cell id, and each feature's id is its name. The protein features follow the
    panel, their counts stored multiplied by the scaling factor written on the file.
    """
    names, feature_types, counts = list(XeniumData.FEATURES), _FEATURE_TYPES, grid.counts
    attrs = {}
    if config.protein:
        names += XeniumData.PROTEINS
        protein_types = [XeniumCONST.PROTEIN_EXPRESSION] * len(XeniumData.PROTEINS)
        feature_types = np.concatenate([feature_types, protein_types])
        counts = np.hstack([counts, grid.proteins * XeniumData.PROTEIN_SCALING_FACTOR])
        attrs[XeniumCONST.PROTEIN_SCALING_FACTOR] = XeniumData.PROTEIN_SCALING_FACTOR
    names = np.array(names, dtype="S")
    matrix = csc_array(counts.T.astype(np.int32))
    with h5py.File(spatial_rna / XeniumCONST.CELLS_TABLE_SPEC, "w") as h5:
        h5.attrs.update(attrs)
        group = h5.create_group("matrix")
        group["barcodes"] = grid.cell_ids.astype("S")
        group["data"] = matrix.data
        group["indices"] = matrix.indices.astype(np.int64)
        group["indptr"] = matrix.indptr.astype(np.int64)
        group["shape"] = np.array(matrix.shape, dtype=np.int32)
        features = group.create_group("features")
        features["_all_tag_keys"] = np.array([b"genome"])
        features["feature_type"] = feature_types.astype("S")
        features["genome"] = np.full(len(names), b"Unknown")
        features["id"] = names
        features["name"] = names


def _write_cells_summary(spatial_rna: Path, grid: _XeniumGrid) -> None:
    """Write *cells.parquet* with the fourteen XOA columns, its counts summed by feature type.

    Its centroids are the cell segmentation's cell centroids, and its sizes the same columns.
    """
    measures = _measure_cells(grid)
    x, y = XeniumCONST.CENTROIDS
    centroid_x, centroid_y = XeniumCONST.CELL_SUMMARY_CENTROIDS
    counts = {
        column: grid.counts[:, feature_type == _FEATURE_TYPES].sum(axis=1)
        for column, feature_type in _COUNT_COLUMNS.items()
    }
    sizes = {
        name: measures[name] for name in (*XeniumCONST.CELL_AREAS, XeniumCONST.NUCLEUS_COUNT)
    }
    method = "Segmented by boundary stain (ATP1A1+CD45+E-Cadherin)"
    summary = pa.table(
        {
            XeniumCONST.CELL_ID: pa.array(grid.cell_ids, pa.string()),
            x: measures[centroid_x],
            y: measures[centroid_y],
            **counts,
            "total_counts": grid.counts.sum(axis=1),
            **sizes,
            XeniumCONST.SEGMENTATION_METHOD: pa.array([method] * len(grid.cells), pa.string()),
        }
    )
    pq.write_table(summary, spatial_rna / XeniumCONST.CELLS_SUMMARY_SPEC)


def _write_cells_segmentation(spatial_rna: Path, grid: _XeniumGrid) -> None:
    """Write *cells.zarr.zip*, a zarr v2 zip store, holding the cells table arrays and masks.

    The table arrays are the cell id pairs, ``cell_summary``, and each polygon set's cell rows.
    """
    summary = _measure_cells(grid)
    masks = {XeniumCONST.NUCLEUS_MASK: grid.nuclei, XeniumCONST.CELLS_MASK: grid.cells}
    with ZipStore(spatial_rna / XeniumCONST.CELLS_SEGMENTATION_SPEC, mode="w") as store:
        root = zarr.open_group(store, mode="w", zarr_format=2)
        root.create_array(XeniumCONST.CELL_ID, data=grid.cell_id_pairs)
        root.create_array(
            XeniumCONST.CELL_SUMMARY_ARRAY,
            data=np.column_stack(list(summary.values())),
            attributes={XeniumCONST.CELL_SUMMARY_NAMES: list(summary)},
        )
        root.create_array(_NUCLEUS_POLYGON_CELLS, data=grid.nucleus_cells.astype(np.uint32))
        root.create_array(
            XeniumCONST.CELLS_POLYGON_CELLS, data=np.arange(len(grid.cells), dtype=np.uint32)
        )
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


def _focus_file_names(config: XeniumConfig) -> list[str]:
    """Name one focus file per channel as the stamped XOA major names them.

    XOA 4 and later name a file by channel index and name; an earlier or unreadable stamp names
    it by channel index alone.
    """
    channels = XeniumData.FOCUS_CHANNELS[: config.focus_channels]
    stamp = config.xenium_ranger_version or config.analysis_sw_version
    match = re.match(XeniumCONST.XOA_VERSION_PATTERN, str(stamp))
    if match is None or Version(match[1]).major < XeniumData.FOCUS_XOA4_MAJOR:
        spec = XeniumCONST.MORPHOLOGY_FOCUS_FILE_SPEC
        return [spec.format(index=index) for index in range(len(channels))]
    # only ch0000_dapi is a known XOA 4 name; the others are invented from the channel names
    spec = XeniumCONST.MORPHOLOGY_FOCUS_XOA4_FILE_SPEC
    return [
        spec.format(index=index, name=name.lower().replace("/", "_"))
        for index, name in enumerate(channels)
    ]


def _focus_ome_xml(files: list[str]) -> list[str]:
    """Build each focus file's OME XML, linking the files into one channel-first series.

    The elements follow XOA 3.0.0's own focus file, with a UUID per file linking file ``c`` as
    the single plane of channel ``c``; the files differ only in their own UUID.
    """
    uuids = [f"urn:uuid:{UUID(int=index + 1)}" for index in range(len(files))]
    channels = "".join(
        f'<Channel ID="Channel:{index}" Name={quoteattr(name)} SamplesPerPixel="1"/>'
        for index, name in enumerate(XeniumData.FOCUS_CHANNELS[: len(files)])
    )
    planes = "".join(
        f'<TiffData FirstZ="0" FirstT="0" FirstC="{index}" PlaneCount="1">'
        f"<UUID FileName={quoteattr(name)}>{uuid}</UUID></TiffData>"
        for index, (name, uuid) in enumerate(zip(files, uuids, strict=True))
    )
    size_y, size_x = XeniumData.IMAGE_SHAPE
    pixels = (
        f'<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="{size_x}" '
        f'SizeY="{size_y}" SizeZ="1" SizeC="{len(files)}" SizeT="1">{channels}{planes}</Pixels>'
    )
    schema = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
    return [
        f'<?xml version="1.0" encoding="UTF-8"?><OME xmlns="{schema}" UUID="{uuid}">'
        f'<Image ID="Image:0">{pixels}</Image></OME>'
        for uuid in uuids
    ]


def _write_pyramid(
    path: Path,
    levels: list[np.ndarray],
    *,
    tiff_kind: str,
    photometric: str = "minisblack",
    **header: Any,
) -> None:
    """Write fine-to-coarse ``levels`` as one tiled, zlib-compressed TIFF pyramid.

    Level 0 is the first page and alone carries ``header``; each coarser level is a sub-IFD.
    """
    options = {
        "photometric": photometric,
        "tile": (XeniumData.FOCUS_TILE,) * 2,
        "compression": "zlib",
    }
    with tifffile.TiffWriter(path, kind=tiff_kind) as tiff:
        tiff.write(levels[0], subifds=len(levels) - 1, **header, **options)
        for level in levels[1:]:
            tiff.write(level, subfiletype=1, **options)


def _write_focus_image(spatial_rna: Path, grid: _XeniumGrid, config: XeniumConfig) -> None:
    """Write the focus image, drawn from the masks, as one tiled OME-TIFF per channel.

    Each file stores its channel's pyramid. Level ``n`` subsamples level 0 by ``2**n`` and adds
    ``n`` stamps, so its values differ from any pyramid computed from level 0; channel ``c``
    adds ``c``, so the channels differ from each other.
    """
    region = _paint_regions(grid.cells, grid.nuclei)
    level0 = np.asarray(XeniumData.FOCUS_INTENSITIES, dtype=np.uint16)[region]
    #
    focus = spatial_rna / XeniumCONST.MORPHOLOGY_FOCUS_SPEC
    focus.mkdir()
    files = _focus_file_names(config)
    for channel, (name, xml) in enumerate(zip(files, _focus_ome_xml(files), strict=True)):
        levels = [
            level0[:: 2**level, :: 2**level] + level * XeniumData.FOCUS_LEVEL_STAMP + channel
            for level in range(XeniumData.FOCUS_LEVELS)
        ]
        _write_pyramid(focus / name, levels, tiff_kind="generic", description=xml)


def _write_aligned_images(spatial_rna: Path, grid: _XeniumGrid, config: XeniumConfig) -> None:
    """Write each aligned image, drawn from the grid on its own pixels, and its alignment file.

    The files take 10x's names and are tiled as the focus image is. Level ``n`` subsamples
    level 0 by ``2**n`` and adds ``n`` stamps, and channel ``c`` adds ``c``.
    """
    region = _paint_regions(
        _align_rectangles(grid.cells), _align_rectangles(grid.nuclei), XeniumData.ALIGNED_SHAPE
    )
    level0 = np.asarray(XeniumData.ALIGNED_INTENSITIES)[region]
    planes = [
        level0[:: 2**level, :: 2**level] + level * XeniumData.ALIGNED_LEVEL_STAMP
        for level in range(config.aligned_levels)
    ]
    for kind in config.aligned_images:
        if kind == XeniumData.ALIGNED_CHANNEL_FIRST_KIND:
            channels, axis, dtype = len(XeniumData.ALIGNED_IF_CHANNELS), 0, np.uint16
            names = {"Name": list(XeniumData.ALIGNED_IF_CHANNELS)}
            metadata, photometric = {"axes": "CYX", "Channel": names}, "minisblack"
        else:
            channels, axis, dtype = XeniumData.ALIGNED_RGB_SAMPLES, -1, np.uint8
            metadata, photometric = {"axes": "YXS"}, "rgb"
        levels = [
            np.stack([plane + channel for channel in range(channels)], axis=axis).astype(dtype)
            for plane in planes
        ]
        #
        name = f"{XeniumData.ALIGNED_DATASET}_{kind}_image"
        image = spatial_rna / f"{name}{XeniumCONST.ALIGNED_IMAGE_ENDINGS[0]}"
        _write_pyramid(
            image, levels, tiff_kind="ome", photometric=photometric, metadata=metadata
        )
        if config.alignment_files:
            alignment = spatial_rna / f"{name}{XeniumCONST.ALIGNMENT_ENDING}"
            np.savetxt(alignment, XeniumData.ALIGNMENT, fmt="%.6f", delimiter=",")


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
    x, y, z = XeniumCONST.TRANSCRIPTS_COORDINATES
    #
    table = pa.table(
        {
            "transcript_id": np.arange(count, dtype=np.uint64),
            XeniumCONST.CELL_ID: pa.array(cell_ids, pa.string()),
            "overlaps_nucleus": (nucleus_distance == 0).astype(np.uint8),
            XeniumCONST.FEATURE_NAME: pa.array(features, pa.string()),
            x: microns[:, 1].astype(np.float32),
            y: microns[:, 0].astype(np.float32),
            z: np.full(count, 10.0, np.float32),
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
        config: The output's configuration; ``None`` writes a default :class:`~.XeniumConfig`.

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
    if config.cells_table:
        _write_feature_matrix(spatial_rna, grid, config)
    if config.cells_summary:
        _write_cells_summary(spatial_rna, grid)
    if config.cells_segmentation:
        _write_cells_segmentation(spatial_rna, grid)
    _write_boundaries(spatial_rna, grid)
    _write_focus_image(spatial_rna, grid, config)
    _write_aligned_images(spatial_rna, grid, config)
    _write_transcripts(spatial_rna, grid)
    return sample_path
