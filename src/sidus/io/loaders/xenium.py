"""Load a Xenium Onboard Analysis (XOA) output."""

import re
import warnings
from collections.abc import Mapping
from functools import partial
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import Any

import dask.dataframe as dd
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import zarr
from anndata import AnnData
from dask.array import from_zarr
from geopandas import GeoDataFrame
from orjson import loads
from packaging.version import Version
from pyarrow.parquet import ParquetFile
from pyarrow.parquet import read_table as pq_read_table
from scanpy import read_10x_h5
from shapely import GeometryType, from_ragged_array
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Labels2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import (
    Affine,
    BaseTransformation,
    Identity,
    Scale,
    get_transformation,
    set_transformation,
)
from spatialdata_io.readers.xenium import cell_id_str_from_prefix_suffix_uint32
from xarray import DataTree
from zarr.storage import ZipStore

from sidus.io._utils import PathUtils
from sidus.io.loaders._images import read_ome_tiff_levels
from sidus.io.paths.sample import ERROR_MSG
from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.logging._log_constants import LOGDEFS, WARN
from sidus.logging.exceptions import AlignedImageError, XOAOutputError
from sidus.logging.warnings import _quiet_logger, sidus_warning
from sidus.shared._constants import MODALITYCONST, SIDUSCONST, SpatialDataCONST, XeniumCONST
from sidus.shared._docs import _docstring
from sidus.utils._tables import rename_table_with_sampleid
from sidus.utils.sdata_utils import sidus_element_label


def _read_boundaries(path: Path) -> GeoDataFrame:
    """Read a boundary file as one polygon per run of vertex rows sharing a ``label_id``.

    The file repeats ``cell_id`` on every vertex row, so it is read batch by batch and kept
    at each run's first row.
    """
    with ParquetFile(path) as parquet:
        columns = [XeniumCONST.LABEL_ID, XeniumCONST.VERTEX_X, XeniumCONST.VERTEX_Y]
        vertices = parquet.read(columns=columns)
        label_id = vertices[XeniumCONST.LABEL_ID].to_numpy()
        if not label_id.size:
            raise XOAOutputError(XOAOutputError.EMPTY_BOUNDARIES, path)
        starts = np.flatnonzero(np.r_[True, label_id[1:] != label_id[:-1]])
        #
        cell_ids, first_row = [], 0
        for batch in parquet.iter_batches(columns=[XeniumCONST.CELL_ID]):
            end_row = first_row + batch.num_rows
            low, high = np.searchsorted(starts, [first_row, end_row])
            cell_ids.append(batch[XeniumCONST.CELL_ID].take(starts[low:high] - first_row))
            first_row = end_row
    #
    coords = np.column_stack(
        [
            vertices[XeniumCONST.VERTEX_X].to_numpy(),
            vertices[XeniumCONST.VERTEX_Y].to_numpy(),
        ]
    )
    offsets = (np.r_[starts, label_id.size], np.arange(starts.size + 1))
    polygons = from_ragged_array(GeometryType.POLYGON, coords, offsets=offsets)
    ids = pa.table(
        {
            XeniumCONST.CELL_ID: pa.chunked_array(cell_ids),
            XeniumCONST.LABEL_ID: vertices[XeniumCONST.LABEL_ID].take(starts),
        }
    )
    return GeoDataFrame(ids.to_pandas(), geometry=polygons)


def _read_alignment(path: Path) -> Affine:
    """Read an alignment file's 3 by 3 matrix, as written, as an affine on x and y."""
    try:
        matrix = pd.read_csv(path, header=None).to_numpy(dtype=float)
    except ValueError as error:  # an empty file, ragged rows, or a value that is not a number
        raise AlignedImageError(AlignedImageError.MALFORMED_ALIGNMENT, path) from error
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or (matrix[2] != (0, 0, 1)).any()
        or np.linalg.det(matrix[:2, :2]) == 0
    ):
        raise AlignedImageError(AlignedImageError.MALFORMED_ALIGNMENT, path)
    return Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))


def _same_transformations(
    stored: Mapping[str, BaseTransformation], built: Mapping[str, BaseTransformation]
) -> bool:
    """Whether two transformation mappings list the same systems in order, by equal x-y maps.

    The comparison goes through x-y affine matrices because a store reads an image's affine
    back on the image's own axes.
    """
    xy = ("x", "y")
    return list(stored) == list(built) and all(
        np.array_equal(
            stored[name].to_affine_matrix(xy, xy), built[name].to_affine_matrix(xy, xy)
        )
        for name in built
    )


def _read_feature_names(path: Path) -> list[str]:
    """Read the sorted ``feature_name`` values of a transcripts file by row group."""
    names = set()
    with ParquetFile(path, read_dictionary=[XeniumCONST.FEATURE_NAME]) as parquet:
        for group in range(parquet.num_row_groups):
            column = parquet.read_row_group(group, columns=[XeniumCONST.FEATURE_NAME])
            for chunk in column[XeniumCONST.FEATURE_NAME].chunks:
                names.update(chunk.dictionary.to_pylist())
    return sorted(names)


def _read_feature_matrix(path: Path, *, gex_only: bool) -> AnnData:
    """Read the feature matrix, its protein counts divided by the fixed-point factor it stores.

    A file that stores no factor keeps its protein counts as written.
    """
    table = read_10x_h5(path, gex_only=gex_only)
    proteins = table.var[XeniumCONST.FEATURE_TYPES] == XeniumCONST.PROTEIN_EXPRESSION
    if not proteins.any():
        return table
    with h5py.File(path, "r") as h5:
        factor = h5.attrs.get(XeniumCONST.PROTEIN_SCALING_FACTOR)
    if factor is not None:
        # X is cells by features in CSR, so each stored value's column index is its feature
        table.X.data[proteins.to_numpy()[table.X.indices]] /= factor
    return table


def _read_cells_summary(path: Path) -> AnnData:
    """Read the cell summary's columns, its centroids into ``obsm["spatial"]``, by cell id."""
    obs = pq_read_table(path).to_pandas().set_index(XeniumCONST.CELL_ID)
    centroids = list(XeniumCONST.CENTROIDS)
    obs[XeniumCONST.SEGMENTATION_METHOD] = obs[XeniumCONST.SEGMENTATION_METHOD].astype(
        "category"
    )
    return AnnData(
        obs=obs.drop(columns=centroids),
        obsm={SpatialDataCONST.SPATIAL: obs[centroids].to_numpy()},
    )


def _read_segmentation_obs(path: Path, names: list[str]) -> pd.DataFrame:
    """Read the named ``cell_summary`` columns and the cells label image value, by cell id.

    XOA chunks ``cell_summary`` by column, so only the named columns are read.
    """
    with ZipStore(path, read_only=True) as store:
        root = zarr.open_group(store, mode="r")
        prefix, suffix = root[XeniumCONST.CELL_ID][...].T
        summary = root[XeniumCONST.CELL_SUMMARY_ARRAY]
        stored = summary.attrs[XeniumCONST.CELL_SUMMARY_NAMES]
        obs = pd.DataFrame(
            {name: summary[:, stored.index(name)] for name in names},
            index=cell_id_str_from_prefix_suffix_uint32(prefix, suffix),
        )
        polygon_cells = root[XeniumCONST.CELLS_POLYGON_CELLS][...]
    # the cells polygon at row p is painted p + 1 in the cells mask, the value its cell takes
    labels = np.zeros(len(obs), dtype=np.int64)
    labels[polygon_cells] = np.arange(1, polygon_cells.size + 1)
    obs[SIDUSCONST.CELLS_LABELS] = labels
    return obs


def _read_cells_segmentation(path: Path) -> AnnData:
    """Read the cell segmentation's ``z_level`` and cells label image value, by cell id."""
    return AnnData(obs=_read_segmentation_obs(path, [XeniumCONST.Z_LEVEL]))


def _read_cells_segmentation_with_measures(path: Path) -> AnnData:
    """Read the cell segmentation for a table without the cell summary, by cell id.

    Beside ``z_level`` and the cells label image value, it gives the areas, ``nucleus_count``,
    and centroids under the cell summary's names and dtypes, the centroids into ``obsm``.
    """
    centroids = list(XeniumCONST.CELL_SUMMARY_CENTROIDS)
    names = [
        *XeniumCONST.CELL_AREAS,
        XeniumCONST.NUCLEUS_COUNT,
        *centroids,
        XeniumCONST.Z_LEVEL,
    ]
    obs = _read_segmentation_obs(path, names)
    obs = obs.astype({XeniumCONST.NUCLEUS_COUNT: np.int64})
    return AnnData(
        obs=obs.drop(columns=centroids),
        obsm={SpatialDataCONST.SPATIAL: obs[centroids].to_numpy()},
    )


def _join_cells_table_files(parts: list[tuple[Path, AnnData]]) -> AnnData:
    """Join each file's table into a new one, ``X`` and ``var`` the first's, ``cell_id`` first.

    Every pair of files must list the same cell ids in the same order.
    """
    for (path, part), (other_path, other) in combinations(parts, 2):
        if not part.obs_names.equals(other.obs_names):
            raise XOAOutputError(XOAOutputError.CELL_ID_MISMATCH, path, other_path)
    #
    tables = [part for _, part in parts]
    obs = pd.concat([table.obs for table in tables], axis=1).rename_axis(index=None)
    obs.insert(0, XeniumCONST.CELL_ID, obs.index)
    obsm = {key: value for table in tables for key, value in table.obsm.items()}
    return AnnData(X=tables[0].X, obs=obs, var=tables[0].var, obsm=obsm)


@_docstring.interpd
class XeniumSample(PathUtils):
    """One sample's Xenium Onboard Analysis (XOA) output.

    Constructing the sample resolves its paths and reads the XOA version from the manifest,
    so an output that cannot be loaded is refused before any data is read;
    :meth:`~.XeniumSample.load_xenium` then returns the requested elements. XOA versions
    2.0.0 through major 4 are supported. A newer major version logs a warning and loads as
    an XOA 4 output.

    Args:
        %{XeniumSpatialPaths:args}s
        gex_only: Whether the cells table keeps only the gene expression features, or every
            feature of the feature matrix.
        labels_models_kwargs: Keyword arguments for
            :meth:`~spatialdata.models.Labels2DModel.parse`, applied to both label images.
            Each key replaces one of two defaults. ``chunks`` defaults to the chunking the
            masks are stored with, and ``scale_factors`` to ``[2, 2, 2, 2]``, which gives
            five levels.
        merged_key: The group of samples to concatenate and analyze together downstream,
            recorded as the table's :term:`merged_key`.
        **kwargs: Keyword arguments for :class:`~.XeniumSpatialPaths`.

    Raises:
        XOAOutputError: If the manifest holds no readable XOA version, or the version is
            below 2.0.0.
        FileNotFoundError: If ``morphology_focus`` is on and the focus directory lacks the
            first channel's file as the XOA version names it.
        AlignedImageError: If an aligned image search finds two images of one kind.
            :meth:`~.XeniumSample.load_xenium` raises it for an alignment file or an aligned
            image that cannot be read.

    %{path_io_note}s
    """

    def __init__(
        self,
        *args,
        datatype: str = MODALITYCONST.RNA_DATATYPE,
        merged_key: str = MODALITYCONST.RNA_MERGED_KEY,
        gex_only: bool = True,
        labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ) -> None:
        super().__init__()
        self.paths: XeniumSpatialPaths = XeniumSpatialPaths(*args, **kwargs)
        """The resolved paths of the sample's XOA output."""
        self._datatype = datatype
        self._merged_key = merged_key
        self._gex_only = gex_only
        self._labels_models_kwargs = labels_models_kwargs
        manifest = loads(self.paths.manifest.read_bytes())
        self.xoa_version: Version = self.__read_xoa_version(manifest)
        """The XOA version of the output."""
        self._pixel_size: float = manifest[XeniumCONST.PIXEL_SIZE]
        self._focus_file: Path | None = self.__find_focus_file()

    @property
    def coordinate_system(self) -> str:
        """The sample's coordinate system, the focus image's pixel space."""
        return f"{SIDUSCONST.SAMPLE_LABEL}_{self.paths.sampleid}"

    @property
    def pixel_scale(self) -> dict[str, Scale]:
        """The transformation from microns into :attr:`~.XeniumSample.coordinate_system`."""
        scale = 1.0 / self._pixel_size
        return {self.coordinate_system: Scale([scale, scale], axes=("x", "y"))}

    def __read_xoa_version(self, manifest: dict) -> Version:
        """Read the XOA version, a xeniumranger rerun's entry taking precedence."""
        rerun = manifest.get(XeniumCONST.XENIUM_RANGER) or {}
        raw = rerun.get(XeniumCONST.XENIUM_RANGER_VERSION) or manifest.get(
            XeniumCONST.ANALYSIS_SW_VERSION
        )
        match = re.match(XeniumCONST.XOA_VERSION_PATTERN, str(raw))
        if match is None:
            raise XOAOutputError(XOAOutputError.UNREADABLE_VERSION, self.paths.manifest, raw)
        version = Version(match[1])
        if version < Version(XeniumCONST.XOA_VERSION_FLOOR):
            raise XOAOutputError(
                XOAOutputError.UNSUPPORTED_VERSION,
                self.paths.spatial_rna,
                version,
                XeniumCONST.XOA_VERSION_FLOOR,
            )
        if version.major > XeniumCONST.XOA_MAJOR_CEILING:
            with sidus_warning():
                warnings.warn(
                    WARN.XOA_ABOVE_CEILING
                    % (version, self.paths.spatial_rna, XeniumCONST.XOA_MAJOR_CEILING),
                    UserWarning,
                    stacklevel=2,
                )
        return version

    def __find_focus_file(self) -> Path | None:
        """Find the first channel's focus file, as the XOA version names it, if requested.

        Its OME XML links the other channels' files. XOA 4 names the file by channel index and
        name, so it is matched by index alone.
        """
        focus = self.paths.morphology_focus
        if focus is None:
            return None
        spec = XeniumCONST.MORPHOLOGY_FOCUS_FILE_SPEC
        if self.xoa_version.major >= XeniumCONST.MORPHOLOGY_FOCUS_XOA4_MAJOR:
            spec = XeniumCONST.MORPHOLOGY_FOCUS_XOA4_FILE_SPEC
        pattern = focus / spec.format(index=0, name="*")
        found = self._search_default_paths([pattern])
        if found is None:
            raise FileNotFoundError(
                ERROR_MSG.format(
                    sampleid=self.paths.sampleid,
                    sample_path=self.paths.sample,
                    default_paths=[pattern],
                )
            )
        return found

    def __read_images(self) -> dict[str, DataTree]:
        """Read the requested focus image and aligned images, keyed by element label.

        An aligned image maps by identity into its kind's coordinate system and, when it has
        an alignment, first by that into :attr:`~.XeniumSample.coordinate_system`.
        """
        sampleid = self.paths.sampleid
        images = {}
        if self._focus_file is not None:
            label = sidus_element_label(sampleid, SIDUSCONST.IMAGES, sample_label=True)
            image = read_ome_tiff_levels(self._focus_file)
            images[label] = set_transformation(
                image, {self.coordinate_system: Identity()}, set_all=True
            )
        #
        for kind, (image, alignment) in self.paths.aligned_images.items():
            transformations = {}
            if alignment is not None:
                transformations[self.coordinate_system] = _read_alignment(alignment)
            own_system = sidus_element_label(sampleid, kind, sample_label=True)
            transformations[own_system] = Identity()
            label = sidus_element_label(
                sampleid, f"{SIDUSCONST.IMAGES}_{kind}", sample_label=True
            )
            images[label] = set_transformation(
                read_ome_tiff_levels(image), transformations, set_all=True
            )
        return images

    def __read_label_image(self, segmentation: Path, mask: str) -> DataTree:
        """Parse one mask of the cell segmentation, a zarr v2 zip store, into a label image."""
        array = zarr.open_array(ZipStore(segmentation, read_only=True), path=mask, mode="r")
        return Labels2DModel.parse(
            from_zarr(array),
            transformations={self.coordinate_system: Identity()},
            **{
                "chunks": array.chunks,
                "scale_factors": list(XeniumCONST.LABELS_SCALE_FACTORS),
                **self._labels_models_kwargs,
            },
        )

    def __read_label_images(self) -> dict[str, DataTree]:
        """Read the requested label images, keyed by element label."""
        masks = {
            SIDUSCONST.CELLS_LABELS: (self.paths.cells_labels, XeniumCONST.CELLS_MASK),
            SIDUSCONST.NUCLEUS_LABELS: (self.paths.nucleus_labels, XeniumCONST.NUCLEUS_MASK),
        }
        return {
            sidus_element_label(self.paths.sampleid, label, sample_label=True): (
                self.__read_label_image(segmentation, mask)
            )
            for label, (segmentation, mask) in masks.items()
            if segmentation is not None
        }

    def __read_raster_store(self) -> SpatialData:
        """Read the raster store's images and label images, quieting ome-zarr's reader log."""
        with _quiet_logger(LOGDEFS.OME_ZARR_READER_LOGGER):
            return read_zarr(
                self.paths.raster_store,
                selection=(SpatialDataCONST.IMAGES, SpatialDataCONST.LABELS),
            )

    def __store_rasters(self, rasters: SpatialData) -> SpatialData:
        """Write the rasters the raster store lacks and return the store's copy of each.

        A raster the store holds is trusted by element label for its pixels only: it takes the
        built raster's transformations, which are written to the store where they differ. With
        the store off, or no raster requested, ``rasters`` is returned as given.
        """
        store = self.paths.raster_store
        names = [name for _, name, _ in rasters.gen_elements()]
        if store is None or not names:
            return rasters
        if not store.exists():
            rasters.write(store)
        #
        stored = self.__read_raster_store()
        missing = [name for name in names if name not in stored]
        if missing:
            for name in missing:
                stored[name] = rasters[name]
            stored.write_element(missing)
            stored = self.__read_raster_store()
        #
        for name in names:
            built = get_transformation(rasters[name], get_all=True)
            written = get_transformation(stored[name], get_all=True)
            set_transformation(stored[name], built, set_all=True)
            if not _same_transformations(written, built):
                stored.write_transformations(name)
        return stored.subset(names)

    def __read_shapes(self) -> dict[str, GeoDataFrame]:
        """Read the requested cell and nucleus boundaries, keyed by element label."""
        boundaries = {}
        if self.paths.cells_boundaries is not None:
            cells = _read_boundaries(self.paths.cells_boundaries)
            boundaries[SIDUSCONST.CELLS_BOUNDARIES] = cells.set_index(
                XeniumCONST.CELL_ID
            ).drop(columns=XeniumCONST.LABEL_ID)
        if self.paths.nucleus_boundaries is not None:
            nuclei = _read_boundaries(self.paths.nucleus_boundaries)
            boundaries[SIDUSCONST.NUCLEUS_BOUNDARIES] = nuclei.set_index(
                XeniumCONST.LABEL_ID
            ).rename_axis(XeniumCONST.LABEL_INDEX)
        return {
            sidus_element_label(self.paths.sampleid, label, sample_label=True): (
                ShapesModel.parse(frame, transformations=self.pixel_scale)
            )
            for label, frame in boundaries.items()
        }

    def __read_points(self) -> dict[str, dd.DataFrame]:
        """Read the requested transcripts, lazily and whole, keyed by element label.

        The columns are renamed and ordered here because the parse keeps the input order only
        when it renames nothing.
        """
        if self.paths.transcripts is None:
            return {}
        frame = dd.read_parquet(self.paths.transcripts)
        frame = frame.rename(columns=XeniumCONST.TRANSCRIPTS_COORDINATES)
        leading = [
            *XeniumCONST.TRANSCRIPTS_COORDINATES.values(),
            XeniumCONST.FEATURE_NAME,
            XeniumCONST.CELL_ID,
        ]
        rest = [column for column in frame.columns if column not in leading]
        frame = frame[[*leading, *rest]]
        frame[XeniumCONST.FEATURE_NAME] = frame[XeniumCONST.FEATURE_NAME].astype(
            pd.CategoricalDtype(_read_feature_names(self.paths.transcripts))
        )
        #
        label = sidus_element_label(
            self.paths.sampleid, SIDUSCONST.TRANSCRIPTS, sample_label=True
        )
        return {
            label: PointsModel.parse(
                frame,
                feature_key=XeniumCONST.FEATURE_NAME,
                instance_key=XeniumCONST.CELL_ID,
                sort=True,
                transformations=self.pixel_scale,
            )
        }

    def __annotation_target(self, table: AnnData) -> tuple[str | None, str | None]:
        """Return the first loaded cell element the table can annotate and its instance key.

        Both are ``None`` when no such element is loaded.
        """
        targets = (
            (self.paths.cells_boundaries, SIDUSCONST.CELLS_BOUNDARIES, XeniumCONST.CELL_ID),
            (self.paths.cells_labels, SIDUSCONST.CELLS_LABELS, SIDUSCONST.CELLS_LABELS),
        )
        for path, label, instance_key in targets:
            if path is not None and instance_key in table.obs:
                region = sidus_element_label(self.paths.sampleid, label, sample_label=True)
                return region, instance_key
        return None, None

    def __read_tables(self) -> dict[str, AnnData]:
        """Read the cells table from the cells table files present, under its default name.

        Without the cell summary, the cell segmentation gives the measures in its place.
        """
        read_segmentation = _read_cells_segmentation
        if self.paths.cells_summary is None:
            read_segmentation = _read_cells_segmentation_with_measures
        readers = (
            (self.paths.cells_table, partial(_read_feature_matrix, gex_only=self._gex_only)),
            (self.paths.cells_summary, _read_cells_summary),
            (self.paths.cells_segmentation, read_segmentation),
        )
        parts = [(path, read(path)) for path, read in readers if path is not None]
        if not parts:
            return {}
        table = _join_cells_table_files(parts)
        #
        region, instance_key = self.__annotation_target(table)
        region_key = None
        if region is not None:
            region_key = TableModel.REGION_KEY
            table.obs[region_key] = pd.Categorical.from_codes(
                np.zeros(table.n_obs, dtype=np.int8), categories=[region]
            )
        table = TableModel.parse(
            table, region=region, region_key=region_key, instance_key=instance_key
        )
        return {SpatialDataCONST.TABLE_ID: table}

    def load_xenium(self) -> SpatialData:
        """Load the requested elements of the XOA output.

        Returns:
            The requested elements of the XOA output.

        Raises:
            XOAOutputError: If the cells table files disagree on their cell ids, or a
                requested boundary file holds no polygons.
            AlignedImageError: If an alignment file holds no 3 by 3 affine matrix with an
                invertible linear part, or an aligned image is neither interleaved RGB nor
                channel-first.
        """
        rasters = self.__store_rasters(
            SpatialData(images=self.__read_images(), labels=self.__read_label_images())
        )
        sdata = SpatialData(
            images=rasters.images,
            labels=rasters.labels,
            points=self.__read_points(),
            shapes=self.__read_shapes(),
            tables=self.__read_tables(),
        )
        if sdata.tables:
            rename_table_with_sampleid(
                sdata,
                table_name=SpatialDataCONST.TABLE_ID,
                sampleid=self.paths.sampleid,
                datatype=self._datatype,
                modality=MODALITYCONST.XENIUM_MODALITY_ID,
                merged_key=self._merged_key,
                sample_label=True,
            )
        return sdata


@_docstring.interpd
def load_xenium(*args, datatype: str = MODALITYCONST.RNA_DATATYPE, **kwargs) -> SpatialData:
    """Load one sample's Xenium Onboard Analysis (XOA) output as a SpatialData.

    XOA versions 2.0.0 through major 4 are supported. A newer major version logs a warning
    and loads as an XOA 4 output.

    By default the cells table, the cell boundaries, and the focus image load, and the raster
    store is on. Each other element loads when its keyword is on.

    With ``morphology_focus`` on, the focus image loads as ``sampleid_<id>_image``, mapped by
    identity into the sample's coordinate system ``sampleid_<id>``. Its levels are the pyramid
    levels its OME-TIFF stores, read lazily, so a coarse read never decodes full resolution.
    It holds every channel the output stores, one for a DAPI-only output and four for a
    segmentation-kit output, under the channel names its files carry.

    With ``aligned_images`` on, each aligned H&E, IF, or IHC image loads as
    ``sampleid_<id>_image_<kind>`` from the levels its OME-TIFF stores, an interleaved RGB
    image under the channels ``r``, ``g``, and ``b`` and a channel-first image under the
    channel names its file carries. It maps by identity into a coordinate system of its own,
    ``sampleid_<id>_<kind>``. An image with an alignment file also maps into
    ``sampleid_<id>``, listed first, so it overlays the cells: the file's 3 by 3 matrix is
    stored as written, as the affine from the image's pixels to the focus image's pixels.
    Xenium Explorer's pixel-origin convention is unverified, so this placement may be off by
    an amount not bounded here, in the sample's pixels; on 10x's public breast cancer H&E
    image the error can reach 1.35 pixels. An image without an alignment file loads
    unregistered, in its own coordinate system alone.

    With ``raster_store`` on, the default, the requested images and label images are returned
    from the raster store, so later full-resolution reads are faster. A load writes the
    requested rasters the store lacks and returns only the rasters it requests. The store
    holds rasters only, and an aligned image takes the transformations its files give on every
    load.

    With ``transcripts`` on, the transcripts load lazily as the points
    ``sampleid_<id>_transcripts``: every row and column of *transcripts.parquet*, with
    ``feature_name`` categorical. A transcript outside every cell keeps the ``cell_id``
    ``"UNASSIGNED"``, and ``cell_id`` is the only link to the cells table.

    With ``cells_table`` on, the cells table loads as ``sampleid_<id>_rna`` from the cells
    table files found, one row per cell named by its ``cell_id``. The
    *cell_feature_matrix.h5* feature matrix gives the counts of each feature, protein counts
    divided by the fixed-point scaling factor the file stores; a file that stores none keeps
    them as written. The *cells.parquet* cell summary gives its columns and the centroids in
    ``obsm["spatial"]``. The *cells.zarr.zip* cell segmentation gives ``z_level`` and the
    cell's value in the cells label image as ``cells_labels``, and gives the areas,
    ``nucleus_count``, and the centroids when there is no cell summary. Without the feature
    matrix the table holds the other files' columns and no features. The table annotates the
    first of these elements that is loaded: the cell boundaries, keyed by ``cell_id``, then
    the cells label image, keyed by ``cells_labels`` if the table was built with the cell
    segmentation. Otherwise the table annotates no element.

    Args:
        %{XeniumSample:args}s
        datatype: The data type of the sample; ``"rna"`` is the only option.
        **kwargs: Keyword arguments for :class:`~.XeniumSample`.

    Returns:
        The requested elements of the XOA output.

    Raises:
        ValueError: If ``datatype`` is not ``"rna"``.
        FileNotFoundError: If the manifest is missing, a requested element or explicit path
            does not exist, a search finds no cells table file or aligned image, or
            ``morphology_focus`` is on and the focus directory lacks the first channel's file.
        InvalidInputPathError: If ``cells_table``, ``aligned_images``, or ``raster_store``
            is neither a bool nor a path.
        XOAOutputError: If the manifest holds no readable XOA version, if the version is
            below 2.0.0, if the cells table files disagree on their cell ids, or if a
            requested boundary file holds no polygons.
        AlignedImageError: If an aligned image search finds two images of one kind, an
            alignment file holds no 3 by 3 affine matrix with an invertible linear part, or an
            aligned image is neither interleaved RGB nor channel-first.

    %{path_io_note}s
    """
    if datatype == MODALITYCONST.RNA_DATATYPE:
        return XeniumSample(*args, datatype=datatype, **kwargs).load_xenium()
    msg = f"{datatype} not valid"
    raise ValueError(msg)
