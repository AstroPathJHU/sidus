"""Reference paths for the xenium spatial rna data."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from sidus.io.paths.sample import ERROR_MSG, SampleSpatialPaths
from sidus.logging.exceptions import InvalidInputPathError
from sidus.shared._constants import XeniumCONST
from sidus.shared._constants.pathconst import PathCONST
from sidus.shared._docs import _docstring


@_docstring.interpd
@dataclass(init=False)
class XeniumSpatialPaths(SampleSpatialPaths):
    """Paths to the Xenium Onboard Analysis (XOA) output of a single sample.

    Every element is resolved at construction to a path, or to ``None`` when it is turned
    off, so a missing file is reported before any data is read. Default locations are file
    and directory names inside :attr:`~.XeniumSpatialPaths.spatial_rna`, the folder that
    holds the XOA output. A path given to an element argument is absolute or relative to the
    :term:`sample_path`, and a relative ``raster_store`` is relative to the
    :attr:`~.XeniumSpatialPaths.spatial_rna` folder.

    Args:
        %{SampleSpatialPaths:args}s
        spatial_rna: The folder holding the XOA output, absolute or relative to the
            :term:`sample_path`. Defaults to ":term:`sample_path`/spatial_rna", see
            :term:`spatial_rna`. It must contain the *experiment.xenium* manifest.
        cells_table: The cells table files: the *cell_feature_matrix.h5* feature matrix, the
            *cells.parquet* cell summary, and the *cells.zarr.zip* cell segmentation.
            ``True`` searches :term:`spatial_rna` for those names. A directory is the only
            folder searched. A file is the feature matrix, and the other two files are
            searched in its directory and then in :term:`spatial_rna`. ``False`` turns all
            three off. A file that a search does not find is ``None``.
        cells_table_kwargs_io: Explicit cells table files, keyed by ``"cells_table"``,
            ``"cells_summary"``, or ``"cells_segmentation"``. Each path, absolute or relative
            to the :term:`sample_path`, replaces the search for its file while
            ``cells_table`` is on.
        cells_boundaries: The cell boundaries file, loaded as the
            ``sampleid_<sampleid>_cells_boundaries`` shapes, one polygon per cell indexed by
            its string ``cell_id``. ``True`` uses *cell_boundaries.parquet* in
            :term:`spatial_rna`; a path names the file.
        nucleus_boundaries: The nucleus boundaries file, loaded as the
            ``sampleid_<sampleid>_nucleus_boundaries`` shapes, one polygon per nucleus indexed
            by its integer ``label_index``, the nucleus label image's value, with its cell's
            ``cell_id`` as a column. ``True`` uses *nucleus_boundaries.parquet* in
            :term:`spatial_rna`; a path names the file.
        transcripts: The transcripts file. ``True`` uses *transcripts.parquet* in
            :term:`spatial_rna`; a path names the file.
        cells_labels: Whether to load the cells label image from *cells.zarr.zip* in
            :term:`spatial_rna`.
        nucleus_labels: Whether to load the nucleus label image from *cells.zarr.zip* in
            :term:`spatial_rna`.
        morphology_focus: Whether to load the focus image from the *morphology_focus*
            directory in :term:`spatial_rna`.
        aligned_images: Whether to load the images aligned to the sample.
        raster_store: The zarr store that holds the loaded images and label images for
            faster reads. ``True`` uses *spatial_data.zarr* in :term:`spatial_rna`; a
            relative path is resolved against :term:`spatial_rna`; ``False`` turns the store
            off. The loader creates the store on its first write.
        **kwargs: Keyword arguments for :class:`.SampleSpatialPaths`.

    Raises:
        FileNotFoundError: If the manifest is missing, if a requested element or explicit
            path does not exist, or if ``cells_table`` is on and no cells table file is
            found.
        InvalidInputPathError: If ``cells_table`` or ``raster_store`` is neither a bool
            nor a path.

    %{path_io_note}s
    """

    spatial_rna: Path
    manifest: Path
    """The *experiment.xenium* manifest of the XOA output."""
    cells_table: Path | None
    """The feature matrix of the cells table, or ``None``."""
    cells_summary: Path | None
    """The cell summary of the cells table, or ``None``."""
    cells_segmentation: Path | None
    """The cell segmentation of the cells table, or ``None``."""
    cells_boundaries: Path | None
    """The cell boundaries file, or ``None``."""
    nucleus_boundaries: Path | None
    """The nucleus boundaries file, or ``None``."""
    transcripts: Path | None
    """The transcripts file, or ``None``."""
    cells_labels: Path | None
    """The segmentation store holding the cells label image, or ``None``."""
    nucleus_labels: Path | None
    """The segmentation store holding the nucleus label image, or ``None``."""
    morphology_focus: Path | None
    """The focus image directory, or ``None``."""
    aligned_images: bool
    """Whether the images aligned to the sample are loaded."""
    raster_store: Path | None
    """The raster store, or ``None`` when it is off."""

    def __init__(
        self,
        *args,
        spatial_rna: Path | str | None = None,
        cells_table: Path | str | bool = True,
        cells_table_kwargs_io: Mapping[str, Path | str] = MappingProxyType({}),
        cells_boundaries: Path | str | bool = True,
        nucleus_boundaries: Path | str | bool = False,
        transcripts: Path | str | bool = False,
        cells_labels: bool = False,
        nucleus_labels: bool = False,
        morphology_focus: bool = True,
        aligned_images: bool = False,
        raster_store: Path | str | bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        #
        self.spatial_rna = spatial_rna
        self.manifest = self.__validate_spatial_rna_args(
            XeniumCONST.XENIUM_SPECS, input_path=True
        )
        #
        for value in (cells_table, raster_store):
            if not isinstance(value, bool | Path | str):
                raise InvalidInputPathError(value)
        self.cells_table, self.cells_summary, self.cells_segmentation = (
            self.__resolve_cells_table_files(
                cells_table=cells_table, kwargs_io=cells_table_kwargs_io
            )
        )
        self.cells_boundaries = self.__validate_spatial_rna_args(
            XeniumCONST.CELLS_BOUNDARIES_SPEC, input_path=cells_boundaries
        )
        self.nucleus_boundaries = self.__validate_spatial_rna_args(
            XeniumCONST.NUCLEUS_BOUNDARIES_SPEC, input_path=nucleus_boundaries
        )
        self.transcripts = self.__validate_spatial_rna_args(
            XeniumCONST.TRANSCRIPTS_SPEC, input_path=transcripts
        )
        self.cells_labels = self.__validate_spatial_rna_args(
            XeniumCONST.CELLS_SEGMENTATION_SPEC, input_path=cells_labels
        )
        self.nucleus_labels = self.__validate_spatial_rna_args(
            XeniumCONST.CELLS_SEGMENTATION_SPEC, input_path=nucleus_labels
        )
        self.morphology_focus = self.__validate_spatial_rna_args(
            XeniumCONST.MORPHOLOGY_FOCUS_SPEC, input_path=morphology_focus
        )
        self.aligned_images = aligned_images
        self.raster_store = self.__resolve_raster_store(raster_store=raster_store)

    @property
    def spatial_rna(self) -> Path:
        """The full path to the spatial rna data folder.

        By default the path is built as
        ":attr:`~.SampleSpatialPaths.sample`/spatial_rna". Use the input
        variable ``spatial_rna`` to modify the value, see
        :term:`spatial_rna` for more details.
        """
        return self._spatial_rna

    @spatial_rna.setter
    def spatial_rna(self, value: Path | str | None) -> None:
        #
        if value is not None:
            self._spatial_rna = self._resolve_relative_path(
                value, self._append_sample_path, validate=True
            )
        else:
            self._spatial_rna = self._append_sample_path(PathCONST.SPATIAL_RNA)

    def __append_spatial_rna_path(self, value: Path | str) -> Path:
        """Return a new path with ``value`` appended.

        Appends to the :attr:`~.XeniumSpatialPaths.spatial_rna` path.

        Args:
            value: the value to append the path with
        """
        return self.spatial_rna.joinpath(value)

    def __validate_spatial_rna_args(
        self, default: str, *, input_path: Path | str | bool
    ) -> Path | None:
        """Resolve an element flag whose default name lives in ``spatial_rna``."""
        return self._validate_element_args(
            defaults=default,
            append_to_method=self.__append_spatial_rna_path,
            input_path=input_path,
        )

    def __resolve_raster_store(self, *, raster_store: Path | str | bool) -> Path | None:
        """Resolve the raster store against ``spatial_rna``; the store need not exist."""
        if raster_store is False:
            return None
        if raster_store is True:
            raster_store = XeniumCONST.SDATA_ZARR_STORE
        return self._resolve_relative_path(raster_store, self.__append_spatial_rna_path)

    def __resolve_cells_table_files(
        self, *, cells_table: Path | str | bool, kwargs_io: Mapping[str, Path | str]
    ) -> tuple[Path | None, Path | None, Path | None]:
        """Resolve the feature matrix, cell summary, and cell segmentation paths.

        Each file is its ``kwargs_io`` pin, else the explicit matrix file, else the first
        match of its default name in the search directories, else ``None``.
        """
        if cells_table is False:
            return None, None, None
        #
        search_dirs = [self.spatial_rna]
        explicit = {}
        if isinstance(cells_table, Path | str):
            path = self._resolve_relative_path(
                cells_table, self._append_sample_path, validate=True
            )
            if path.is_dir():
                search_dirs = [path]
            else:
                search_dirs = [path.parent, self.spatial_rna]
                explicit[XeniumCONST.CELLS_TABLE] = path
        #
        for role, pin in kwargs_io.items():
            explicit[role] = self._resolve_relative_path(
                pin, self._append_sample_path, validate=True
            )
        #
        files = tuple(
            (
                explicit[role]
                if role in explicit
                else self._search_default_paths([folder / name for folder in search_dirs])
            )
            for role, name in XeniumCONST.CELLS_TABLE_FILES.items()
        )
        #
        if not any(files):
            searched = [
                folder / name
                for folder in search_dirs
                for name in XeniumCONST.CELLS_TABLE_FILES.values()
            ]
            raise FileNotFoundError(
                ERROR_MSG.format(
                    sampleid=self.sampleid, sample_path=self.sample, default_paths=searched
                )
            )
        return files
