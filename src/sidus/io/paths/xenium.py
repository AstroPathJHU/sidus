"""Reference paths for the xenium spatial rna data."""

import re
import warnings
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import MappingProxyType

from orjson import loads
from packaging.version import Version

from sidus.io.paths.sample import SampleSpatialPaths
from sidus.logging._log_constants import WARN
from sidus.logging.exceptions import (
    AlignedImageError,
    ElementPathNotFoundError,
    InvalidInputPathError,
    XOAOutputError,
)
from sidus.logging.warnings import sidus_warning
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

    The XOA version is read from the manifest at construction. XOA versions 2.0.0 through
    major 4 are supported, and a newer major version logs a warning.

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
        cells_labels: Whether to load the cells label image, ``sampleid_<id>_cells_labels``,
            from *cells.zarr.zip* in :term:`spatial_rna`.
        nucleus_labels: Whether to load the nucleus label image,
            ``sampleid_<id>_nucleus_labels``, from *cells.zarr.zip* in :term:`spatial_rna`.
        morphology_focus: Whether to load the focus image from the *morphology_focus*
            directory in :term:`spatial_rna`. The directory holds the first channel's file
            under the name the XOA version gives it, *morphology_focus_0000.ome.tif* or, from
            XOA 4, *ch0000_<name>.ome.tif*.
        aligned_images: The images aligned to the sample. ``True`` searches the top level of
            :term:`spatial_rna`, and a directory is searched in its place. A search
            recognises three kinds by file name, ``*_he_image``, ``*_if_image``, and
            ``*_ihc_image``, each ending *.ome.tif* or *.ome.tiff*. The kind names the image,
            loaded as ``sampleid_<id>_image_<kind>``, and its own coordinate system,
            ``sampleid_<id>_<kind>``. An image's alignment file sits beside it, named as the
            image with that ending replaced by *alignment.csv*, as *x_he_image.ome.tif* pairs
            with *x_he_imagealignment.csv*; an image without one is unregistered. ``False``
            turns aligned images off.
        aligned_images_kwargs_io: Explicit aligned images, keyed by kind, any lowercase name.
            Each entry maps ``"image"`` to the image file and, optionally, ``"alignment"`` to
            its alignment file, which is otherwise found beside the image by name. Each path,
            absolute or relative to the :term:`sample_path`, replaces the search for its kind
            while ``aligned_images`` is on.
        raster_store: The zarr store the loaded images and label images are written to and
            read back from, for faster reads. ``True`` uses *spatial_data.zarr* in
            :term:`spatial_rna`; a path, absolute or relative to :term:`spatial_rna`, names
            the store; ``False`` reads the rasters from the XOA output and writes nothing.
            The loader creates the store on its first write. A raster the store holds is
            used as found, so delete a stale store by hand.
        **kwargs: Keyword arguments for :class:`~.SampleSpatialPaths`.

    Raises:
        FileNotFoundError: If the manifest is missing, if a requested element or explicit
            path does not exist, if ``cells_table`` is on and no cells table file is found, if
            ``morphology_focus`` is on and the focus directory lacks the first channel's file,
            or if ``aligned_images`` is on and no aligned image is found or pinned.
        XOAOutputError: If the manifest holds no readable XOA version, or the version is
            below 2.0.0.
        InvalidInputPathError: If ``cells_table``, ``aligned_images``, or ``raster_store``
            is neither a bool nor a path.
        AlignedImageError: If an aligned image search finds two images of one kind.

    %{path_io_note}s
    """

    spatial_rna: Path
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
    """The first channel's focus file, which links the other channels' files, or ``None``."""
    aligned_images: dict[str, tuple[Path, Path | None]]
    """The aligned images by kind, each an ``(image, alignment)`` pair of files."""
    cells_table_kwargs_io: InitVar[dict[str, Path | str]]
    """The keyword arguments for the cells table I/O."""
    aligned_images_kwargs_io: InitVar[dict[str, dict[str, Path | str]]]
    """The keyword arguments for the aligned images I/O."""
    raster_store: Path | None
    """The raster store, or ``None`` when it is off."""
    manifest: dict = field(init=False)
    """The *experiment.xenium* manifest of the XOA output."""
    xoa_version: Version = field(init=False)
    """The XOA version of the output, a xeniumranger rerun's taking precedence."""

    def __init__(
        self,
        *args,
        spatial_rna: Path | str | None = None,
        cells_table: Path | str | bool = True,
        cells_boundaries: Path | str | bool = True,
        nucleus_boundaries: Path | str | bool = False,
        transcripts: Path | str | bool = False,
        cells_labels: bool = False,
        nucleus_labels: bool = False,
        morphology_focus: bool = True,
        aligned_images: Path | str | bool = False,
        cells_table_kwargs_io: Mapping[str, Path | str] = MappingProxyType({}),
        aligned_images_kwargs_io: Mapping[str, Mapping[str, Path | str]] = MappingProxyType(
            {}
        ),
        raster_store: Path | str | bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        #
        self.spatial_rna = spatial_rna
        self._manifest = self.__validate_spatial_rna_args(
            XeniumCONST.XENIUM_SPECS, input_path=True
        )
        self.manifest = loads(self._manifest.read_bytes())
        self.xoa_version = self._check_xoa_version()
        #
        for value in (cells_table, aligned_images, raster_store):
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
        self.morphology_focus = self.__resolve_focus_file(morphology_focus=morphology_focus)
        self.aligned_images = self.__resolve_aligned_images(
            aligned_images=aligned_images, kwargs_io=aligned_images_kwargs_io
        )
        self.raster_store = self.__resolve_raster_store(raster_store=raster_store)

    @property
    def spatial_rna(self) -> Path:
        """The full path to the spatial rna data folder.

        By default the path is built as ":attr:`~.SampleSpatialPaths.sample`/spatial_rna".
        Use the input variable ``spatial_rna`` to modify the value, see :term:`spatial_rna`
        for more details.
        """
        return self._spatial_rna

    @spatial_rna.setter
    def spatial_rna(self, value: Path | str | None) -> None:
        self._spatial_rna = self._validate_element_args(
            PathCONST.SPATIAL_RNA, self._append_sample_path, input_path=value
        )

    @property
    def pixel_size(self) -> float:
        """The size of a pixel in microns."""
        return self.manifest[XeniumCONST.PIXEL_SIZE]

    def _check_xoa_version(self) -> Version:
        """Read the XOA version, a xeniumranger rerun's entry taking precedence."""
        rerun = self.manifest.get(XeniumCONST.XENIUM_RANGER) or {}
        raw = rerun.get(XeniumCONST.XR_VERSION) or self.manifest.get(
            XeniumCONST.ANALYSIS_SW_VERSION
        )
        match = re.match(XeniumCONST.XOA_VERSION_PATTERN, str(raw))
        #
        if match is None:
            raise XOAOutputError(XOAOutputError.UNREADABLE_VERSION, self._manifest, raw)
        #
        version = Version(match[1])
        #
        if version < Version(XeniumCONST.XOA_VERSION_FLOOR):
            raise XOAOutputError(
                XOAOutputError.UNSUPPORTED_VERSION,
                self.spatial_rna,
                version,
                XeniumCONST.XOA_VERSION_FLOOR,
            )
        #
        if version.major > XeniumCONST.XOA_MAJOR_CEILING:
            msg = WARN.XOA_ABOVE_CEILING % (
                version,
                self.spatial_rna,
                XeniumCONST.XOA_MAJOR_CEILING,
            )
            with sidus_warning():
                warnings.warn(msg, UserWarning, stacklevel=2)
        #
        return version

    @staticmethod
    def __find_alignment(image: Path) -> Path | None:
        """Return the alignment file named after ``image`` beside it, or ``None``."""
        for ending in XeniumCONST.ALIGNED_SUFFIXES:
            if image.name.endswith(ending):
                alignment = image.with_name(
                    image.name.removesuffix(ending) + XeniumCONST.ALIGNMENT
                )
                return alignment if alignment.is_file() else None
        return None

    def __append_spatial_rna_path(self, value: Path | str) -> Path:
        """Returns the :attr:`~.XeniumSpatialPaths.spatial_rna` path with ``value`` appended."""
        return self.spatial_rna.joinpath(value)

    def __validate_spatial_rna_args(
        self, default: Path | str, *, input_path: Path | str | bool
    ) -> Path | None:
        """Resolve an element flag whose default name lives in ``spatial_rna``."""
        return self._validate_element_args(
            defaults=default,
            append_to_method=self.__append_spatial_rna_path,
            input_path=input_path,
        )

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
        search_dirs, pins = [self.spatial_rna], {}
        if cells_table is not True:
            path = self._resolve_sample_path(cells_table)
            if path.is_dir():
                search_dirs = [path]
            else:
                search_dirs.insert(0, path.parent)
                pins[XeniumCONST.CELLS_TABLE] = path
        pins |= {role: self._resolve_sample_path(pin) for role, pin in kwargs_io.items()}
        #
        candidates = {
            role: [folder.joinpath(name) for folder in search_dirs]
            for role, name in XeniumCONST.CELLS_TABLE_FILES.items()
        }
        files = tuple(
            pins.get(role) or self._search_default_paths(paths)
            for role, paths in candidates.items()
        )
        if not any(files):
            raise ElementPathNotFoundError(self.sampleid, self.sample, *candidates.values())
        return files

    def __resolve_focus_file(self, *, morphology_focus: bool) -> Path | None:
        """Resolve the first channel's focus file, named as the XOA version names it.

        Its OME XML links the other channels' files. XOA 4 names the file by channel index and
        name, so it is matched by index alone.
        """
        spec = XeniumCONST.MORPHOLOGY_FOCUS_FILE_SPEC
        if self.xoa_version.major >= XeniumCONST.MORPHOLOGY_FOCUS_XOA4_MAJOR:
            spec = XeniumCONST.MORPHOLOGY_FOCUS_XOA4_FILE_SPEC
        return self.__validate_spatial_rna_args(
            Path(XeniumCONST.MORPHOLOGY_FOCUS_SPEC, spec.format(index=0, name="*")),
            input_path=morphology_focus,
        )

    def __resolve_aligned_images(
        self,
        *,
        aligned_images: Path | str | bool,
        kwargs_io: Mapping[str, Mapping[str, Path | str]],
    ) -> dict[str, tuple[Path, Path | None]]:
        """Resolve each kind's image and alignment file, a pin replacing that kind's search."""
        if aligned_images is False:
            return {}
        folder = (
            self.spatial_rna
            if aligned_images is True
            else self._resolve_sample_path(aligned_images)
        )
        #
        candidates = {
            kind: [
                folder.joinpath(
                    XeniumCONST.ALIGNED_IMAGE_SPEC.format(kind=kind, ending=ending)
                )
                for ending in XeniumCONST.ALIGNED_SUFFIXES
            ]
            for kind in XeniumCONST.ALIGNED_IMAGE_KINDS
            if kind not in kwargs_io
        }
        resolved = {}
        for kind, patterns in candidates.items():
            images = [image for pattern in patterns for image in folder.glob(pattern.name)]
            if len(images) > 1:
                raise AlignedImageError(folder, kind, images)
            if images:
                resolved[kind] = (images[0], self.__find_alignment(images[0]))
        #
        for kind, pin in kwargs_io.items():
            image = self._resolve_sample_path(pin[XeniumCONST.ALIGNED_IMAGE_KEY])
            pinned = pin.get(XeniumCONST.ALIGNMENT_KEY)
            alignment = (
                self._resolve_sample_path(pinned) if pinned else self.__find_alignment(image)
            )
            resolved[kind] = (image, alignment)
        #
        if not resolved:
            raise ElementPathNotFoundError(self.sampleid, self.sample, *candidates.values())
        return resolved

    def __resolve_raster_store(self, *, raster_store: Path | str | bool) -> Path | None:
        """Resolve the raster store against ``spatial_rna``; the store need not exist."""
        if raster_store is False:
            return None
        return self._resolve_relative_path(
            XeniumCONST.SDATA_ZARR_STORE if raster_store is True else raster_store,
            self.__append_spatial_rna_path,
        )
