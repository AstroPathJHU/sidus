"""Reference paths for the xenium spatial rna data."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from sidus.io.paths.sample import SampleSpatialPaths
from sidus.shared._constants import XeniumCONST
from sidus.shared._constants.pathconst import PathCONST
from sidus.shared._docs import _docstring


@_docstring.interpd
@dataclass(init=False)
class XeniumSpatialPaths(SampleSpatialPaths):
    """Base class for spatial RNA sequencing paths of a single sample.

    Input paths are held in class properties for easier downstream referencing
    with default locations defined relative to the input argument
    :term:`sample_path` and :term:`sampleid`.The code assumes that the RNA data
    is in a 'spatial_rna' subdirectory of the :term:`sample_path`. This
    location can be modified by the :term:`spatial_rna` argument.

    Args:
        %{SampleSpatialPaths:args}s
        spatial_rna: The path to the spatial rna data
            folder. This defaults to ":term:`sample_path`/spatial_rna",
            see :term:`spatial_rna` for more details.
        cells_boundaries: The path to the cell boundaries data or, if the
            standard directory structure is used, a boolean value.
        nucleus_boundaries: The path to the nucleus boundaries data or, if the
            standard directory structure is used, a boolean value.
        cells_labels: Whether to load the cell labels data. If set to ``True``,
            the code will look for the file "cells.zarr.zip" in the
            :term:`spatial_rna` directory.
        nucleus_labels: Whether to load the nucleus labels data. If set to
            ``True``, the code will look for the file "cells.zarr.zip" in the
            :term:`spatial_rna` directory.
        transcripts: The path to the transcripts data or, if the standard
            directory structure is used, a boolean value. If set to ``True``,
            the code will look for the file "transcripts.parquet" in the
            :term:`spatial_rna` directory.
        morphology_focus: Whether to focus on morphology data when loading
            the spatial data. Defaults to ``True``.
        aligned_images: Whether to load the aligned images. Defaults to
            ``True``.
        cells_table: Whether to load the cells table. If set to ``True``, the
            code will look for the file "cells_table.parquet" in the
            :term:`spatial_rna` directory.
        imread_kwargs: Keyword arguments for the image reading function. Passed
            to :func:`spatialdata_io.xenium`.
        image_models_kwargs: Keyword arguments for the image models. Passed
            to :func:`spatialdata_io.xenium`.
        labels_models_kwargs: Keyword arguments for the labels models. Passed
            to :func:`spatialdata_io.xenium`.
        **kwargs: Keyword arguments for :class:`.SampleSpatialPaths`.


    %{path_io_note}s
    """

    spatial_rna: Path
    cells_boundaries: Path | None
    nucleus_boundaries: Path | None
    cells_labels: bool
    nucleus_labels: bool
    transcripts: bool
    morphology_focus: InitVar[bool]
    aligned_images: InitVar[bool]
    cells_table: bool
    #
    imread_kwargs: InitVar[Mapping[str, Any]]
    image_models_kwargs: InitVar[Mapping[str, Any]]
    labels_models_kwargs: Mapping[str, Any] = field(default_factory=MappingProxyType({}))
    create_image_backing: bool
    spatial_io_kwargs: Mapping[str, Any] = field(default_factory=MappingProxyType({}))
    """
    kwargs passed to :func:`spatialdata_io.xenium`.
    """

    def __init__(
        self,
        *args,
        spatial_rna: Path | str | None = None,
        cells_boundaries: Path | str | bool | None = False,
        nucleus_boundaries: Path | str | bool | None = False,
        cells_labels: bool = False,
        nucleus_labels: bool = False,
        transcripts: bool = False,
        morphology_focus: bool = True,
        aligned_images: bool = True,
        cells_table: bool = False,
        imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
        image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
        labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
        create_image_backing: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        #
        self.spatial_rna = spatial_rna
        #
        self.cells_boundaries = self._validate_element_args(
            defaults=XeniumCONST.CELLS_BOUNDARIES_SPEC,
            append_to_method=self.__append_spatial_rna_path,
            input_path=cells_boundaries,
        )
        self.nucleus_boundaries = self._validate_element_args(
            defaults=XeniumCONST.NUCLEUS_BOUNDARIES_SPEC,
            append_to_method=self.__append_spatial_rna_path,
            input_path=nucleus_boundaries,
        )
        self.transcripts = self._validate_element_args(
            defaults=XeniumCONST.TRANSCRIPTS_SPEC,
            append_to_method=self.__append_spatial_rna_path,
            input_path=transcripts,
        )
        #
        self.cells_labels = cells_labels
        self.nucleus_labels = nucleus_labels
        self.cells_table = cells_table
        self.labels_models_kwargs = labels_models_kwargs
        self.create_image_backing = create_image_backing
        #
        self.spatial_io_kwargs = {
            "morphology_focus": morphology_focus,
            "aligned_images": aligned_images,
            "imread_kwargs": imread_kwargs,
            "image_models_kwargs": image_models_kwargs,
        }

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

    @property
    def xenium_sdata(self) -> Path:
        """The path to the xenium spatial data file.

        This is the path to an exported xenium spatial data zarr store.
        """
        return self.spatial_rna.joinpath(XeniumCONST.SDATA_ZARR_STORE)

    def __append_spatial_rna_path(self, value: Path | str) -> Path:
        """Return a new path with ``value`` appended.

        Appends to the :attr:`~.XeniumSpatialPaths.spatial_rna` path.

        Args:
            value: the value to append the path with
        """
        return self.spatial_rna.joinpath(value)
