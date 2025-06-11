"""Reference paths for the xenium spatial rna data."""

from collections.abc import Mapping
from dataclasses import dataclass, InitVar, field
from types import MappingProxyType
from typing import Any, Union, Optional
from pathlib import Path

from .samplerefs import SampleSpatialPaths
from ...shared._constants import XeniumCONST
from ...shared._docs import _docstring


@_docstring.interpd
@dataclass(init=False)
class XeniumSpatialPaths(SampleSpatialPaths):
    """
    Base class for spatial RNA sequencing paths of a single sample.

    Input paths are held in class properties for easier downstream referencing
    with default locations defined relative to the input argument
    :term:`sample_path` and :term:`sampleid`.The code assumes that the RNA data
    is in a 'spatial_rna' subdirectory of the :term:`sample_path`. This
    location can be modified by the :term:`spatial_rna_path` argument.

    Args:
        %(SampleSpatialPaths:args)s
        spatial_rna_path: The path to the spatial rna data
            folder. This defaults to ":term:`sample_path`/spatial_rna",
            see :term:`spatial_rna_path` for more details.
        cells_boundaries: The path to the cell boundaries data or, if the
            standard directory structure is used, a boolean value.
        nucleus_boundaries: The path to the nucleus boundaries data or, if the
            standard directory structure is used, a boolean value.
        cells_labels: Whether to load the cell labels data. If set to ``True``,
            the code will look for the file "cells.zarr.zip" in the
            :term:`spatial_rna_path` directory.
        nucleus_labels: Whether to load the nucleus labels data. If set to
            ``True``, the code will look for the file "cells.zarr.zip" in the
            :term:`spatial_rna_path` directory.
        transcripts: The path to the transcripts data or, if the standard
            directory structure is used, a boolean value. If set to ``True``,
            the code will look for the file "transcripts.parquet" in the
            :term:`spatial_rna_path` directory.
        morphology_focus: Whether to focus on morphology data when loading
            the spatial data. Defaults to ``True``.
        aligned_images: Whether to load the aligned images. Defaults to
            ``True``.
        cells_table: Whether to load the cells table. If set to ``True``, the
            code will look for the file "cells_table.parquet" in the
            :term:`spatial_rna_path` directory.
        imread_kwargs: Keyword arguments for the image reading function. Passed
            to :func:`spatialdata_io.xenium`.
        image_models_kwargs: Keyword arguments for the image models. Passed
            to :func:`spatialdata_io.xenium`.
        labels_models_kwargs: Keyword arguments for the labels models. Passed
            to :func:`spatialdata_io.xenium`.
        **kwargs: Keyword arguments for :class:`.SampleSpatialPaths`.


    %(path_io_note)s
    """

    spatial_rna_path: InitVar[Optional[Union[Path, str]]]
    spatial_rna: Path
    cells_boundaries: Optional[Union[Path, str, bool]]
    nucleus_boundaries: Optional[Union[Path, str, bool]]
    cells_labels: Optional[bool]
    nucleus_labels: Optional[bool]
    transcripts: Optional[Union[Path, str, bool]]
    morphology_focus: InitVar[Optional[bool]]
    aligned_images: InitVar[Optional[bool]]
    cells_table: Optional[bool]
    #
    imread_kwargs: InitVar[Mapping[str, Any]]
    image_models_kwargs: InitVar[Mapping[str, Any]]
    labels_models_kwargs: Mapping[str, Any] = field(
        default_factory=MappingProxyType({})
    )
    create_image_backing: Optional[bool]
    spatial_io_kwargs: Mapping[str, Any] = field(
        default_factory=MappingProxyType({})
    )
    """
    kwargs passed to :func:`spatialdata_io.xenium`.
    """

    def __init__(
        self,
        *args,
        spatial_rna_path: Optional[Union[Path, str]] = None,
        cells_boundaries: Optional[Union[Path, str, bool]] = False,
        nucleus_boundaries: Optional[Union[Path, str, bool]] = False,
        cells_labels: Optional[bool] = False,
        nucleus_labels: Optional[bool] = False,
        transcripts: Optional[bool] = False,
        morphology_focus: Optional[bool] = True,
        aligned_images: Optional[bool] = True,
        cells_table: Optional[bool] = False,
        imread_kwargs: Mapping[str, Any] = MappingProxyType({}),
        image_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
        labels_models_kwargs: Mapping[str, Any] = MappingProxyType({}),
        create_image_backing: Optional[bool] = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #
        self.spatial_rna = spatial_rna_path
        #
        self.cells_boundaries = self._validate_element_args(
            cells_boundaries, XeniumCONST.CELLS_BOUNDARIES_SPEC
        )
        self.nucleus_boundaries = self._validate_element_args(
            nucleus_boundaries, XeniumCONST.NUCLEUS_BOUNDARIES_SPEC
        )
        self.transcripts = self._validate_element_args(
            transcripts, XeniumCONST.TRANSCRIPTS_SPEC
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
        """
        The full path to the spatial rna data folder.

        By default the path is built as
        ":attr:`~.SampleSpatialPaths.sample`/spatial_rna". Use the input
        variable ``spatial_rna_path`` to modify the value, see
        :term:`spatial_rna_path` for more details.
        """
        return self._spatial_rna

    @spatial_rna.setter
    def spatial_rna(self, value: Union[Path, str]):
        #
        if value is not None:
            self._spatial_rna = Path(value)
        else:
            self._spatial_rna = self._append_sample_path(
                XeniumCONST.SPATIAL_RNA_SPEC
            )

    @property
    def xenium_sdata(self) -> Path:
        """
        The path to the xenium spatial data file.

        This is the path to an exported xenium spatial data zarr store.
        """
        return self._path_join(self.spatial_rna, XeniumCONST.SDATA_ZARR_SPEC)

    def _validate_element_args(
        self, value: Union[bool, Path, str], default: Path
    ):
        """
        Allows passing a path or a boolean value to element input args.

        Can be set to False or ``None``
        """
        if value is None or (not value and isinstance(value, bool)):
            return None
        if isinstance(value, (Path, str)):
            return Path(value)
        if value and isinstance(value, bool):
            return self.__append_spatial_rna_path(default)
        raise TypeError(
            "Expected a boolean, Path or str for element",
            f" args, got {type(value)}",
        )

    def __append_spatial_rna_path(self, value: Union[Path, str]) -> Path:
        """
        return a new path with ``value`` appended
            to :attr:`~.XeniumSpatialPaths.spatial_rna`.

        Args:
            value: the value to append the path with
        """
        return self._path_join(self.spatial_rna, value)
