"""Reference paths for the spatial rna data."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, InitVar, field
from types import MappingProxyType
from typing import Any, Union, Optional
from pathlib import Path

from .samplerefs import SampleSpatialPaths
from ...shared._constants import VisiumCONST
from ...shared._docs import _docstring
from ...logging import sidus_logger
from ...logging._log_constants import WARN


@_docstring.interpd
@dataclass(init=False)
class VisiumSpatialPaths(SampleSpatialPaths):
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
            folder. The folder should have the :spaceranger:`\\ ` data.
            This defaults to ":term:`sample_path`/spatial_rna",
            see :term:`spatial_rna_path` for more details.
        counts_file: Which file in the spatial directory to use as the
            count file when building the :class:`~anndata.AnnData` or
            :class:`~spatialdata.SpatialData`. Typically either
            *filtered_feature_bc_matrix.h5* (default) or
            *raw_feature_bc_matrix.h5*. Must be in the *spatial* path. The
            default is the filtered_features. To change either pass a new file
            name or pass one of: ``'barcodes'`` , ``'features'`` ,
            ``'filtered_feature_bc_matrix'`` ,
            ``'raw_feature_bc_matrix'`` , ``'matrix'`` ; the code
            will append the proper default extension. *Note*: The path passed
            must be relative to the spatial path.
        spatial_rna_ir: The fastq file name for the rna data.
        spatial_io_kwargs: keyword arguments passed to
            :func:`spatialdata_io.visium`.
        **kwargs: Keyword arguments for :class:`.SampleSpatialPaths`.

    .. warning::

        From the :term:`spatial_rna_path` the directory structure must follow
        the standard :spaceranger:`\\ `. This is because the read functions are
        derived from :spatialdata_io:`\\ ` which relies on all files being in
        the same directory. The ``counts_file`` to use for the RNA data can be
        configured using the argument of the same name (see the argument
        description below for more details).

    %(path_io_note)s
    """

    spatial_rna_path: InitVar[Optional[Union[Path, str]]]
    spatial_rna: Path
    counts_file: Optional[Union[Path, str]]
    spatial_rna_id: Optional[str]
    annotations_path: InitVar[Optional[Union[Path, str]]]
    annotations: Path
    spatial_io_kwargs: Mapping[str, Any] = field(
        default_factory=MappingProxyType({})
    )
    """
    kwargs passed to :func:`spatialdata_io.visium`.
    """

    def __init__(
        self,
        *args,
        spatial_rna_path: Optional[Union[Path, str]] = None,
        counts_file: Optional[Union[Path, str]] = None,
        spatial_rna_id: Optional[str] = None,
        annotations_path: Optional[Union[Path, str]] = None,
        spatial_io_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.spatial_rna = spatial_rna_path
        self.counts_file = counts_file
        self.spatial_rna_id = spatial_rna_id
        self.annotations = annotations_path
        self.spatial_io_kwargs: Mapping[str, Any] = dict(spatial_io_kwargs)

    @property
    def spatial_rna(self) -> Path:
        """
        The full path to the spatial rna data folder (i.e. spaceranger output).

        By default the path is built as
        ":attr:`~.SampleSpatialPaths.sample`/spatial_rna". The
        folder should have the :spaceranger:`\\ ` data. Use the input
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
                VisiumCONST.SPATIAL_RNA_SPEC
            )

    @property
    def spaceranger_spatial(self) -> Path:
        """
        Path to the spaceranger *spatial* path from :spaceranger:`\\ `.

        The location will be relative to the
        :attr:`~.VisiumSpatialPaths.spatial_rna`.
        """
        return self.__append_spatial_rna_path(VisiumCONST.SPATIAL_SPEC)

    @property
    def barcodes(self) -> Path:
        """
        Path to the *barcodes* file from :spaceranger:`\\ `.

        The location will be relative to the
        :attr:`~.VisiumSpatialPaths.spatial_rna`.
        """
        return self.__append_spatial_rna_path(VisiumCONST.BARCODES_SPEC)

    @property
    def features(self) -> Path:
        """
        Path to the *features* file from :spaceranger:`\\ `.

        The location will be relative to the
        :attr:`~.VisiumSpatialPaths.spatial_rna`.
        """
        return self.__append_spatial_rna_path(VisiumCONST.FEATURES_SPEC)

    @property
    def filtered_features(self) -> Path:
        """
        Path to the *filtered_features* file from :spaceranger:`\\ `.

        The location will be relative to the
        :attr:`~.VisiumSpatialPaths.spatial_rna`.
        """
        #
        return self.__append_spatial_rna_path(VisiumCONST.FILTERED_COUNTS_SPEC)

    @property
    def matrix(self) -> Path:
        """
        Path to the *matrix.mtx* file from :spaceranger:`\\ `.

        The location will be relative to the
        :attr:`~.VisiumSpatialPaths.spatial_rna`.
        """
        return self.__append_spatial_rna_path(VisiumCONST.MATRIX_SPEC)

    @property
    def tissue_positions_list(self) -> Path:
        """
        Path to the *tissue_positions_list* from :spaceranger:`\\ `.

        The location will be relative to the
        :attr:`~.VisiumSpatialPaths.spaceranger_spatial`. Logic for building
        the path is from :func:`spatialdata_io.visium`.
        """
        if self.__append_spaceranger_spatial_path(
            VisiumCONST.TISSUE_POSITIONS_SPEC_1
        ).is_file():
            return self.__append_spaceranger_spatial_path(
                VisiumCONST.TISSUE_POSITIONS_SPEC_1
            )
        #
        if self.__append_spaceranger_spatial_path(
            VisiumCONST.TISSUE_POSITIONS_SPEC_2
        ).is_file():
            return self.__append_spaceranger_spatial_path(
                VisiumCONST.TISSUE_POSITIONS_SPEC_2
            )
        #
        sidus_logger.warning(WARN.SPOTS_FILE_WARNING)
        #
        return self.spaceranger_spatial

    @property
    def counts_file(self) -> Path:
        """
        Which file in the spatial directory to use as the count file.

        Typically either *filtered_feature_bc_matrix.h5* or
        *raw_feature_bc_matrix.h5*. Must be in the
        :attr:`~.VisiumSpatialPaths.spatial_rna` path. The default
        is the *filtered_features*.
        """
        return self.__counts_file

    @counts_file.setter
    def counts_file(self, value: Union[Path, str]):
        #
        if value is not None:
            sr_file = list(
                filter(
                    re.compile(value + r"\..*").match, VisiumCONST.FILE_NAMES
                )
            )
            if len(sr_file) == 0:
                self.__counts_file = Path(value)
            else:
                self.__counts_file = sr_file[0]
        else:
            self.__counts_file = VisiumCONST.FILTERED_COUNTS_SPEC

    @property
    def annotations(self) -> Path:
        """
        The full path to the sample annotations or list of annotations files.
        """
        return self._annotations

    @annotations.setter
    def annotations(self, value: Union[bool, Path, str]):
        if not value and isinstance(value, bool):
            self._annotations = None
        elif value and not isinstance(value, bool):
            self._annotations = Path(value)
        else:
            anno_path = self.__append_spatial_rna_path("*_Anns.csv")
            self._annotations = self._search_on_path(anno_path)

    def __append_spatial_rna_path(self, value: Union[Path, str]) -> Path:
        """
        return a new path with ``value`` appended
            to :attr:`~.VisiumSpatialPaths.spatial_rna`.

        Args:
            value: the value to append the path with
        """
        return self._path_join(self.spatial_rna, value)

    def __append_spaceranger_spatial_path(
        self, value: Union[Path, str]
    ) -> Path:
        """
        return a new path with ``value`` appended
            to :attr:`~.VisiumSpatialPaths.spaceranger_spatial`.

        Args:
            value: the value to append the path with
        """
        return self._path_join(self.spaceranger_spatial, value)
