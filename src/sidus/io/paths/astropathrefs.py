"""Reference paths for the spatial rna data."""

from dataclasses import dataclass, InitVar
from glob import glob
from typing import Union, Optional
from pathlib import Path
import re
import warnings

from .samplerefs import SampleSpatialPaths
from .projectrefs import ProjectSpatialPaths
from ...shared._docs import _docstring


@_docstring.interpd
@dataclass(init=False)
class AstroPathProjectPaths(ProjectSpatialPaths):
    """
    Project level paths specific for AstroPath.

    Args:
        %(ProjectSpatialPaths:args)s
        merge_config_path: The path to a merge config file.
        batchid: A batchid for a set of samples.
        **kwargs: Keyword arguments for :class:`.ProjectSpatialPaths`.

    .. see also::

        :ref:`data_structure_diagram_doc`:
            - Diagram of the directory structure with path delination and
              descriptions.

        :func:`.load_sidus_project`:
            - Implentation of loading the project.
    """

    merge_config_path: InitVar[Optional[Union[Path, str]]]
    merge_config: Path
    batchid: Optional[Union[int, str]]

    def __init__(
        self,
        *args,
        merge_config_path: Optional[Union[Path, str]] = None,
        batchid: Optional[Union[int, str]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.batchid = batchid
        self.merge_config = merge_config_path

    @property
    def batchid(self) -> str:
        """
        The batchid for a set of samples
        """
        return self._batchid

    @batchid.setter
    def batchid(self, value: str):
        self._batchid = str(value).zfill(2) if value is not None else value

    @property
    def merge_config(self) -> Path:
        """
        The full path to the merge config file for the project.

        By default the path is built by searching for
        ":attr:`~.ProjectSpatialPaths.project`/../Batch/MergeConfig*.csv".
        """
        return self._merge_config

    @merge_config.setter
    def merge_config(self, value: Union[bool, Path, str]):
        #
        if not value and isinstance(value, bool):
            self._merge_config = None
        elif value and not isinstance(value, bool):
            self._merge_config = Path(value)
        else:
            if self.batchid is None:
                _files = glob(
                    str(self.append_project_path("Batch/MergeConfig*.csv"))
                )
            else:
                _files = [
                    self.append_project_path(
                        f"Batch/MergeConfig_{self.batchid}.csv"
                    )
                ]
            self._merge_config = None if len(_files) == 0 else Path(_files[0])


@_docstring.interpd
@dataclass(init=False)
class AstroPathMxFSpatialPaths(SampleSpatialPaths):
    """
    Base class for spatial mIF paths of a single sample for AstroPath datasets.

    Input paths are held in class properties for easier downstream referencing
    with default locations defined relative to the input argument
    :term:`sample_path` and :term:`sampleid`.

    Args:
        %(SampleSpatialPaths:args)s
        image_path: The full path to the sample whole slide image zarr
            directory, see :term:`image_path` for additional details.
            Set to `False` to skip loading the image.
        annotations_path: The full path to the sample annotations or
            list of annotations files, see :term:`annotations_path` for
            additional details. Set to `False` to skip loading the
            annotations.
        cells_boundaries_path: The full path to the sample cell geoms folder,
            see :term:`cells_boundaries_path` for additional details. Set to
            `False` to skip loading the cell geometries and cell tables /
            expressions.
        cells_table_path: The full path to the sample cell inform data
            output folder, see :term:`cells_table_path` for additional
            details. Set to `False` to skip loading the cell geometries and
            cell tables / expressions.
        slideid: An optional specifer that will be used in place of the
            :term:`sampleid` for loading the data. This is useful if the
            name you want to use for analysis is different than the name
            used to identify data in the directory.
        **kwargs: Keyword arguments for :class:`.SampleSpatialPaths`.

    %(path_io_note)s
    """

    image_path: InitVar[Optional[Union[Path, str, bool]]]
    image: Path
    annotations_path: InitVar[Optional[Union[Path, str, bool]]]
    annotations: Path
    annotations_metadata_path: InitVar[Optional[Union[Path, str, bool]]]
    annotations_metadata: Path
    fields_path: InitVar[Optional[Union[Path, str, bool]]]
    fields: Path
    cells_table_path: InitVar[Optional[Union[Path, str, bool]]]
    cells_table: Path
    cells_boundaries_path: InitVar[Optional[Union[Path, str, bool]]]
    cells_boundaries: Path
    slideid: InitVar[Optional[str]]
    #
    cell_geoms_path: InitVar[Optional[Union[Path, str, bool]]]
    cell_expressions_path: InitVar[Optional[Union[Path, str, bool]]]

    def __init__(
        self,
        *args,
        image_path: Optional[Union[Path, str, bool]] = True,
        annotations_path: Optional[Union[Path, str, bool]] = True,
        annotations_metadata_path: Optional[Union[Path, str, bool]] = True,
        fields_path: Optional[Union[Path, str, bool]] = True,
        cells_table_path: Optional[Union[Path, str, bool]] = None,
        cell_expressions_path: Optional[Union[Path, str, bool]] = None,
        cells_boundaries_path: Optional[Union[Path, str, bool]] = None,
        cell_geoms_path: Optional[Union[Path, str, bool]] = None,
        slideid: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if slideid:
            self.sample = self.sample.with_name(str(slideid))
        #
        if not self.sampleid.isdigit():
            raise ValueError(
                "sampleid must be convertable to integer for AstroPath loading"
            )
        #
        self.image = self._validate_element_args(
            image_path, "*zarr", "wsi/*zarr"
        )
        self.annotations = self._validate_element_args(
            annotations_path, "dbload/*_regions.csv"
        )
        self.annotations_metadata = self._validate_element_args(
            annotations_metadata_path, "dbload/*_annotations.csv"
        )
        self.fields = self._validate_element_args(
            fields_path, "dbload/*_fields.csv"
        )
        if cell_geoms_path is not None:
            warnings.warn(
                "cell_geoms_path is deprecated, use cells_boundaries_path"
            )
            cells_boundaries_path = cell_geoms_path
        if cell_expressions_path is not None:
            warnings.warn(
                "cell_expressions_path is deprecated, use cells_table_path"
            )
            cells_table_path = cell_expressions_path
        self.cells_table = self._validate_element_args(
            cells_table_path,
            "cells.parquet",
            "wsi/cells.parquet",
            "inform_data/Phenotyped/Results/Tables",
        )
        self.cells_boundaries = self._validate_element_args(
            cells_boundaries_path,
            "cells_boundaries.parquet",
            "wsi/cells_boundaries.parquet",
            "geom/inform",
        )

    def _validate_element_args(
        self, value: Union[bool, Path, str], *defaults: str
    ):
        """
        Allows passing a path or a boolean value to element input args.

        Can be set to False or ``None``
        """
        if not value and isinstance(value, bool):
            return None
        if isinstance(value, (Path, str)):
            return Path(value)
        if value is None or (value and isinstance(value, bool)):
            for idx, default in enumerate(defaults):
                if idx > 1 and value is None:
                    return None
                element_path = self._append_sample_path(default)
                _valid = self._search_on_path(element_path)
                if _valid:
                    return _valid
            return None
        raise TypeError(
            "Expected a boolean, Path or str for element",
            f" args, got {type(value)}",
        )

    @property
    def batchid(self) -> str:
        """
        Find the batch ID for the sample.
        """
        im3_path = self.sample / "im3"
        if not im3_path.exists():
            return None
        #
        scan_dirs = [
            (int(m.group(1)), p)
            for p in im3_path.iterdir()
            if p.is_dir() and (m := re.fullmatch(r"Scan(\d+)", p.name))
        ]

        # Sort by N descending
        scan_dirs.sort(reverse=True)

        # Check each for batch.txt
        for _, scan_path in scan_dirs:
            for candidate in ("BatchID.txt", "batchid.txt"):
                batch_file = scan_path / candidate
                if batch_file.exists():
                    return batch_file.read_text()

        # If none found
        raise FileNotFoundError("No batch.txt found in any ScanN folder.")
