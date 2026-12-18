"""build a spatial project with multiple sample objects."""

import json
from collections.abc import Callable
from typing import Any, ClassVar

from pandas import isna, read_csv, to_numeric
from spatialdata import SpatialData
from spatialdata import concatenate as sd_concat

from sidus.io.loaders import load_astropath, load_visium, load_xenium
from sidus.io.paths.project import ProjectSpatialPaths
from sidus.logging import sidus_logger
from sidus.logging.exceptions import SamplesCsvError
from sidus.shared._constants import PathCONST
from sidus.shared._docs import _docstring
from sidus.utils._tables import _get_table_groups, concat_tables

LOADERS_MAPPING = {"astropath": load_astropath, "visium": load_visium, "xenium": load_xenium}
COMMON_ALLOWED_KWARGS = [
    "sampleid",
    "slideid",
    "batchid",
    "datatype",
    "merged_key",
    "sample_path",
]
LOADERS_ALLOWED_KWARGS = {
    "astropath": [
        "image",
        "dbload",
        "cells_table",
        "cells_boundaries",
        "nucleus_boundaries",
        "slideid",
        "batchid",
        "merge_config",
        *COMMON_ALLOWED_KWARGS,
    ],
    "visium": [
        "h5ad_file",
        "use_multiscale",
        "spatial_rna",
        "counts_file",
        "annotations",
        "spatial_io_kwargs",
        "datatype",
        "merged_key",
        *COMMON_ALLOWED_KWARGS,
    ],
    "xenium": [
        "spatial_rna",
        "cells_boundaries",
        "nucleus_boundaries",
        "transcripts",
        "cells_labels",
        "nucleus_labels",
        "cells_table",
        "cells_table_kwargs_io",
        "morphology_focus",
        "aligned_images",
        "aligned_images_kwargs_io",
        "raster_store",
        "labels_models_kwargs",
        "gex_only",
        *COMMON_ALLOWED_KWARGS,
    ],
}


def _read_samples_csv_cell(sampleid: str, column: str, cell: Any) -> Any:
    """Read a non-empty samples.csv cell as the value its sample's loader receives.

    A mapping column's cell is a JSON object, a ``true`` or ``false`` text cell is a bool, a
    text cell holding a number is that number, and any other cell is kept as pandas read it.
    pandas reads a column holding any text as text, so a number is read again here.
    """
    if column.endswith(PathCONST.MAPPING_COLUMN_SUFFIXES):
        try:
            mapping = json.loads(cell)
        except (TypeError, json.JSONDecodeError) as error:
            raise SamplesCsvError(
                SamplesCsvError.NOT_A_JSON_OBJECT, sampleid, column
            ) from error
        if not isinstance(mapping, dict):
            raise SamplesCsvError(SamplesCsvError.NOT_A_JSON_OBJECT, sampleid, column)
        return mapping
    if not isinstance(cell, str):
        return cell
    text = cell.strip().lower()
    if text in PathCONST.BOOL_CELLS:
        return PathCONST.BOOL_CELLS[text]
    try:
        return to_numeric(cell).item()
    except ValueError:
        return cell


@_docstring.interpd
class BaseProject:
    """Base class for implementing project level operations.

    Args:
        %{ProjectSpatialPaths:args}s
        sampleids: A single or a list of :term:`sampleid`\\s to filter.
            Defaults to `None` which will load all :term:`sample`\\s in
            the :term:`samples_csv_path`\\.
        **kwargs: Keyword arguments for class:`.ProjectSpatialPaths`
            (namely: ``project_path``, ``samples_path``).
    """

    OPERATION_MAPPING: ClassVar[dict[str, Callable]] = {}
    OPERATION_ALLOWED_KWARGS: ClassVar[dict[str, list[str]]] = {}

    def __init__(
        self, *args, sampleids: str | list[str] | None = None, **kwargs
    ) -> SpatialData:
        #
        self.paths = ProjectSpatialPaths(*args, **kwargs)
        self.sampleids = [sampleids] if isinstance(sampleids, (int, str)) else sampleids
        self.sampleids = list(self.sampleids) if self.sampleids is not None else None
        if self.sampleids:
            self.sampleids = [str(sample) for sample in self.sampleids]
        #
        self.operation_key = ""

    def _process_sample(self, sampleid: str, **input_args) -> SpatialData:
        """Load a sample."""
        sidus_logger.debug("Processing sample %s with %s", sampleid, self.operation_key)
        sidus_logger.debug("kwargs: %s", {**input_args, **self.paths.project_kwargs})
        if self.OPERATION_ALLOWED_KWARGS:
            subset_args = {
                k: v
                for k, v in {**input_args, **self.paths.project_kwargs}.items()
                if k in self.OPERATION_ALLOWED_KWARGS[self.operation_key]
            }
        else:
            subset_args = {**input_args, **self.paths.project_kwargs}
        #
        subset_args.setdefault(PathCONST.SAMPLE_PATH, self.paths.append_project_path(sampleid))
        return self.OPERATION_MAPPING[self.operation_key](sampleid=sampleid, **subset_args)

    def _process_samples_from_list(
        self, sampleids: list[str], **input_args
    ) -> list[SpatialData]:
        """Process samples from a list of sampleids."""
        sidus_logger.debug("Processing %d samples", len(sampleids))
        return [self._process_sample(sampleid, **input_args) for sampleid in sampleids]

    def _process_samples_from_file(self, **kwargs) -> list[SpatialData]:
        """Process samples from the samples file.

        The cells of every row that loads are read before any sample loads, and an empty cell
        is dropped so the loader's default applies. Nullable dtypes keep an integer column with
        an empty cell integer.
        """
        rows = []
        #
        samples_df = read_csv(self.paths.samples, dtype_backend="numpy_nullable")
        samples_df.columns = map(str.lower, samples_df.columns)
        samples_df[PathCONST.SAMPLEID] = samples_df[PathCONST.SAMPLEID].astype(str)
        #
        samples_dict = samples_df.to_dict(orient="records")
        #
        for sample_row in samples_dict:
            #
            sampleid = sample_row.pop(PathCONST.SAMPLEID)
            cells = {column: cell for column, cell in sample_row.items() if not isna(cell)}
            isgood = _read_samples_csv_cell(
                sampleid, PathCONST.IS_GOOD, cells.pop(PathCONST.IS_GOOD, 1)
            )
            #
            if (self.sampleids and sampleid not in self.sampleids) or isgood == 0:
                continue
            #
            sample_kwargs = {
                column: _read_samples_csv_cell(sampleid, column, cell)
                for column, cell in cells.items()
            }
            rows.append((sampleid, sample_kwargs))
        #
        sidus_logger.debug("Processing %d samples", len(rows))
        return [self._process_sample(sampleid, **kwargs, **row) for sampleid, row in rows]

    def _process_samples(self, **kwargs) -> list[SpatialData]:
        #
        if not self.paths.samples.is_file():
            return self._process_samples_from_list(self.sampleids, **kwargs)
        #
        return self._process_samples_from_file(**kwargs)


@_docstring.interpd
class LoadProject(BaseProject):
    """Load a project of samples with optional filtering and merging.

    This function loads data organized according to the
    :ref:`data_organization_doc`. It supports loading specific datatypes and
    samples, optionally merging data tables. The loading is implemented from
    this class through the :func:`.load_project`. See the documentation there
    for additional details.

    Args:
        %{ProjectSpatialPaths:args}s
        sampleids: A single or a list of :term:`sampleid`\\s to filter.
            Defaults to `None` which will load all :term:`sample`\\s in
            the :term:`samples_csv_path`\\.
        modality: The data modality loader to use for the samples this should
            be specified unless a list of `samples` is provided. The load
            functions are all prefixed with `load_<modality>` (e.g., 'visium',
            'astropath').
        datatypes: A single datatype or a list of datatypes to load. Some
            data loaders require this optional input parameter to specify
            the data type loading.
        samples: A single or a list of `:class:`spatialdata.SpatialData`
            objects to load. Defaults to `None`, in which case data is
            loaded using the provided inputs.
        merge_tables: Whether to merge tables across datatypes after loading.
            Defaults to `False`. Each merged table's observation names must be unique;
            pass ``index_unique`` when samples share them.
        index_unique: The separator that joins each observation name to its table's
            name when tables merge, which makes names shared across samples unique
            (e.g. ``'-'``). Defaults to `None`, which keeps the names as loaded.
        **kwargs: Keyword arguments for class:`.ProjectSpatialPaths`
            (namely: ``project_path``, ``samples_path``).

    .. see also::

        :ref:`data_structure_diagram_doc`:
            - Diagram of the directory structure with path delination and
              descriptions.

        :ref:`.loading_data`:
            - For examples of loading the data for a :term:`project`\\.
    """

    OPERATION_MAPPING = LOADERS_MAPPING
    OPERATION_ALLOWED_KWARGS = LOADERS_ALLOWED_KWARGS

    def __init__(
        self,
        *args,
        modality: str | None = None,
        datatypes: str | list[str] | None = None,
        samples: SpatialData | list[SpatialData] | None = None,
        merge_tables: bool = False,
        index_unique: str | None = None,
        **kwargs,
    ) -> None:
        #
        super().__init__(*args, **kwargs)
        self.datatypes = [datatypes] if isinstance(datatypes, str) else datatypes
        #
        self.samples = samples
        self.operation_key = modality
        self.merge_tables = merge_tables
        self.index_unique = index_unique
        #
        self._validate_input()

    def _validate_input(self) -> None:
        #
        if self.samples is not None:
            return
        if self.sampleids is None and not self.paths.samples.is_file():
            msg = "One of samples_path, sampleids, or samples is required"
            raise ValueError(msg)
        #
        if self.operation_key is None:
            msg = "Either modality or a list of samples is required"
            raise ValueError(msg)
        #
        if self.operation_key not in self.OPERATION_MAPPING:
            msg = f"Modality {self.operation_key} is not valid"
            raise ValueError(msg)

    def _process_samples_from_list(
        self, sampleids: list[str], **input_args
    ) -> list[SpatialData]:
        """Process samples from sampleids with modality and datatypes."""
        if self.datatypes:
            return [
                self._process_sample(sampleid, datatype=datatype, **input_args)
                for sampleid in sampleids
                for datatype in (self.datatypes)
            ]
        #
        return super()._process_samples_from_list(sampleids, **input_args)

    def _process_samples(self, **kwargs) -> list[SpatialData]:
        #
        if self.samples is not None:
            return self.samples if isinstance(self.samples, list) else [self.samples]
        #
        return super()._process_samples(**kwargs)

    def load_project(self) -> SpatialData:
        """Load the project with the given inputs."""
        sdatas = self._process_samples()
        sdata = sd_concat(sdatas)
        if self.merge_tables:
            _, table_datatypes, _ = _get_table_groups(sdata)
            for dtype in table_datatypes:
                concat_tables(sdata, dtype, index_unique=self.index_unique)
        return sdata


@_docstring.interpd
def load_project(*args, **kwargs) -> SpatialData:
    """Load a project of samples with optional filtering and merging.

    This function loads data organized according to the
    :ref:`data_organization_doc` using the various single modality loading
    functions. If a :term:`project_path` is supplied, this path should be a
    directory containing the data for all samples to be analyzed and a
    :ref:`samples_csv` file that contains at least a :term:`sampleid` column.

    A :term:`samples_csv_path` can also be provided that accepts a fully
    qualified path to the :ref:`samples_csv` file. If a
    :term:`samples_csv_path` is provided but a ``project_path`` is not
    provided the ``project_path`` will be defined as the folder containing
    the :term:`samples_csv_path`.

    If the data organization differs from the
    :ref:`data_structure_diagram_doc`, :term:`sample`\\s can be added by
    adding additional columns to the :ref:`samples_csv` file, using the column
    names as the desired input variables in the respective :term:`sample`
    level loading functions to replace and the rows to specify updated inputs.
    Each cell is read by the rules the :ref:`samples_csv` page states, so an empty cell keeps
    the loader's default, a column whose name ends in ``_kwargs`` or ``_kwargs_io`` holds a
    JSON object, and the text ``true`` or ``false`` is a bool.

    Args:
        %{ProjectSpatialPaths:args}s
        sampleids: A single or a list of :term:`sampleid`\\s to filter.
            Defaults to `None` which will load all :term:`sample`\\s in
            the :term:`samples_csv_path`\\.
        modality: The data modality loader to use for the samples this should
            be specified unless a list of `samples` is provided. The load
            functions are all prefixed with `load_<modality>` (e.g., 'visium',
            'astropath').
        datatypes: A single datatype or a list of datatypes to load. Some
            data loaders require this optional input parameter to specify
            the data type loading.
        samples: A single or a list of `:class:`spatialdata.SpatialData`
            objects to load. Defaults to `None`, in which case data is
            loaded using the provided inputs.
        merge_tables: Whether to merge tables across datatypes after loading.
            Defaults to `False`. Each merged table's observation names must be unique;
            pass ``index_unique`` when samples share them.
        index_unique: The separator that joins each observation name to its table's
            name when tables merge, which makes names shared across samples unique
            (e.g. ``'-'``). Defaults to `None`, which keeps the names as loaded.
        **kwargs: Keyword arguments for class:`.ProjectSpatialPaths`
            (namely: ``project_path``, ``samples_csv_path``).

    Returns:
        A `SpatialData` object containing the loaded and optionally merged
        data.

    Raises:
        ValueError: If no samples are found for the given ``sampleids`` or
            ``datatypes``.
        SamplesCsvError: If a cell in a column whose name ends in ``_kwargs`` or
            ``_kwargs_io`` is not a JSON object.
        TableMergeError: If ``merge_tables`` merges tables that repeat an observation
            name without ``index_unique``.


    .. see also::

        :ref:`data_structure_diagram_doc`:
            - Diagram of the directory structure with path delination and
              descriptions.

        :ref:`.loading_data`:
            - For examples of loading the data for a :term:`project`\\.
    """
    return LoadProject(*args, **kwargs).load_project()
