"""
build a spatial project with multiple sample objects.
"""

from typing import Optional, Union
import warnings

from pandas import DataFrame, read_csv
from spatialdata import SpatialData
from spatialdata.models import TableModel
from spatialdata import concatenate as sd_concat
from anndata import concat as anndata_concat

from .loaders import load_visium, load_astropath
from ..logging import LOGDEFS
from ..tools.sdata_utils import AttrsHandler
from ..shared._constants import (
    PCONST,
    DCONST,
    AnndataCONST,
    SIDUSCONST,
)
from .paths.projectrefs import ProjectSpatialPaths


def _merge_vars(
    df1: DataFrame,
    df2: DataFrame,
    suffix: str = None,
    how: str = DCONST.OUTER_JOIN,
    on: list[str] = None,
) -> DataFrame:
    """
    merge list of data frames on clone name

    Args:
        dfs: a list of data frames to join
        how: the join method
        on: columns to join the tables on
        index: the column to use as the index in the end
    """
    # if on is None:
    # on = ['']
    if len(df1) == 0:
        df2.rename(
            columns={
                c: f"{c}_{suffix}" for c in df2.columns if c not in df1.columns
            },
            inplace=True,
        )
    return df1.merge(df2, on=on, how=how, suffixes=(None, f"_{suffix}"))


def concat_tables(
    sdata: SpatialData,
    datatype: str,
    vars_to_keep: Optional[list[str]] = None,
    **concat_kwargs,
):
    """
    Merge the :class:`~spatialdata.SpatialData` tables with data from ``var``.

    This function enables merging :class:`~anndata.AnnData` tables from
    a :class:`~spatialdata.SpatialData` object while keeping some of
    the ``var`` columns.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` to perform the merge
            on.
        datatype: The ``datatype_key`` group to merge. See
            ``update_sidus_attrs`` for details on the key.
        vars_to_keep: A list of columns in ``var`` that should be kept.
        **concat_kwargs: Keyword arguments for :func:`~anndata.concat`.
    """
    sdata_types = AttrsHandler(sdata)
    adatas = []
    #
    for sid in sdata_types.table_datatypes[datatype]:
        adatas.append(sdata[sid])
        if vars_to_keep is not None:
            vars_to_keep = _merge_vars(
                vars_to_keep,
                sdata[sid].var.reset_index(),
                suffix=sid,
            )
    #
    concat_kwargs.setdefault("uns_merge", AnndataCONST.UNS_MERGE_TYPE)
    concat_kwargs.setdefault("merge", AnndataCONST.MERGE_TYPE)
    concat_kwargs.setdefault("join", AnndataCONST.JOIN_TYPE)
    concat_kwargs.setdefault("fill_value", AnndataCONST.FILL_VALUE)
    #
    with warnings.catch_warnings():
        warnings.simplefilter(LOGDEFS.IGNORE)
        adata = anndata_concat(adatas, **concat_kwargs)
    #
    if vars_to_keep is not None:
        adata.var = vars_to_keep  # .set_index("thing")
    #
    # update spatial data attributes in uns
    #
    region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
    adata.uns[TableModel.ATTRS_KEY][region_key] = sdata_types.datatype_regions[
        datatype
    ]
    adata.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.SAMPLEID_KEY] = (
        sdata_types.datatype_samples[datatype]
    )
    sdata.tables[adata.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]] = adata
    return sdata


#
loaders_map = {
    "astropath": load_astropath,
    "visium": load_visium,
}


def load_sidus_project(
    *args,
    datatypes: Union[str, list[str]],
    modality: str,
    samples: Optional[Union[SpatialData, list[SpatialData]]] = None,
    sampleids: Optional[Union[str, list[str]]] = None,
    merge_tables: Optional[bool] = False,
    **kwargs,
) -> SpatialData:
    """
    Load a project of samples with optional filtering and merging.

    This function loads data organized according to the
    :ref:`data_organization_doc`. It supports loading specific datatypes and
    samples, optionally merging data tables.

    Args:
        %(ProjectSpatialPaths:args)s
        datatypes: A single datatype or a list of datatypes to load.
        modality: The data modality to use for loading (e.g., 'modality_type').
        samples: A single or a list of `SpatialData` objects to load.
                Defaults to `None`, in which case data is loaded based on
                `samples.csv`.
        sampleids: A single or a list of sample IDs to filter.
            Defaults to `None`.
        merge_tables: Whether to merge tables across datatypes after loading.
            Defaults to `False`.
        **kwargs: Keyword arguments for class:`.ProjectSpatialPaths`
            (namely: ``project_path``, ``samples_path``).

    Returns:
        A `SpatialData` object containing the loaded and optionally merged
        data.

    Raises:
        ValueError: If no samples are found for the given `sampleids` or
        `datatypes`.


    .. see also::

        :ref:`data_structure_diagram_doc`:
            - Diagram of the directory structure with path delination and
              descriptions.
    """
    paths = ProjectSpatialPaths(*args, **kwargs)
    datatypes = [datatypes] if isinstance(datatypes, str) else datatypes
    sampleids = [sampleids] if isinstance(sampleids, str) else sampleids
    #
    if samples is None:
        sdatas = []
        samples_csv = read_csv(paths.samples)
        for _, row in samples_csv.iterrows():
            sample = row[PCONST.SAMPLES_ID]
            #
            if sampleids and sample not in sampleids:
                continue
            #
            for datatype in datatypes:
                sdatas.append(
                    loaders_map[modality](
                        sampleid=sample,
                        sample_path=paths.append_project_path(sample),
                        datatype=datatype,
                    )
                )
    else:
        sdatas = samples if isinstance(samples, list) else [samples]
    sdata = sd_concat(sdatas)
    if merge_tables:
        for dtype in AttrsHandler(sdata).table_datatypes.keys():
            sdata = concat_tables(sdata, dtype)
    return sdata
