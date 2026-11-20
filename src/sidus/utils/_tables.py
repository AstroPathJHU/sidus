"""tables utilities.

The missing-value rule lives here. A dense read marks a missing entry with a mask and a
ragged read with a ``None`` element; a stored null or ``NaN`` is missing in either.
:func:`~.is_missing` finds missing entries in either form, :func:`~.fill_missing` fills
each ``None`` or masked one and keeps a stored ``NaN``, :func:`~.mask_missing` makes
chosen entries missing, and :func:`~.fill_mask` turns a mask into the plain selection
every consumer reads, each missing entry ``False``.
"""

import warnings
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData, acc
from anndata import concat as anndata_concat
from geopandas import GeoDataFrame
from pandas.api.types import is_string_dtype
from spatialdata import SpatialData
from spatialdata.models import TableModel, get_table_keys

from sidus.logging import LOGDEFS
from sidus.logging.exceptions import SidusTypeError
from sidus.shared._constants import (
    DCONST,
    MODALITYCONST,
    SIDUSCONST,
    AstroPathCONST,
    SpatialDataCONST,
)
from sidus.utils._utils import _column_to_category
from sidus.utils.sdata_utils import lookup_element, sidus_element_label


def _table_from_sdata(sdata: SpatialData | AnnData, table_name: str | None = None) -> AnnData:
    """Get a table when input can be either an AnnData or a SpatialData instance.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` instance.
        table_name: The key of the table to retrieve. If None, will return the first table.

    Returns:
        An :class:`~anndata.AnnData` table from the :class:`~spatialdata.SpatialData` instance.

    Raises:
        KeyError: If `table_name` is given but not found among `sdata`'s tables.
        SidusTypeError: If the resolved input is not an :class:`~anndata.AnnData` instance.
    """
    if isinstance(sdata, SpatialData) and table_name is not None:
        if table_name not in sdata.tables:
            available = list(sdata.tables)
            msg = (
                f"Table {table_name!r} not found in SpatialData instance. "
                f"Available tables: {available!r}."
            )
            raise KeyError(msg)
        table = sdata[table_name]
    else:
        table = sdata
    #
    if not isinstance(table, AnnData):
        argument_name = "table_name" if table_name is not None else "sdata"
        expected = "a SpatialData instance with a valid table_name, or an AnnData instance"
        input_value = table_name if table_name is not None else sdata
        raise SidusTypeError(argument_name, expected, input_value)
    #
    return table


def _normalize_sampleid_input(sampleid: list | int | str | None) -> str | None:
    """Normalize the sampleid input to a string or None.

    A list with a single element is unwrapped to that element. A list with more
    than one element is ambiguous for a single sampleid and normalizes to None.
    """
    if isinstance(sampleid, list):
        if len(sampleid) == 1:
            sampleid = sampleid[0]
        else:
            return None
    if sampleid is None:
        return sampleid
    if not isinstance(sampleid, (int, str)):
        msg = f"sampleid must be a str or int, got {type(sampleid)}"
        raise TypeError(msg)
    return str(sampleid)


def _add_sampleid_to_table(
    table: AnnData,
    sampleid: str | int | list | None = None,
    sampleid_key: str | None = None,
    *,
    force: bool = False,
) -> None:
    """Add a sampleid to a table and update the table key if needed.

    Args:
        table: An :class:`~anndata.AnnData` table to add the sampleid to.
        sampleid: The sampleid to add to the table.
        sampleid_key: The key in the table's obs to use for the sampleid.
        force: If True, overwrite the existing sampleid if it already exists.
    """
    sampleid = _normalize_sampleid_input(sampleid)
    #
    if sampleid_key is None or sampleid is None:
        return
    #
    if sampleid_key not in table.obs.columns:
        table.obs[sampleid_key] = pd.Categorical.from_codes(
            codes=np.zeros(len(table.obs.index), dtype=np.int8),
            categories=[sampleid],
        )
        return
    #
    _column_to_category(table.obs, sampleid_key)
    #
    if sampleid not in list(table.obs[sampleid_key].cat.categories):
        if not force:
            msg = (
                f"The column '{sampleid_key}' already exists in the table "
                f"but does not contain the supplied sampleid {sampleid!r}. "
                "Either use 'force' or update the table manually to make sure the "
                "proper rows are assigned to the provided sampleid."
            )
            raise ValueError(msg)
        table.obs[sampleid_key] = pd.Categorical.from_codes(
            codes=np.zeros(len(table.obs.index), dtype=np.int8),
            categories=[sampleid],
        )


def update_sidus_attrs(
    sdata: SpatialData | AnnData,
    table_name: str | None = None,
    *,
    sampleid: str | int | list | None = None,
    datatype: str | None = None,
    modality: str | None = None,
    merged_key: str | None = None,
    sampleid_key: str | None = None,
    force: bool = False,
) -> None:
    """Update or add the :term:`sidus_attributes` in *tables* of `sdata`.

    Add the key input variables (defined in the parameters section below)
    to new named keys in the :term:`sidus_attributes` of the
    :attr:`~anndata.AnnData.uns`.

    :term:`sidus_attributes` keys:
        - :term:`datatype_key`
        - :term:`modality_key`
        - :term:`merged_key` (defaults to "merged")
        - :term:`sampleid_key`


    This does not rename the table itself; use
    :func:`~sidus.utils._tables.rename_table_with_sampleid` to rename
    :attr:`~spatialdata.SpatialData.tables` entries to include the `sampleid`.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` to update.
        table_name: The table key to work on.
        sampleid: If added, is written to the `sampleid_key` column of the
            table's `obs`. Does not rename the table; see
            :func:`~sidus.utils._tables.rename_table_with_sampleid` for that.
        datatype: A value specifying the ``datatype``. This will be added
            to a "datatype" in the :term:`sidus_attributes`.
        modality: A value specifying the ``modality``. This will be added
            to a "modality" in the :term:`sidus_attributes`.
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the :term:`sidus_attributes` (Defaults to "merged)".
        sampleid_key: A value specifying the column in the
            :attr:`~anndata.AnnData.obs` table indicating the :term:`sampleid`
            of the sample.
        force: If True, overwrite the existing sampleid if it already exists.

    .. seealso::

        :ref:`loading_data` for an example of implementation.
    """
    table = _table_from_sdata(sdata, table_name)
    #
    attrs = dict(table.uns.get(SIDUSCONST.ATTRS_KEY, {}))
    original_attrs = dict(attrs)
    #
    if not attrs:
        if sampleid_key is None and sampleid is not None:
            sampleid_key = SIDUSCONST.SAMPLEID
        attrs = {
            SIDUSCONST.DATATYPE_KEY: datatype,
            SIDUSCONST.MODALITY_KEY: modality,
            SIDUSCONST.MERGED_KEY: merged_key or SIDUSCONST.MERGED_KEY_ID,
            SIDUSCONST.SAMPLEID_KEY: sampleid_key,
        }
    #
    if sampleid_key is None and sampleid is not None:
        sampleid_key = attrs.get(SIDUSCONST.SAMPLEID_KEY)
        if sampleid_key is None:
            sampleid_key = SIDUSCONST.SAMPLEID
    #
    _add_sampleid_to_table(table, sampleid=sampleid, sampleid_key=sampleid_key, force=force)
    #
    new_values = (datatype, modality, merged_key, sampleid_key)
    if all(input_value is None for input_value in new_values):
        if attrs != original_attrs:
            table.uns[SIDUSCONST.ATTRS_KEY] = attrs
        return
    #
    for key, input_value in zip(SIDUSCONST.SIDUS_KEYS, new_values, strict=True):
        if input_value is None:
            continue
        attrs[key] = input_value
    #
    if attrs != original_attrs:
        table.uns[SIDUSCONST.ATTRS_KEY] = attrs


def get_sidus_keys(
    table: SpatialData | AnnData, table_name: str | None = None
) -> tuple[str | None, str | None, str, str | None]:
    """Returns the sidus keys for a table.

    Returns:
        A tuple of the evaluated sidus keys found on the table as :term:`datatype_key`,
        :term:`merged_key`, :term:`sampleid_key`, and :term:`modality_key`. Note this
        order differs from :term:`sidus_attributes`, which
        orders the keys as datatype, modality, merged, sampleid.
    """
    table = _table_from_sdata(table, table_name)
    #
    if SIDUSCONST.ATTRS_KEY not in table.uns:
        update_sidus_attrs(table)
    #
    datatype_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.DATATYPE_KEY]
    modality_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MODALITY_KEY]
    merged_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]
    sampleid_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.SAMPLEID_KEY]
    #
    return datatype_key, merged_key, sampleid_key, modality_key


def is_table_dtype(table: AnnData, dtype: str | None, *, strict: bool = False) -> bool:
    """Return whether the table's datatype matches a requested ``dtype`` filter.

    Args:
        table: The table to check; the datatype is read from its :term:`datatype_key`.
        dtype: The requested datatype filter. ``None`` matches any table.
        strict: Whether a table without a datatype fails a set ``dtype`` filter
            instead of matching it as a wildcard.
    """
    datatype = get_sidus_keys(table)[0]
    if strict:
        return dtype is None or datatype == dtype
    return None in (datatype, dtype) or datatype == dtype


def get_sampleid(
    table: SpatialData | AnnData, table_name: str | None = None
) -> list[str] | None:
    """Get the sampleid from a table.

    Returns:
        The sampleid found in the table's :term:`sidus_attributes` or None if not found.
    """
    table = _table_from_sdata(table, table_name)
    #
    if SIDUSCONST.ATTRS_KEY not in table.uns:
        update_sidus_attrs(table)
    #
    sampleid_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.SAMPLEID_KEY]
    if sampleid_key not in table.obs.columns:
        return None
    #
    _column_to_category(table.obs, sampleid_key)
    return list(table.obs[sampleid_key].cat.categories)


def rename_table_with_sampleid(
    sdata: SpatialData,
    table_name: str | None = None,
    sampleid: str | int | list | None = None,
    datatype: str | None = None,
    modality: str | None = None,
    merged_key: str | None = None,
    sampleid_key: str | None = None,
    *,
    force: bool = False,
) -> None:
    """Rename a table in the SpatialData instance to include the sampleid."""
    if table_name is None or table_name not in sdata:
        msg = f"Table '{table_name}' not found in SpatialData instance."
        raise ValueError(msg)
    #
    dtype = datatype or get_sidus_keys(sdata, table_name)[0]
    sampleid = sampleid or get_sampleid(sdata, table_name)
    normalized_sampleid = _normalize_sampleid_input(sampleid)
    #
    if dtype is None or normalized_sampleid is None:
        if isinstance(sampleid, list) and len(sampleid) > 1:
            msg = (
                f"Cannot rename table {table_name}: sampleid resolved to the "
                f"multi-element list {sampleid!r}, which is ambiguous for a single "
                "table. Provide a single sampleid explicitly."
            )
        else:
            msg = (
                f"Cannot rename table {table_name} without both sampleid and datatype "
                "keys, either provide a sampleid and datatype, or set the sampleid and "
                "datatype in the table's sidus attributes using 'update_sidus_attrs'"
            )
        raise ValueError(msg)
    sampleid = normalized_sampleid
    #
    update_sidus_attrs(
        sdata,
        table_name=table_name,
        sampleid=sampleid,
        datatype=datatype,
        modality=modality,
        merged_key=merged_key,
        sampleid_key=sampleid_key,
        force=force,
    )
    #
    keys = get_sidus_keys(sdata[table_name])
    dtype, merged_key, sampleid_key, modality = keys
    #
    unlabeled = sidus_element_label(sampleid, dtype)
    labeled = sidus_element_label(sampleid, dtype, sample_label=True)
    #
    if table_name in (labeled, unlabeled):
        return
    #
    sdata[unlabeled] = sdata[table_name]
    del sdata[table_name]


def _get_table_groups(
    sdata: SpatialData | Mapping[str, AnnData],
    elements: list[str] | None = None,
) -> tuple[defaultdict, defaultdict, defaultdict]:
    """Fill the attributes from :attr:`~spatialdata.SpatialData.tables`.

    Returns:
        tuple: dictionaries with keys for each :term:`merged_key`,
            :term:`datatype_key`, and :term:`sampleid_key` found
            in the tables and values indicating the corresponding tables
            or samples.
    """
    table_groups = defaultdict(list)
    table_datatypes = defaultdict(list)
    datatype_samples = defaultdict(list)
    #
    if isinstance(sdata, SpatialData):
        tables = sdata.tables
    elif isinstance(sdata, Mapping):
        tables = sdata
    else:
        msg = f"Input must be a SpatialData instance or a mapping of tables, got {type(sdata)}"
        raise TypeError(msg)
    #
    if elements is None:
        elements = list(tables.keys())
    #
    for table_name, table in tables.items():
        #
        if table_name not in elements:
            continue
        #
        keys = get_sidus_keys(table)
        #
        table_groups[keys[1]].append(table_name)
        # table is itself a merged table -- skip from datatype/sample groups
        if table_name in table_groups:
            continue
        #
        table_datatypes[keys[0]].append(table_name)
        #
        if keys[2] is not None and keys[2] in table.obs.columns:
            _column_to_category(table.obs, keys[2])
            sampleids = list(table.obs[keys[2]].cat.categories)
            datatype_samples[keys[0]] += sampleids
    #
    return table_groups, table_datatypes, datatype_samples


def __get_spatial_keys_from_dataframe(
    data: pd.DataFrame,
    sample_id: str = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    label: str | None = None,
) -> tuple[pd.DataFrame, list[str], str, list[str]]:
    """Convert columns to correct types and find distinct regions.

    Args:
        data: A pandas DataFrame to get the keys from.
        sample_id: The sampleid column (Defaults to ``"sampleid"``).
        region_id: The region key column (Defaults to ``"region"``).
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").

    Returns:
        The updated dataframe, the unique regions, the resolved label, and the
        unique sample ids.
    """
    if not is_string_dtype(data[sample_id]):
        data[sample_id] = data[sample_id].astype(str)
    data[sample_id] = data[sample_id].astype("category")
    #
    if "ptype" in data.columns and not isinstance(data["ptype"].dtype, pd.CategoricalDtype):
        data["ptype"] = data["ptype"].astype(int)
        data["ptype"] = data["ptype"].astype("category")
    # sample_keys
    samples = list(data[sample_id].unique())
    #
    if label is None:
        label = sidus_element_label(samples[0], MODALITYCONST.MIF_DATATYPE, sample_label=True)
    #
    if region_id not in data.columns:
        msg = "add region_id to data"
        raise ValueError(msg)
    _column_to_category(data, region_id)
    regions = list(data[region_id].unique())
    #
    return data, regions, label, samples


def add_table_from_dataframe(
    sdata: SpatialData,
    cells: pd.DataFrame,
    expression_ids: list[str],
    metadata_ids: list[str] | None = None,
    sample_id: str = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    instance_id: str = AstroPathCONST.CELLID,
    coordinate_ids: list[str] | None = None,
    label: str | None = None,
    datatype: str = "misc",
    modality: str | None = "misc",
    merged_key: str | None = None,
    uns: str | None = None,
) -> None:
    """Add a :class:`~pandas.DataFrame` to the tables element.

    The input is converted to a :class:`~anndata.AnnData` which
    is subsequently added to the :class:`~spatialdata.SpatialData`.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        cells: A :class:`~pandas.DataFrame` to add to the instance.
        expression_ids: A list of expression columns to use for the
            `var` elements of :class:`~anndata.AnnData`.
        metadata_ids: Optional metadata columns to retain in ``obs``.
        sample_id: The sampleid column (Defaults to "sampleid").
        region_id: The column to use for the region key (Defaults to "region").
        instance_id: The column used for matching obs to the region key
            (Defaults to "cellid").
        coordinate_ids: A list of coordinate columns to use
            (Defaults to 'px', 'py').
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").
        datatype: for :term:`sidus_attributes` (Defaults to "misc")
        modality: for :term:`sidus_attributes` (Defaults to "misc")
        merged_key: for :term:`sidus_attributes` (Defaults to "merged")
        uns: Optional payload stored under ``astropath_keys`` in table ``uns``.
    """
    #
    cells.columns = map(str.lower, cells.columns)
    cells, regions, label, sampleids = __get_spatial_keys_from_dataframe(
        cells, sample_id, region_id, label
    )
    #
    if coordinate_ids is None:
        coordinate_ids = SIDUSCONST.CELLS_POSITIONS
    #
    metadata = list(cells.columns) if metadata_ids is None else metadata_ids
    metadata = [
        col
        for col in metadata
        if col not in expression_ids + coordinate_ids and col in cells.columns
    ]
    #
    adata = AnnData(
        X=cells[expression_ids].to_numpy(),
        obs={"obs_names": cells[instance_id].astype(str)},
        var=pd.DataFrame(index=expression_ids),
        obsm={SpatialDataCONST.SPATIAL: cells[coordinate_ids].to_numpy()},
    )
    cells.index = cells.index.astype(str)
    adata.obs = cells.loc[:, metadata]
    sdata[label] = TableModel.parse(
        adata, instance_key=instance_id, region=regions, region_key=region_id
    )
    if uns is not None:
        sdata[label].uns["astropath_keys"] = uns
    #
    update_sidus_attrs(
        sdata=sdata,
        table_name=label,
        sampleid=sampleids,
        datatype=datatype,
        modality=modality,
        merged_key=merged_key,
    )


def _fullfill_required_table_key(
    out: list | None, column_key: str | None = None, *, required: bool = True
) -> acc.MetaAcc | acc.MultiMapAcc | acc.GraphMapAcc | acc.LayerAcc | acc.LayerMapAcc | None:
    """Validate that the 'required' input contract is maintained.

    Required key as ``False`` without a found table is a pass through, with
    ``True`` it's an error.
    """
    if isinstance(out, list) and len(set(out)) == 1:
        return out[0]
    if not required:
        return None
    #
    err = (
        f"could not be resolved to a valid location for table key {out}."
        if not isinstance(out, list)
        else (
            "could not be resolved to a valid location"
            if len(out) == 0
            else f"was resolved to multiple locations: {out!r} "
        )
    )
    #
    msg = (
        f"Arguments: {column_key=!r}, {err} in the input AnnData table. Please check "
        "that the column inputs are correct or specify a 'table_key' to resolve ambiguous "
        "references."
    )
    raise KeyError(msg)


def _names_axis_index(
    table: AnnData,
    key: acc.MetaAcc | acc.MultiMapAcc | acc.GraphMapAcc | acc.LayerAcc | acc.LayerMapAcc,
    column_key: str | None,
) -> bool:
    """Whether ``column_key`` is the name of, or a value in, the axis index ``key`` addresses.

    Only the ``obs`` and ``var`` frames carry an index; any other key answers ``False``. An
    unnamed index is matched by value alone.
    """
    if key not in (acc.A.obs, acc.A.var):
        return False
    index = table[key].index
    return column_key in index or (index.name is not None and column_key == index.name)


def _verify_table_key(
    table: AnnData,
    column_key: str | None = None,
    table_key: str | None = None,
    *,
    required: bool = True,
) -> acc.MetaAcc | acc.MultiMapAcc | acc.GraphMapAcc | acc.LayerAcc | acc.LayerMapAcc | None:
    """Determine where a requested value is stored in an AnnData table."""
    if isinstance(table_key, str):
        resolved_key = getattr(acc.A, table_key.replace("A.", ""))  # raises if not valid
    # leave below undocumented and str only typing for now.
    elif table_key is not None and not isinstance(table_key, (acc.MapAcc, acc.RefAcc)):
        expected = "None, string, RefAcc, or MapAcc"
        name = "table_key"
        raise SidusTypeError(name, expected, table_key)
    else:
        resolved_key = table_key
    #
    if column_key is None and resolved_key in (None, acc.A.layers):
        return acc.A.layers
    if resolved_key is not None:
        # the whole key first, then a colon path's prefix, as the bare route below
        if (
            _names_axis_index(table, resolved_key, column_key)
            or resolved_key[column_key] in table
            or (
                column_key is not None
                and ":" in column_key
                and resolved_key[column_key.split(":", 1)[0]] in table
            )
        ):
            return resolved_key
        return _fullfill_required_table_key(resolved_key, column_key, required=required)
    #
    out = [a for a in (acc.A.var, acc.A.obs) if _names_axis_index(table, a, column_key)]
    out.extend(
        [getattr(acc.A, a) for a in acc.A.ATTRS if getattr(acc.A, a)[column_key] in table]
    )
    pfx = column_key.split(":", 1)
    out.extend([getattr(acc.A, a) for a in acc.A.ATTRS if getattr(acc.A, a)[pfx[0]] in table])
    locations = list(dict.fromkeys(out))  # the scans overlap; name each location once
    return _fullfill_required_table_key(locations, column_key, required=required)


def _collect_tables(
    sdata: SpatialData, datatype: str | None = None, sampleids: list[str] | None = None
) -> dict[str, AnnData]:
    """Collect the tables for a concat tables request."""
    _, table_datatypes, datatype_samples = _get_table_groups(sdata)
    #
    if sampleids is None:
        if datatype is None or datatype not in table_datatypes:
            msg = (
                "Must provide either `sampleids` or `datatype` to merge tables"
                " and `datatype` must be in sdata_types.table_datatypes"
            )
            raise ValueError(msg)
        sampleids = datatype_samples[datatype]
    else:
        sampleids = [str(sample) for sample in sampleids]
    #
    samples = [
        (
            sampleid
            if sampleid in sdata.tables
            else lookup_element(sdata.tables, sampleid=sampleid, expected=1)[0]
        )
        for sampleid in sampleids
    ]
    return {sampleid: sdata[sampleid] for sampleid in samples}


def _merge_var_columns(
    vars_to_keep: list[str] | None, tables: dict[str, AnnData]
) -> pd.DataFrame | None:
    """Merge var columns."""
    if vars_to_keep is None:
        return None
    sample1, table1 = next(iter(tables.items()))
    cols = [c for c in vars_to_keep if c in table1.var]
    merged_vars = table1.var[cols]
    for sid, adata in tables.items():
        if sid == sample1:
            continue
        cols = [c for c in vars_to_keep if c in adata.var]
        merged_vars = merged_vars.join(
            adata.var[cols], how=DCONST.OUTER_JOIN, rsuffix=f"_{sid}"
        )
    return merged_vars


def _merge_with_var(
    vars_to_keep: list[str] | None,
    tables: dict[str, AnnData],
    join: str = "outer",
    merge: str = "unique",
    uns_merge: str = "unique",
    fill_value: int = 0,
    **kwargs,
) -> AnnData:
    """Join each table's requested ``var`` columns, suffixed by `samples` on collision.

    Performs an obs join, which drops the metadata columns on anndata concat by default.

    Args:
        vars_to_keep: Columns in ``var`` that should be kept.
        tables: A dictionary of the tables being merged, keys are sampleids and the
            values are the tables.
        join: how to joins the table.
        merge: how to merge the tables. see anndata documentation for details.
        uns_merge: how to merge the uns dictionary when merging tables.
        fill_value: how to fill na values.
        kwargs: keyword arguments for anndata concat.

    Returns:
        The columns in `vars_to_keep` present on each table, indexed by var_names.
    """
    merged_vars = _merge_var_columns(vars_to_keep, tables)
    #
    with warnings.catch_warnings():
        warnings.simplefilter(LOGDEFS.IGNORE)
        adata = anndata_concat(
            tables,
            join=join,
            merge=merge,
            uns_merge=uns_merge,
            fill_value=fill_value,
            **kwargs,
        )
    #
    if merged_vars is not None:
        overlap = adata.var.columns.intersection(merged_vars.columns)
        adata.var = adata.var.drop(columns=overlap).join(merged_vars.reindex(adata.var_names))
    #
    return adata


def concat_tables(
    sdata: SpatialData,
    datatype: str | None = None,
    sampleids: list[str] | None = None,
    table_name: str | None = None,
    vars_to_keep: list[str] | None = None,
    *,
    inplace: bool = True,
    **kwargs,
) -> AnnData | None:
    """Merge the :class:`~spatialdata.SpatialData` tables data from ``var``.

    This function enables merging :class:`~anndata.AnnData` tables from
    a :class:`~spatialdata.SpatialData` object while keeping some of
    the ``var`` columns.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` to perform the merge
            on.
        datatype: The ``datatype`` group to merge. See
            ``update_sidus_attrs`` for details on the key.
        sampleids: A list of sampleids to merge. If None, will merge all
            tables with the specified ``datatype``.
        table_name: The name of the merged table. If None, will be set to
            the value of the "merged_key" sidus attribute.
        vars_to_keep: A list of columns in ``var`` that should be kept. Values
            are joined onto the merged table's ``var`` by var_names; columns
            that collide across tables are suffixed with the resolved table
            key (e.g. ``var_col_pt14_rna``), not the source sampleid.
        inplace: Whether to perform the merge in place or return a new
            :class:`~anndata.AnnData` with the merged table.
        **kwargs: Keyword arguments for :func:`~anndata.concat`.

    Returns:
        The merged :class:`~anndata.AnnData` when `inplace` is False, otherwise
        None (the merged table is added to `sdata` under `table_name`).
    """
    #
    tables = _collect_tables(sdata, datatype, sampleids)
    table = _merge_with_var(vars_to_keep, tables, **kwargs)
    # update spatial data attributes in uns
    region_key = table.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
    table.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] = list(
        table.obs[region_key].cat.categories
    )
    if table_name is None:
        table_name = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]
    #
    if "data_nunique" in table.uns:
        del table.uns["data_nunique"]
    #
    if inplace:
        sdata.tables[table_name] = table
    #
    return None if inplace else table


def _get_table_keys(table: AnnData) -> tuple[list[str] | None, str | None, str | None]:
    """Get the spatialdata attrs from a table without raising an error if not present.

    Convience function to model spatialdata's own without raising.

    Returns:
        A tuple of the region, region_key, and instance_key from the table's uns attributes.
    """
    attrs = table.uns.get(TableModel.ATTRS_KEY) or {}
    regions = attrs.get(TableModel.REGION_KEY)
    #
    return (
        [regions] if isinstance(regions, str) else list(regions or []),
        attrs.get(TableModel.REGION_KEY_KEY),
        attrs.get(TableModel.INSTANCE_KEY),
    )


def _get_regions_in_table(
    table: AnnData, ganno: GeoDataFrame, instance_key: str | None = None
) -> GeoDataFrame:
    """Get the regions present in a table based on region key.

    Args:
        table: The AnnData table to get regions from.
        ganno: The GeoDataFrame with region annotations.
        instance_key: Optional instance key override for obs/shape alignment.

    Returns:
        A GeoDataFrame with regions present in the table.
    """
    if instance_key is None:
        _, _, instance_key = get_table_keys(table)
    #
    if instance_key == ganno.index.name:
        common_mask = ganno.index.isin(table.obs.loc[:, instance_key])
    else:
        common_mask = ganno[instance_key].isin(table.obs.loc[:, instance_key])
    #
    return ganno.loc[common_mask, :]


def _awkward_mask_like(
    array: ak.Array, field: str | None = None, *, include: bool = True
) -> ak.Array:
    """Return a boolean mask with the same ragged shape as awkward rows.

    Args:
        array: The awkward array to create a mask for.
        field: The field to use for the mask. If None, the mask will be created
            for the entire array.
        include: If True, the mask will be True for all elements. If False, the
            mask will be False for all elements.

    Returns:
        A boolean mask with the same ragged shape as the input array.
    """
    op = np.ones_like if include else np.zeros_like
    if field is not None:
        return op(array[field], dtype=bool)
    return op(array, dtype=bool)


def _validate_awkward_field(array: ak.Array, field: str) -> None:
    """Raise if ``field`` is not present in the Awkward array.

    Args:
        array: The Awkward array to validate.
        field: The field to validate.

    Raises:
        KeyError: If the field is not present in the Awkward array.
    """
    if field is not None and field in ak.fields(array):
        return
    msg = f"Invalid Awkward field {field!r}. Expected one of {ak.fields(array)!r}."
    raise KeyError(msg)


def _get_awkward_field_from_iter(
    field: str | list[str], table: AnnData | None = None, array: ak.Array | None = None
) -> ak.Array:
    """Get the awkward field from a table.obsm field or an array.

    Args:
        field: The field to get from the awkward array. Can be a string or a list
            of strings for nested fields.
        table: The AnnData table to get the field from.
        array: The awkward array to get the field from.

    Returns:
        The awkward array with the requested field.

    Raises:
        ValueError: If both table and array are provided or if neither is provided.
        KeyError: If the field is not found in the table.obsm or array.
        KeyError: If the field is not found in the nested fields of the awkward array.
    """
    if (table is array is None) or (table is not None and array is not None):
        msg = "Must provide either a table or an array, but not both."
        raise ValueError(msg)
    #
    to_validate = field.split(":") if isinstance(field, str) else list(field)
    #
    if array is not None:
        _validate_awkward_field(array, to_validate[0])
        obsm_field = array[to_validate[0]]
    elif to_validate[0] in table.obsm:
        obsm_field = table.obsm[to_validate[0]]
    else:
        msg = (
            f"Invalid Awkward field {field!r}. Field was not found in "
            f"table.obsm. Available fields: {list(table.obsm.keys())!r}."
        )
        raise KeyError(msg)
    #
    if len(to_validate) == 1:
        return obsm_field
    #
    for group in to_validate[1:]:
        _validate_awkward_field(obsm_field, group)
        obsm_field = obsm_field[group]
    #
    return obsm_field


def _check_awkward_compatibility(array_fields: Sequence[ak.Array]) -> bool:
    """Whether every ragged ``array`` has the same jagged layout.

    Two obsm arrays under different names combine element-wise whenever
    their rows line up -- per-element annotations of one neighbour list,
    say. Names are not the question, layouts are, so this compares the
    layouts rather than assuming a shared name implies a shared shape.

    Compared against the schema, and against ``offsets`` where both are
    ``ListOffsetArray``, which is the layout itself rather than a summary
    of it. A table that diverges from the schema still fails at execution,
    where awkward reports it as "cannot broadcast nested list".
    """
    layouts = [ak.to_layout(array) for array in array_fields]
    if all(isinstance(layout, ak.contents.ListOffsetArray) for layout in layouts):
        first = np.asarray(layouts[0].offsets)
        return all(np.array_equal(first, np.asarray(other.offsets)) for other in layouts[1:])
    #
    counts = [ak.to_numpy(ak.num(array)) for array in array_fields]
    return all(np.array_equal(counts[0], other) for other in counts[1:])


def is_missing(data: Any) -> np.ndarray | ak.Array:
    """Return where ``data`` is missing: a null or ``NaN`` value, or a masked entry.

    A ragged read is missing at each ``None`` or ``NaN`` element.
    """
    if isinstance(data, ak.Array):
        return ak.is_none(ak.nan_to_none(data), axis=-1)
    if isinstance(data, pd.api.extensions.ExtensionArray):
        return np.asarray(pd.isna(data))
    return np.ma.getmaskarray(data) | pd.isna(np.ma.getdata(data))


def fill_missing(data: Any, value: Any) -> np.ndarray | ak.Array:
    """Return ``data`` with ``value`` at each ``None`` element or masked entry.

    A stored ``NaN`` is kept, so a plain array passes through unchanged.
    """
    if isinstance(data, ak.Array):
        return ak.fill_none(data, value)
    return np.ma.filled(data, value)


def mask_missing(data: Any, missing: Any) -> np.ma.MaskedArray | ak.Array:
    """Return ``data`` made missing where ``missing`` is ``True``.

    A ragged read takes ``None`` there; a dense read is masked there.
    """
    if isinstance(data, ak.Array):
        return ak.mask(data, ~missing)
    return np.ma.masked_array(data, mask=missing)


def fill_mask(mask: Any) -> np.ndarray | ak.Array:
    """Return ``mask`` as the plain boolean selection it makes, each missing entry ``False``.

    Every place a mask is consumed, to keep rows, cut a table, or select elements, reads it
    through this rule, so a missing entry selects nothing.

    Args:
        mask: A mask in the shape it was read in: a boolean :class:`~numpy.ndarray`, a
            boolean :class:`~numpy.ma.MaskedArray` whose masked entries are missing, or an
            :class:`~awkward.Array` that may carry ``None`` elements.

    Returns:
        A boolean :class:`~awkward.Array` for a ragged mask, otherwise a boolean
        :class:`~numpy.ndarray`.
    """
    return (
        ak.fill_none(mask, value=False)
        if isinstance(mask, ak.Array)
        else np.asarray(np.ma.filled(mask, fill_value=False), dtype=bool)
    )
