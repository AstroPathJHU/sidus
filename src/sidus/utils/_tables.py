"""tables utilities."""

import warnings
from collections import defaultdict
from collections.abc import Mapping

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata import concat as anndata_concat
from anndata.acc import (
    A,
    AdRef,
    GraphMapAcc,
    LayerAcc,
    LayerMapAcc,
    MapAcc,
    MetaAcc,
    MultiAcc,
    MultiMapAcc,
    RefAcc,
)
from geopandas import GeoDataFrame
from pandas.api.types import is_string_dtype
from spatialdata import SpatialData
from spatialdata.models import TableModel, get_table_keys

from sidus.logging import LOGDEFS
from sidus.logging.exceptions._base_exceptions import SidusTypeError
from sidus.shared._constants import (
    DCONST,
    MODALITYCONST,
    SIDUSCONST,
    AnnDataCONST,
    AstroPathCONST,
    SpatialDataCONST,
)
from sidus.utils._utils import _as_list, _column_to_category
from sidus.utils.sdata_utils import lookup_element, sidus_element_label


def _table_from_sdata(sdata: SpatialData | AnnData, table_name: str | None = None) -> AnnData:
    """Get a table when input can be either an AnnData or a SpatialData instance.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` instance.
        table_name: The key of the table to retrieve. If None, will return the first table.

    Returns:
        An :class:`~anndata.AnnData` table from the :class:`~spatialdata.SpatialData` instance.
    """
    table = (
        sdata[table_name]
        if table_name is not None and isinstance(sdata, SpatialData)
        else sdata
    )
    if not isinstance(table, AnnData):
        table = "sdata'" if table_name is None else "table_name'"
        msg = f"{table} in 'update_sidus_attrs'"
        expected = f"a SpatialData instance with a key '{table_name}' or an AnnData instance"
        raise SidusTypeError(msg, expected, table_name or sdata)
    #
    return table


def _normalize_sampleid_input(sampleid: list | int | str | None) -> str | None:
    """Normalize the sampleid input to a string or None."""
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
    return str(sampleid) if isinstance(sampleid, (int, str)) else sampleid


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
        - :term:`datatype`
        - :term:`modality`
        - :term:`merged_key` (defaults to "merged")
        - :term:`sampleid_key`


    If a `sampleid` is added, rename the :attr:`~spatialdata.SpatialData.tables`
    `table_name` to ":term:`sampleid` _ `datatype`" if not already set.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` to update.
        table_name: The table key to work on.
        sampleid: If added will be appended with " _  ``datatypey``" and
            prepended with "sampleid _ ". The table will be renamed to this
            if not already set to this or the name without "sampleid _ ".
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
        :term:`merged_key`, :term:`sampleid_key`, and :term:`modality_key`.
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
    sampleid = _normalize_sampleid_input(sampleid)
    #
    if dtype is None or sampleid is None:
        msg = (
            f"Cannot rename table {table_name} without both sampleid and datatype "
            "keys, either provide a sampleid and datatype, or set the sampleid and "
            "datatype in the table's sidus attributes using 'update_sidus_attrs'"
        )
        raise ValueError(msg)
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
        if table_name in table_groups:
            continue
        #
        table_datatypes[keys[0]].append(table_name)
        #
        if keys[2] is not None and keys[2] in table.obs.columns:
            sampleids = list(table.obs[keys[2]].cat.categories)
            datatype_samples[keys[0]] += sampleids
    #
    return table_groups, table_datatypes, datatype_samples


def __get_spatial_keys_from_dataframe(
    data: pd.DataFrame,
    sample_id: str = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    label: str | None = None,
):
    """Convert columns to correct types and find distinct regions.

    Args:
        data: A pandas DataFrame to get the keys from.
        sample_id: The sampleid column (Defaults to ``"sampleid"``).
        region_id: The region key column (Defaults to ``"region"``).
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").

    Returns:
        Updated dataframe and unique regions
    """
    if not is_string_dtype(data[sample_id]):
        data[sample_id] = data[sample_id].astype(str)
    data[sample_id] = data[sample_id].astype("category")
    #
    if "ptype" in data.columns and not isinstance(data["ptype"], pd.CategoricalDtype):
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
):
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
    metadata_ids = list(cells.columns) if metadata_ids is None else metadata_ids
    metadata_ids = [
        col
        for col in metadata_ids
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
    adata.obs = cells.loc[:, metadata_ids]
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


def _validate_table_key_lookup_value(
    column: str | None = None,
    var_column: str | None = None,
    layer_name: str | None = None,
    table_attr: MetaAcc | MultiMapAcc | GraphMapAcc | LayerAcc | LayerMapAcc | None = None,
) -> str | None:
    """Verify that a requested value is stored in an AnnData table."""
    to_verify = column
    #
    if var_column is not None and table_attr in (None, A.var):
        return var_column
    #
    if to_verify is None and table_attr not in (A.var, A.obs):
        if table_attr in (None, A.layers):
            return None if layer_name == "X" else layer_name
        if layer_name is not None:
            return layer_name
    #
    if to_verify is not None:
        return to_verify
    #
    missing_key_msg = (
        f"Malformed lookup for: {column=!r}, {var_column=!r}, {layer_name=!r}, "
        f"{table_attr=!r} Setting all 'None' is only valid as a reference to A.X, "
        f"which should be specified as 'layer' not '{table_attr!r}'."
    )
    raise ValueError(missing_key_msg)


def _get_one_table_value_key(
    table: AnnData,
    column: str | None = None,
    var_column: str | None = None,
    layer_name: str | None = None,
    table_key: str | None = None,
    *,
    required: bool = True,
) -> MetaAcc | MultiMapAcc | GraphMapAcc | LayerAcc | LayerMapAcc | None:
    """Determine where a requested value is stored in an AnnData table."""
    table_attr = (
        table_key
        if table_key is None or not isinstance(table_key, str)
        else getattr(A, table_key)
    )
    # leave undocumented and str only typing for now.
    if table_attr is not None and not isinstance(table_attr, (MapAcc, RefAcc)):
        expected = "None, string, RefAcc, or MapAcc"
        name = "table_key"
        raise SidusTypeError(name, expected, table_key)
    #
    to_verify = _validate_table_key_lookup_value(column, var_column, layer_name, table_attr)
    if to_verify is None and table_attr in (None, A.layers):
        return A.layers
    if table_attr is not None:
        if table_attr in (A.obs, A.var) and to_verify in table[table_attr[None]]:
            return table_attr
        return table_attr if table_attr[to_verify] in table else None
    #
    out = [a for a in (A.var, A.obs) if to_verify in table[a[None]]]
    out.extend([getattr(A, a) for a in A.ATTRS if getattr(A, a)[to_verify] in table])
    pfx = to_verify.split(":", 1)
    out.extend([getattr(A, a) for a in A.ATTRS if getattr(A, a)[pfx[0]] in table])
    #
    if len(set(out)) == 1:
        return out[0]
    if not required:
        return None
    #
    err = (
        "could not be resolved to a valid location"
        if len(out) == 0
        else f"was resolved to multiple locations: {out!r} "
    )
    #
    msg = (
        f"Arguments: {column=!r}, {var_column=!r}, {layer_name=!r}, {table_key=!r} "
        f"{err} in the input AnnData table. "
        "Please check that the names are correct or specify a 'table_key' to resolve "
        "ambiguous references. Valid inputs for column are "
        f"keys in {A.ATTRS}. For awkward arrays, use the format 'column:subcolumn'. "
        "If the column is in a layer, specify the layer name as the column or layer_name. "
        "To specify a var column, use var_column."
    )
    raise KeyError(msg)


def _get_table_value_keys(
    table: AnnData,
    column: str | list[str | None] | None = None,
    var_column: str | list[str | None] | None = None,
    layer_name: str | list[str | None] | None = None,
    table_key: str | list[str | None] | None = None,
    *,
    required: bool = True,
) -> list[AdRef | MultiAcc | None]:
    """Determine where requested values are stored in an AnnData table.

    Returns a list with one entry per requested column. Possible values
    include: 'obs', 'var', 'var_index', 'obsm', 'obsm_awkward'.
    """
    column = _as_list(column, allow_none=True)
    var_column = _as_list(var_column, allow_none=True)
    layer_name = _as_list(layer_name, allow_none=True)
    table_key = _as_list(table_key, allow_none=True)
    #
    keys = [column, var_column, layer_name, table_key]
    #
    mx_len = max(list(map(len, keys)))
    inputs = keys if mx_len == 1 else [x * mx_len if len(x) == 1 else x for x in keys]
    #
    if any(len(x) != mx_len for x in inputs):
        msg = (
            "Input values for 'column', 'var_column', 'layer_name', and 'table_key' must "
            "be 'None', scalar, singletons, or have the same length. "
            f"Got the following lengths: {list(map(len, keys))!r} from inputs: {keys!r}."
        )
        raise ValueError(msg)
    #
    return [
        _get_one_table_value_key(table, col, var_col, layer, _key, required=required)
        for col, var_col, layer, _key in zip(*inputs, strict=True)
    ]


def _merge_vars(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    suffix: str | None = None,
    how: str = DCONST.OUTER_JOIN,
    on: list[str] | None = None,
) -> pd.DataFrame:
    """Merge list of data frames on clone name.

    Args:
        df1: a list of data frames to join
        df2: a list of data frames to join
        suffix: the suffix to add to columns in df2 that are not in df1
        how: the join method
        on: columns to join the tables on
        index: the column to use as the index in the end
    """
    if len(df1) == 0:
        df2 = df2.rename(
            columns={c: f"{c}_{suffix}" for c in df2.columns if c not in df1.columns}
        )
    return df1.merge(df2, on=on, how=how, suffixes=(None, f"_{suffix}"))


# pylint: disable = inconsistent-return-statements
def concat_tables(  # noqa: RET503
    sdata: SpatialData,
    datatype: str | None = None,
    sampleids: list[str] | None = None,
    table_name: str | None = None,
    vars_to_keep: list[str] | None = None,
    *,
    inplace: bool = True,
    **concat_kwargs,
):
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
        vars_to_keep: A list of columns in ``var`` that should be kept.
        inplace: Whether to perform the merge in place or return a new
            :class:`~anndata.AnnData` with the merged table.
        **concat_kwargs: Keyword arguments for :func:`~anndata.concat`.
    """
    _, table_datatypes, datatype_samples = _get_table_groups(sdata)
    adatas = []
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
    for sampleid in sampleids:
        if sampleid not in sdata.tables:
            sid = lookup_element(sdata.tables, sampleid=sampleid, expected=1)[0]
        else:
            sid = sampleid
        #
        adatas.append(sdata[sid])
        #
        if vars_to_keep is not None:
            vars_to_keep = _merge_vars(vars_to_keep, sdata[sid].var.reset_index(), suffix=sid)
    #
    concat_kwargs.setdefault("uns_merge", AnnDataCONST.UNS_MERGE_TYPE)
    concat_kwargs.setdefault("merge", AnnDataCONST.MERGE_TYPE)
    concat_kwargs.setdefault("join", AnnDataCONST.JOIN_TYPE)
    concat_kwargs.setdefault("fill_value", AnnDataCONST.FILL_VALUE)
    #
    with warnings.catch_warnings():
        warnings.simplefilter(LOGDEFS.IGNORE)
        adata = anndata_concat(adatas, **concat_kwargs)
    #
    if vars_to_keep is not None:
        adata.var = vars_to_keep
    #
    # update spatial data attributes in uns
    #
    region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
    adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] = list(
        adata.obs[region_key].cat.categories
    )
    if table_name is None:
        table_name = adata.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]
    #
    if "data_nunique" in adata.uns:
        del adata.uns["data_nunique"]
    #
    if inplace:
        sdata.tables[table_name] = adata
    else:
        return adata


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
