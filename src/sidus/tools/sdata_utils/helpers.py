"""
Helpers for interacting with :class:`~spatialdata.SpatialData`.
"""

from collections import defaultdict
import logging
from re import compile as re_compile
from typing import Union, Optional
import warnings

from anndata import AnnData, concat as anndata_concat
from geopandas import GeoDataFrame
from numpy import ndarray
from pandas import DataFrame, concat
from spatialdata import SpatialData
from spatialdata.models import TableModel, get_table_keys
from xarray import DataArray, DataTree

from ...logging import LOGDEFS
from ...shared._constants import (
    DCONST,
    AnndataCONST,
    SIDUSCONST,
    SpatialDataCONST as SDCONST,
)
from ...shared._docs import _docstring
from .._utils import _column_to_category, SIDUSRAND


def sidus_element_label(
    sampleid: Union[str, int],
    element_label: str,
    sample_label: Optional[Union[bool, str]] = None,
) -> str:
    """Generalize element label creation"""
    if sample_label is not None:
        if isinstance(sample_label, bool):
            return DCONST.LABEL_SPACER.join(
                (SIDUSCONST.SAMPLE_LABEL, str(sampleid), element_label)
            )
        return DCONST.LABEL_SPACER.join(
            (sample_label, str(sampleid), element_label)
        )
    return DCONST.LABEL_SPACER.join((str(sampleid), element_label))


# pylint: disable=too-many-branches
def update_sidus_attrs(
    sdata: SpatialData,
    table_key: str,
    datatype_key: Optional[str] = None,
    modality_key: Optional[str] = None,
    merged_key: Optional[str] = None,
    sampleid_key: Optional[str] = None,
    sampleid: Optional[Union[str, int, list]] = None,
) -> SpatialData:
    """
    Update or add the :term:`sidus attributes` in *tables* of `sdata`.

    Add the key input variables (defined in the parameters section below)
    to new named keys in the :term:`sidus attributes` of the
    :attr:`~anndata.AnnData.uns`. We call these the :term:`sidus attributes`.

    :term:`sidus attributes` keys:
        - :term:`datatype_key`
        - :term:`modality_key`
        - :term:`merged_key` (defaults to "merged")
        - :term:`sampleid_key`


    If a `sampleid` is added, rename the :attr:`~spatialdata.SpatialData.tables`
    `table_key` to ":term:`sampleid`\\_`datatype_key`" if not already set.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` to update.
        table_key: The table key to work on.
        datatype_key: A value specifying the ``datatype``. This will be added
            to a "datatype_key" in the :term:`sidus attributes`.
        modality_key: A value specifying the ``modality``. This will be added
            to a "modality_key" in the :term:`sidus attributes`.
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the :term:`sidus attributes` (Defaults to "merged)".
        sampleid_key: A value specifying the column in the
            :attr:`~anndata.AnnData.obs` table indicating the :term:`sampleid`
            of the sample.
        sampleid: If added will be appended with "_\\ ``datatype_key``" and
            prepended with "sampleid\\_". The table will be renamed to this
            if not already set to this or the name without "sampleid\\_".

    .. seealso::

        :ref:`loading_data` for an example of implementation.
    """
    attrs = sdata[table_key].uns.get(SIDUSCONST.ATTRS_KEY, {})
    #
    if datatype_key:
        attrs[SIDUSCONST.DATATYPE_KEY] = datatype_key
    elif not attrs.get(SIDUSCONST.DATATYPE_KEY):
        raise ValueError(
            "datatype key must be supplied on initial attribute definition"
        )
    #
    if modality_key:
        attrs[SIDUSCONST.MODALITY_KEY] = modality_key
    elif not attrs.get(SIDUSCONST.MODALITY_KEY):
        raise ValueError(
            "modality key must be supplied on initial attribute definition"
        )
    #
    if merged_key:
        attrs[SIDUSCONST.MERGED_KEY] = merged_key
    elif not attrs.get(SIDUSCONST.MERGED_KEY):
        attrs[SIDUSCONST.MERGED_KEY] = SIDUSCONST.MERGED_KEY_ID
    #
    if sampleid_key:
        attrs[SIDUSCONST.SAMPLEID_KEY] = sampleid_key
    elif not attrs.get(SIDUSCONST.SAMPLEID_KEY):
        attrs[SIDUSCONST.SAMPLEID_KEY] = SIDUSCONST.SAMPLE_LABEL
    #
    if sampleid is not None:
        if isinstance(sampleid, list) and len(sampleid) == 1:
            sampleid = sampleid[0]
        if isinstance(sampleid, (str, int)):
            new_key = (
                sidus_element_label(sampleid, attrs[SIDUSCONST.DATATYPE_KEY]),
                sidus_element_label(
                    sampleid, attrs[SIDUSCONST.DATATYPE_KEY], True
                ),
            )
            #
            if table_key not in new_key:
                sdata[new_key[0]] = sdata[table_key]
                del sdata[table_key]
                table_key = new_key[0]
            #
            if (
                attrs[SIDUSCONST.SAMPLEID_KEY]
                not in sdata[table_key].obs.columns
            ):
                sdata[table_key].obs[attrs[SIDUSCONST.SAMPLEID_KEY]] = sampleid
    #
    if attrs[SIDUSCONST.SAMPLEID_KEY] not in sdata[table_key].obs.columns:
        sdata[table_key].obs[attrs[SIDUSCONST.SAMPLEID_KEY]] = table_key
    #
    sdata[table_key].uns[SIDUSCONST.ATTRS_KEY] = attrs
    _column_to_category(sdata[table_key].obs, attrs[SIDUSCONST.SAMPLEID_KEY])
    #
    return sdata


def lookup_element(
    element,
    label: Optional[str] = None,
    sampleid: Optional[Union[str, int]] = None,
    exclusive_label: bool = False,
    expected_n: Optional[int] = None,
) -> list:
    """
    Lookup an ``element`` for a ``sampleid`` with a ``label``.

    :class:`.AstroSample` labels the elements by prefixing with
    "sampleid\\_\\ ``sampleid``\\_<element_identifier>".
    We can then lookup sample specific elements with this method.
    Below are examples of different elements with this label format.

    Default Images Labels:
        - "sampleid\\_\\ ``sampleid``\\_image"
        - EX: "sampleid_1_image"

    Default Annotations Labels:
        - "sampleid\\_\\ ``sampleid``\\_\\annotations"
        - EX: "sampleid_1_annotations"

    Default Cells Labels:
        - "sampleid\\_\\ ``sampleid``\\_\\cell_geoms"
        - "sampleid\\_\\ ``sampleid``\\_\\cell_points"
        - "sampleid\\_\\ ``sampleid``\\_\\cell_geoms"

    .. note::

        Spaces in annotation names from the database are replaced with
        "-".

    Args:
        element: The spatial data element to perform the lookup on
            (EX: 'images', 'shapes', 'tables').
        label: A specific :class:`.AstroSample` label (EX: "_images",
            "_rgb", "_cell_geoms", "_annotations", ...).
        sampleid: By default, the lookup is performed using the
            current ``sampleid``, passing a
            sampleid will lookup keys for that sample instead.

    Returns:
        A list of all matching keys.
    """
    element_name = type(element).__name__

    #
    def _ok(output):
        if expected_n is None:
            return output
        if len(output) == 0:
            raise ValueError(
                f"Could not find any matching elements for"
                f" (label: {label}, sampleid: {sampleid}) in {element_name}"
            )
        if len(output) != expected_n:
            raise ValueError(
                f"Expected {expected_n} elements, but found"
                f" {len(output)} elements: {output}"
                f" (label: {label}, sampleid: {sampleid}) in {element_name}"
            )
        return output

    if not isinstance(element, list):
        element = list(element.keys())
    #
    if label is not None and not isinstance(label, str):
        raise TypeError(
            f"lookup element label must be a string, got {type(label)}"
        )
    #
    if sampleid is not None and not isinstance(sampleid, (str, int)):
        raise TypeError(
            f"lookup sampleid must be a string or int, got {type(sampleid)}"
        )
    #
    if label and sampleid and f"{sampleid}_" not in label:
        preferred = DCONST.LABEL_SPACER.join([f"{sampleid}", label])
        if preferred in element:
            return _ok([preferred])
    #
    if label is not None and label in element:
        return _ok([label])
    #
    if label is None and sampleid is None:
        raise ValueError(
            f"Either 'element label' or 'sampleid' must be provided"
            f" for lookup in {element_name}."
        )
    #
    if sampleid is not None:
        sample_search_str = DCONST.LABEL_SPACER.join(
            (
                f"^(?:{SIDUSCONST.SAMPLE_LABEL}",
                f")?{sampleid}{DCONST.LABEL_SPACER}",
            )
        )
    else:
        sample_search_str = ""
    #
    if label is not None:
        search_str = f".*{DCONST.LABEL_SPACER}".join(
            (sample_search_str, f"{label}$")
        )
    else:
        search_str = sample_search_str
    #
    matched_elements = list(filter(re_compile(search_str).match, element))
    #
    if matched_elements or exclusive_label:
        return _ok(matched_elements)
    #
    if sampleid is not None:
        return _ok(list(filter(re_compile(sample_search_str).match, element)))
    #
    return _ok([])


def get_sidus_keys(table: AnnData) -> tuple[str, str, str]:
    """
    Returns the sidus keys for a table.

    Returns a tuple as :term:`datatype_key`, :term:`merged_key`,
    :term:`sampleid_key`, :term:`modality_key`.
    """
    if not isinstance(table, AnnData):
        raise ValueError("input must be a AnnData instance to get keys")

    datatype_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.DATATYPE_KEY]
    modality_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MODALITY_KEY]
    merged_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]
    sampleid_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.SAMPLEID_KEY]
    #
    return datatype_key, merged_key, sampleid_key, modality_key


class AttrsHandler:
    """
    Class for handling the :term:`sidus attributes` keys for all tables.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` instance.
    """

    sdata: SpatialData
    """
    The :class:`~spatialdata.SpatialData` instance.
    """
    table_groups: defaultdict
    """
    A dictionary with keys for the :term:`merged_key` of each
    :attr:`~spatialdata.SpatialData.tables` in the `sdata` and
    values indicating the corresponding
    :attr:`~spatialdata.SpatialData.tables`. This key specifies a set
    of samples that should be analyzed together and is what is used to name
    the sames using :func:`.concat_tables`.
    """
    table_datatypes: defaultdict
    """
    A dictionary with keys for each :term:`datatype_key` of each
    :attr:`~spatialdata.SpatialData.tables` in the `sdata` and
    values indicating the corresponding
    :attr:`~spatialdata.SpatialData.tables`.
    """
    datatype_samples: defaultdict
    """
    A dictionary with keys for each :term:`datatype_key` of each
    :attr:`~spatialdata.SpatialData.tables` in the `sdata` and
    values indicating the corresponding samples.
    """

    def __init__(self, sdata: SpatialData):
        #
        if isinstance(sdata, AnnData):
            sdata_log = logging.getLogger(LOGDEFS.SPATIAL_DATA_LOGGER)
            sdata_init_level = sdata_log.level
            sdata_log.setLevel(logging.ERROR)
            #
            with warnings.catch_warnings():
                warnings.simplefilter(LOGDEFS.IGNORE)
                sdata = SpatialData(tables={"table": sdata})
            #
            sdata_log.setLevel(sdata_init_level)
            #
            update_sidus_attrs(
                sdata,
                SDCONST.TABLE_ID,
                datatype_key="unknown",
                modality_key="unknown",
            )
        #
        if not isinstance(sdata, SpatialData):
            raise TypeError(
                "sdata must be an instance of spatialdata.SpatialData"
                " or anndata.AnnData"
            )
        self.sdata: SpatialData = sdata
        self.__get_table_groups()

    def __get_table_groups(self) -> None:
        """
        Fill the attributes.
        """
        self.table_groups = defaultdict(list)
        self.table_datatypes = defaultdict(list)
        self.datatype_samples = defaultdict(list)
        #
        for table_key, table in self.sdata.tables.items():
            keys = get_sidus_keys(table)
            self.table_groups[keys[1]].append(table_key)
            if table_key in self.table_groups:
                continue
            self.table_datatypes[keys[0]].append(table_key)
            sampleids = list(table.obs[keys[2]].cat.categories)
            self.datatype_samples[keys[0]] += sampleids


@_docstring.interpd
class DataTypeView(AttrsHandler):
    """
    Class for accessing tables in `sdata` with the same `datatype`.

    This class is used as an accessor for many of the methods that are applied
    to all samples of a particular datatype using the :term:`datatype_key`
    to group samples of a datatype. Also references a project table for the
    group using the :term:`merged_key`. By applying a `table_name` this
    can reference a single table instead of the entire group.

    Args:
        %(AttrsHandler:args)s
        table_name: The table name for the accessor, specifies essentially
            that this accessor is for a single table vs an entire `datatype`.
        dtype: The datatype for the view. By default will be inferred from
            the `table_name` :term:`datatype_key`.
        layer: The layer name of :attr:`~anndata.AnnData.X` for the table of
            interest to use.
        **kwargs: Keyword arguments for :class:`.AttrsHandler`.
            Namely, the :class:`~spatialdata.SpatialData` instance.
    """

    def __init__(
        self,
        sdata: SpatialData,
        table_name: Optional[str] = None,
        dtype: Optional[str] = None,
        layer: Optional[str] = None,
    ):
        super().__init__(sdata)
        self.table_name: str = table_name
        """
        The table name for the accessor.

        Adding an input `table_name`, specifies essentially
        that this accessor is for a single table vs an entire `datatype`
        or 'project'. Downstream methods will only run on this `table_name` if
        it was provided.
        """
        keys = get_sidus_keys(
            self.sdata[self._find_table_for_keys_inference(table_name, dtype)]
        )
        #
        if dtype is not None and dtype != keys[0]:
            raise ValueError(
                "datatype key of detected table does not match dtype input"
            )
        self.dtype: str = keys[0]
        """
        The :term:`datatype_key` for the accessor.

        By default will be inferred from the `project_table_name`
        :term:`datatype_key`.
        If the `dtype` input is provided, then it is compared to the
        :term:`datatype_key` of the defined value there to the input `dtype`.
        If no `dtype` is provided then we infer it from that key.
        """
        self.project_table_name: str = keys[1]
        """
        The primary `project_table_name` for datatype to access.

        If a table name is not input this will attempted to be inferred.
        If only one table or one merged table is present that table name
        is returned. If more than one of either is present, the first table
        of each type respectively is returned. If a `dtype` is present, then
        the lookup is prioritized for tables with the `dtype` extension.
        """
        self.sample_keys = self.datatype_samples[self.dtype]
        self.table_keys = self.table_datatypes[self.dtype]
        self.layer_name = layer

    @property
    def project_table(self) -> AnnData:
        """The primary `project_table` for datatype access"""
        return self.sdata[self.project_table_name]

    @property
    def sample_keys(self) -> list:
        """
        The :term:`sampleid` values for the :attr:`~.DataTypeView.dtype`.
        """
        return self.__sample_keys

    @sample_keys.setter
    def sample_keys(self, value: list):
        self.__sample_keys = value

    @property
    def table_keys(self) -> list:
        """
        The tables with :term:`datatype_key` for :attr:`~.DataTypeView.dtype`.
        """
        return self.__table_keys

    @table_keys.setter
    def table_keys(self, value: list):
        self.__table_keys = value

    def _find_table_for_keys_inference(
        self, table_name: Optional[str] = None, dtype: Optional[str] = None
    ) -> str:
        """
        Infers a table to get the ``project_table_name`` and ``dtype``.

        If a table name is input or if there is only one table in the instance
        the project table name is inferred from that. If a ``dtype`` is input
        or if there is only one datatype in the instance the project table name
        is inferred from one of those tables. Otherwise the first "merged"
        table or the first table is used to infer the project name.

        Args:
            table_name: The table name for the accessor. If not added will
                attempted to be inferred.
            dtype: The datatype for the view. By default will be inferred from
                the `project_table_name` :term:`datatype_key`.
        """
        #
        if not self.sdata.tables:
            raise ValueError("sdata must have tables element for DataTypeView")
        # allow for lookup here (see tablehandler)
        tables = [k for k, _ in self.sdata.tables.items()]
        #
        if table_name is not None:
            if table_name in tables:
                return table_name
            raise ValueError(
                f"input `table_name` {table_name} is not a valid table"
            )
        #
        if len(tables) == 1:
            return tables[0]
        #
        if dtype is None and len(self.table_datatypes) == 1:
            dtype = next(iter(self.table_datatypes))
        #
        if dtype is not None:
            dtype_tables = lookup_element(self.sdata.tables, label=dtype)
            return dtype_tables[0]
        #
        merged_tables = lookup_element(self.sdata.tables, sampleid="merged")
        #
        if len(merged_tables) == 0:
            # infered from table[0] warning
            return tables[0]
        # infered from merged table 0 warning
        return merged_tables[0]

    def table(self, table_name: str = None) -> AnnData:
        """
        Helper method to get a table.

        Returns the :attr:`~.DataTypeView.table_name` by default.
        """
        table_name = table_name if table_name else self.table_name
        table_name = table_name if table_name else self.table_keys[0]
        return self.sdata[table_name]

    def layer(
        self,
        layer: Optional[str] = None,
        table_name: Optional[str] = None,
        copy: bool = False,
    ):
        """
        Get the X data from a layer in a table.

        Defaults to the :attr:`~.DataTypeView.table_name` X layer.

        Args:
            layer: The layer to select, defaults to 'X'
            table_name: The table to use, defaults to
                :attr:`~.DataTypeView.table_name`
            copy: optionally return a copy of X
        """
        #
        table = self.table(table_name)
        layer = layer if layer else self.layer_name
        #
        if layer:
            x = table.layers[layer]
        else:
            x = table.X
        #
        if copy:
            return x.copy()
        return x

    def uns_nested_dict_as_pd(
        self,
        key: str,
        table_name: Optional[str] = None,
    ) -> DataFrame:
        """
        View a uns dict as a :class:`~pandas.DataFrame`.

        Convert a nested dictionary provided by the `key` in the
        :attr:`~anndata.AnnData.uns` field to a :class:`~pandas.DataFrame`.

        An example of the format would be {'field1:{'ind1':[obs]}}.
        """
        return (
            concat(
                {
                    k: DataFrame(v).T
                    for k, v in self.table(table_name).uns[key].items()
                },
                axis=0,
            )
            .swaplevel(0, 1)
            .sort_index()
        )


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


# pylint: disable = inconsistent-return-statements
def concat_tables(
    sdata: SpatialData,
    datatype: str = None,
    sampleids: Optional[list[str]] = None,
    table_name: Optional[str] = None,
    vars_to_keep: Optional[list[str]] = None,
    inplace: bool = True,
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
    if sampleids is None:
        if datatype is None or datatype not in sdata_types.table_datatypes:
            raise ValueError(
                "Must provide either `sampleids` or `datatype` to merge tables"
                " and `datatype` must be in sdata_types.table_datatypes"
            )
        sampleids = sdata_types.datatype_samples[datatype]
    else:
        sampleids = [str(sample) for sample in sampleids]
    #
    for sid in sampleids:
        if sid not in sdata.tables:
            sid = lookup_element(sdata.tables, sampleid=sid, expected_n=1)[0]
        #
        adatas.append(sdata[sid])
        #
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


def get_obs_types(adata: AnnData) -> tuple[list[str], list[str]]:
    """
    Get the numeric and categorical columns from obs.

    numeric ~ nunique < 20
    """
    numeric = []
    categorical = []
    #
    for col in adata.obs.columns:
        if col == "region":
            continue
        if adata.obs[col].nunique() < 20:
            categorical.append(col)
        else:
            numeric.append(col)
    return numeric, categorical


def _unique_adata_obs_var(adata: AnnData, element: str) -> dict:
    """
    Get the unique values for a specific element in obs and var.

    Args:
        adata: AnnData object to get the unique values from.
        element: The element to get unique values for. Can be "obs" or "var".

    Returns:
        A dictionary with unique indices and values for the specified element.
    """
    if element == "obs":
        unique = adata.obs.nunique()
    elif element == "var":
        unique = adata.var.nunique()
    else:
        raise ValueError(f"Unknown element: {element}")

    return {"inds": unique.index.to_numpy(), "vals": unique.to_numpy()}


def set_adata_nunique(adata: AnnData, unique_key: str = "data_nunique") -> None:
    """
    Set the nunique for obs and var in adata.

    This is used to speed up the plotting methods.
    """
    if unique_key not in adata.uns:
        adata.uns[unique_key] = {}
    #
    if "obs" not in adata.uns[unique_key] or len(
        adata.uns[unique_key]["obs"]["inds"]
    ) != len(adata.obs.columns):
        adata.uns[unique_key]["obs"] = _unique_adata_obs_var(adata, "obs")
    if "var" not in adata.uns[unique_key] or len(
        adata.uns[unique_key]["var"]["inds"]
    ) != len(adata.var.columns):
        adata.uns[unique_key]["var"] = _unique_adata_obs_var(adata, "var")


def _select_adata_elements_by_nunique(
    adata: AnnData,
    element: str,
    min_nunique: int = None,
    max_nunique: int = None,
    unique_key: str = "data_nunique",
) -> AnnData:
    """
    Select elements in obs or var by their nunique values.

    Args:
        adata: AnnData object to select elements from.
        element: The element to select from. Can be "obs" or "var".
        min_nunique: Minimum nunique value to select.
        max_nunique: Maximum nunique value to select.
        unique_key: The key in adata.uns to store the nunique values.

    Returns:
        The filtered AnnData object.
    """

    if unique_key not in adata.uns:
        set_adata_nunique(adata, unique_key=unique_key)
    #
    unique_elements = adata.uns[unique_key][element]
    #
    if max_nunique is not None and min_nunique is not None:
        return unique_elements["inds"][
            (unique_elements["vals"] < max_nunique)
            & (unique_elements["vals"] > min_nunique)
        ].tolist()
    #
    if min_nunique is not None:
        return unique_elements["inds"][
            unique_elements["vals"] > min_nunique
        ].tolist()
    #
    if max_nunique is not None:
        return unique_elements["inds"][
            unique_elements["vals"] < max_nunique
        ].tolist()
    #
    return unique_elements["inds"].tolist()


def _get_adata_rep(adata: AnnData, use_rep: str = "X") -> ndarray:
    """
    Get the representation of the AnnData object as a numpy array.

    Args:
        adata: AnnData object to get the representation from.
        use_rep: The representation to use. "X", or key in "obsm"
            / "layers").

    Returns:
        Numpy array representation of the AnnData object.
    """
    if use_rep == "X":
        return adata.X
    if use_rep in adata.obsm:
        return adata.obsm[use_rep]
    if use_rep in adata.layers:
        return adata.layers[use_rep]

    raise ValueError(f"'{use_rep}' not found in .obsm or .layers of adata.")


def _set_rand_state(
    sdata: Union[SpatialData, AnnData], table_name: str = None
) -> None:
    """
    Set the random state for all keys in use of anndata.

    used to override the random state class generator.

    Args:
        sdata: The spatial data object.
        table_name: The table name to set the random state for.
    """
    if table_name is None:
        adata = sdata
    else:
        adata = sdata[table_name]
    #
    for key1 in adata.uns:
        for key2 in adata.uns[key1]:
            if "params" != key2:
                continue
            if (
                "random_state" in adata.uns[key1][key2]
                and adata.uns[key1][key2]["random_state"] == SIDUSRAND
            ):
                state = adata.uns[key1][key2]["random_state"].get_state()
                # pylint: disable=no-member
                adata.uns[key1][key2]["random_state"] = {
                    "type": "numpy.random.RandomState",
                    "algorithm": state[0],
                    "integer_keys": state[1],
                    "pos": state[2],
                    "has_gauss": state[3],
                    "cached_gauss": state[4],
                }


def _get_regions_in_table(
    table: AnnData, ganno: GeoDataFrame, instance_key: str = None
) -> GeoDataFrame:
    """
    Get the regions present in a table based on region key.

    Args:
        table: The AnnData table to get regions from.
        ganno: The GeoDataFrame with region annotations.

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


def _find_image_scale(
    image: Union[DataTree, DataArray, list, tuple],
    scale: Union[str, int] = None,
) -> str:
    """
    Helper function to find a scale in multiscale image groups.

    Args:
        image: The image (DataArray or DataTree) to find the scale in.
            If DataArray, it will return None. Can also be a list of scales.
        scale: The scale to find. If None, it will return None.
    """
    if scale is None or not isinstance(image, (DataTree, list, tuple)):
        return None
    #
    if isinstance(image, (list, tuple)):
        groups = image
    else:
        groups = image.groups
    #
    x_str = str(scale)
    if x_str not in groups:
        x_str = "/scale" + str(scale)
    if x_str not in groups:
        x_str = "scale" + str(scale)
    if x_str not in groups:
        raise ValueError(
            f"scale {scale} not found in scales. Possible scales: {groups}"
        )
    return x_str
