"""
Methods for accessing elements in with :class:`~spatialdata.SpatialData`.
"""

from collections.abc import Mapping
from numbers import Number
from types import MappingProxyType
from typing import Any, Optional, Union, Callable

from anndata import AnnData
import awkward as ak
from geopandas import GeoDataFrame
import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from spatialdata import SpatialData
from spatialdata.models import get_table_keys, TableModel

from sidus.shared._constants import (
    SIDUSCONST,
    AstroPathCONST,
    MODALITYCONST,
    SpatialDataCONST as SDCONST,
)
from sidus.shared._docs import _docstring
from sidus.tools._utils import SIDUSRAND, _column_to_category
from sidus.tools.sdata_utils._accessors import ElementHandler
from sidus.tools.sdata_utils._accessors_utils import TargetSpec
from sidus.tools.sdata_utils._utils import (
    sidus_element_label,
    get_sidus_keys,
    lookup_element,
    _get_table_groups,
    _get_table_value_keys,
    update_sidus_attrs,
)


@_docstring.interpd
class TablesHandler(ElementHandler):
    """
    General utilities for interacting with the table elements and preprocessing

    This class is used as an accessor for many of the methods that are applied
    to all samples of a particular datatype using the :term:`datatype_key`
    to group samples of a datatype. Also references a project table for the
    group using the :term:`merged_key`. By applying a `table_name` this
    can reference a single table instead of the entire group.

    Args:
        data: The :class:`~spatialdata.SpatialData` instance or an
            :class:`~anndata.AnnData` instance containing the table of
            interest.
        %(element_sampleid)s
        table_name: The table name for the accessor, specifies essentially
            that this accessor is for a single table vs an entire `datatype`.
        %(element_column)s
        %(element_groups)s
        dtype: The datatype for the view. By default will be inferred from
            the `table_name` :term:`datatype_key`.
        layer: The layer name of :attr:`~anndata.AnnData.X` for the table of
            interest to use.
    """

    defaults = {}

    def __init__(
        self,
        data: Union[SpatialData, AnnData],
        sampleid: Optional[Union[str, int]] = None,
        table_name: Optional[Union[str, AnnData, Mapping[str, Any]]] = None,
        column: Union[str, list, Mapping[str, Any], None] = None,
        groups: Union[Mapping[str, Any], list[Mapping[str, Any]], None] = None,
        dtype: Optional[str] = None,
        layer: Optional[str] = None,
    ):
        #
        super().__init__(
            data=data,
            element_type="tables",
            sampleid=sampleid,
            table_name=table_name,
            column=column,
            groups=groups,
            fallback_all=True,
            coordinate_system=False,
        )
        #
        self.table_name: str = table_name
        """
        The table name for the accessor.

        Adding an input `table_name`, specifies essentially
        that this accessor is for a single table vs an entire `datatype`
        or 'project'. Downstream methods will only run on this `table_name` if
        it was provided.
        """
        self.layer_name = layer
        #
        self.sidus_key_groups = _get_table_groups(
            self.sdata.tables, elements=self.element_ids()
        )
        #
        key_table_name = self._find_table_for_keys_inference(dtype)
        if key_table_name is not None:
            keys = get_sidus_keys(self.sdata[key_table_name])
        else:
            keys = [None, None]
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

    @property
    def project_table(self) -> AnnData:
        """The primary `project_table` for datatype access"""
        if self.project_table_name is None:
            return None
        return self.sdata[self.project_table_name]

    @property
    def has_project_table(self) -> bool:
        """Check if the current instance has a project table"""
        return self.project_table_name in self.sdata

    @property
    def sample_keys(self) -> list:
        """
        The :term:`sampleid` values for the :attr:`~.TablesHandler.dtype`.
        """
        return self.__get_dtype_keys(self.sidus_key_groups[2])

    @property
    def table_keys(self) -> list:
        """
        The tables with :term:`datatype_key` for :attr:`~.TablesHandler.dtype`.
        """
        return self.__get_dtype_keys(self.sidus_key_groups[1])

    @property
    def sampleid(self) -> str | None:
        """
        The :term:`sampleid` for the current instance.

        If there is only one sample key for the dtype group, that is returned.
        Otherwise None is returned and the sampleid should be specified for
        methods that require it.
        """
        sample = [s for s in self.samples if s is not None]
        return sample[0] if len(sample) == 1 else None

    def __get_dtype_keys(self, datatype_group: Mapping[str, Any]) -> list[str]:
        """
        Get the keys for the specified groups.

        Args:
            datatype_group: A mapping of group names to values.
        """
        if self.dtype is None:
            dtype_elements = set()
            for samples in datatype_group.values():
                dtype_elements.update(samples)
            return list(dtype_elements)
        #
        return datatype_group[self.dtype]

    def _find_table_for_keys_inference(
        self, dtype: Optional[str] = None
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
        # allow for lookup here (see tablehandler)
        tables = self.element_ids()
        #
        if len(tables) == 1:
            self.table_name = tables[0]
            return tables[0]
        #
        if dtype is None and len(self.sidus_key_groups[1]) == 1:
            dtype = next(iter(self.sidus_key_groups[1]))
        #
        if dtype is not None:
            #
            dtype_tables = self.sidus_key_groups[1][dtype]
            #
            valid_samples = [s for s in self.samples if s is not None]
            if valid_samples:
                valid_tables = []
                for sample in valid_samples:
                    valid_tables.extend(
                        lookup_element(dtype_tables, sampleid=sample)
                    )
                dtype_tables = valid_tables
            #
            if len(dtype_tables) == 0:
                raise ValueError(
                    f"no tables found for datatype {dtype} and sampleid"
                    f" {self.samples!r}"
                )
            if len(dtype_tables) == 1:
                self.table_name = dtype_tables[0]
            return dtype_tables[0]
        #
        merged_tables = lookup_element(tables, sampleid="merged")
        #
        if len(merged_tables) == 0:
            return None
        # infered from merged table 0 warning
        return merged_tables[0]

    def search_tables(
        self,
        table_name: Optional[Union[str, AnnData]] = None,
        sampleid: Optional[Union[str, int]] = None,
    ) -> list[str]:
        """
        Search for tables matching the input `table_name` and `sampleid`.

        Args:
            table_name: The table name to search for.
            sampleid: The sampleid to search for.
        """
        if sampleid is None and table_name is None:
            #
            table_name = self.table_name
            #
            if table_name is None:
                sampleid = self.sampleid
            #
            if sampleid is None and table_name is None:
                table_name = self.table_keys[0]
        #
        elements = self.element_ids(element_type="tables")
        return lookup_element(elements, table_name, sampleid, expected=True)

    def table(
        self,
        table_name: Optional[Union[str, AnnData]] = None,
        sampleid: Optional[Union[str, int]] = None,
    ) -> AnnData:
        """
        Helper method to get a table.

        Returns the :attr:`~.TablesHandler.table_name` by default.
        """
        if isinstance(table_name, AnnData):
            return table_name
        if isinstance(table_name, list):
            tables = table_name
        elif table_name is None or isinstance(table_name, str):
            tables = self.search_tables(table_name, sampleid)
        else:
            raise TypeError(
                f"table_name must be a list of table names, an AnnData "
                f"instance, or a string. Got {type(table_name)}"
            )
        #
        if len(tables) > 1:
            raise ValueError(
                f"Multiple tables found for table_name {table_name} and "
                f"sampleid {sampleid}: {tables}. Please specify a more "
                "specific table_name or sampleid to disambiguate."
            )
        #
        return self.sdata[tables[0]]

    def _get_tables_to_iter(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
    ) -> list:
        """
        Builds a list of tables to iter on based on the input.

        Args:
            %(on_project)s
            %(on_samples)s
        """
        if self.table_name is not None:
            return [self.table_name]
        #
        table_names = set()
        #
        if on_samples:
            table_names |= set(self.table_keys)
        if on_project and self.has_project_table:
            # and self.project_table_name not in table_names
            table_names.add(self.project_table_name)

        return list(table_names)

    # pylint: disable=keyword-arg-before-vararg
    def _apply_method_to_tables(
        self,
        func: Callable[..., None],
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        *args,
        **kwargs,
    ) -> None:
        """
        Generalized method to apply on tables returned by _get_tables_to_iter.

        Args:
            func: The function to apply to each table.
            %(on_project)s
            %(on_samples)s
            *args: Positional arguments to pass to func.
            **kwargs: Keyword arguments to pass to func.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        for c_table_name in table_names:
            try:
                func(c_table_name, *args, **kwargs)
            except Exception as e:  # pylint: disable=broad-except
                raise RuntimeError(
                    f"Error applying function {func} to table "
                    f"{c_table_name}: {e}"
                ) from e

    def _apply_method_to_tables_from_dict(
        self, method_dictionary, method_id, method_kwargs, table_name
    ):
        #
        if not method_kwargs:
            return
        if isinstance(method_kwargs, bool):
            method_kwargs = {}
        #
        method_kwargs = dict(method_kwargs)
        if method_id in self.defaults:
            method_kwargs = {**self.defaults[method_id], **method_kwargs}
        for key, value in method_kwargs.items():
            if (
                isinstance(value, str)
                and value.startswith("<")
                and value.endswith(">")
            ):
                method_kwargs[key] = getattr(self, value[1:-1])
        #
        method_dictionary[method_id](self.table(table_name), **method_kwargs)

    def set_valid_random_state(
        self, table_name: Optional[Union[str, AnnData]] = None
    ) -> None:
        """
        Set the random state for all keys in use of anndata.

        used to override the random state class generator.

        Args:
            table_name: The table name to set the random state for.
        """
        table = self.table(table_name)
        #
        for key1 in table.uns:
            for key2 in table.uns[key1]:
                if "params" != key2:
                    continue
                if (
                    "random_state" in table.uns[key1][key2]
                    and table.uns[key1][key2]["random_state"] == SIDUSRAND
                ):
                    state = table.uns[key1][key2]["random_state"].get_state()
                    # pylint: disable=no-member
                    table.uns[key1][key2]["random_state"] = {
                        "type": "numpy.random.RandomState",
                        "algorithm": state[0],
                        "integer_keys": state[1],
                        "pos": state[2],
                        "has_gauss": state[3],
                        "cached_gauss": state[4],
                    }


@_docstring.interpd
class TablesFilter(TablesHandler):
    """
    General utilities for filtering table elements and selecting data from them.

    Args:
        %(TablesHandler:args)s
        **kwargs: Keyword arguments for :class:`.TablesHandler`.
    """

    @staticmethod
    def __evaluate_obsm_condition(
        obsm_field: ak.Array, value: TargetSpec
    ) -> ak.Array:
        """
        Evaluate the condition for awkward obsm fields
        """
        #
        val = value.vals
        if not isinstance(val, (tuple, list)):
            return obsm_field == val
        #
        if isinstance(val[0], str):
            # pylint: disable=no-member
            return ak.str.is_in(obsm_field, val)
        #
        if isinstance(val[0], Number):
            return ak.from_iter(
                [
                    np.isin(obsm_field[index], val)
                    for index in range(len(obsm_field))
                ]
            )

        raise ValueError(
            f"Unsupported value type in awkward indexer: {type(value)}"
        )

    def _handle_tables_groups_filter(
        self,
        groups: Mapping[str, TargetSpec] = MappingProxyType({}),
        table: Optional[str | AnnData] = None,
        common_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Handle the groups filter input."""
        table_groups = {
            name: v for name, v in groups.items() if ":" not in name
        }
        #
        if not table_groups:
            return common_mask
        #
        instance_mask = [common_mask] if common_mask is not None else []
        #
        if self.sampleid is not None:
            instance_mask.append(
                table.obs[get_sidus_keys(table)[2]] == self.sampleid
            )
        #
        for group, group_kwargs in table_groups.items():
            vals = group_kwargs.vals
            if vals is not None:
                instance_mask.append(
                    table.obs[group].isin(
                        vals if isinstance(vals, list) else [vals]
                    )
                )
        #
        if not instance_mask:
            return None
        #
        return pd.concat(instance_mask, axis=1).all(axis=1)

    def _get_awkward_field_from_iter(
        self,
        column: Optional[Union[str, list[str]]] = None,
        table: Optional[str | AnnData] = None,
    ) -> ak.Array:
        """
        Get the awkward field from the table using the obsm_group
        """
        table = self.table(table)
        #
        if isinstance(column, str):
            column = column.split(":")
        #
        if len(column) == 1:
            return table.obsm[column[0]]
        #
        obsm_field = table.obsm[column[0]]
        #
        for group in column[1:]:
            obsm_field = obsm_field[group]
        #
        return obsm_field

    def _handle_obsm_groups_filter(
        self,
        groups: Mapping[str, TargetSpec] = MappingProxyType({}),
        table: Optional[str | AnnData] = None,
    ) -> Optional[ak.Array]:
        #
        obsm_groups = {name: v for name, v in groups.items() if ":" in name}
        #
        if not obsm_groups:
            return None
        #
        obsm_mask = []
        #
        for obsm_group, value in obsm_groups.items():
            #
            obsm_field = self._get_awkward_field_from_iter(obsm_group, table)
            #
            cond = self.__evaluate_obsm_condition(obsm_field, value)
            cond = ak.fill_none(cond, False)
            #
            obsm_mask.append(cond)
        #
        if not obsm_mask:
            return None
        #
        return ak.prod(obsm_mask, axis=0) == 1

    def handle_groups_filter(
        self,
        groups: Mapping[str, TargetSpec] = MappingProxyType({}),
        table: Optional[str | AnnData] = None,
        column: Optional[Union[str, list[str]]] = None,
        common_mask: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], Optional[ak.Array]]:
        """
        Handle the groups filter input and return a mask for the table and obsm
        """
        #
        groups = dict(groups)
        #
        if not groups:
            return common_mask, None
        #
        table = self.table(table)
        #
        common_mask = self._handle_tables_groups_filter(
            groups, table, common_mask
        )
        # convert awkward filter and join with common mask if column
        # is not an obsm awkward field filter
        obsm_mask = self._handle_obsm_groups_filter(groups, table)
        if obsm_mask is None:
            return common_mask, None
        #
        if column is None or ":" not in column:
            awk_mask = np.array(ak.any(obsm_mask, axis=1))
            if common_mask is not None:
                common_mask = awk_mask & common_mask
            else:
                common_mask = awk_mask
            return common_mask, None
        #
        return common_mask, obsm_mask

    def _get_table_rep(
        self, table: Optional[AnnData] = None, layer: Optional[str] = None
    ) -> Union[np.ndarray, csr_matrix]:
        #
        table = self.table(table)
        layer = layer if layer is not None else self.layer_name
        #
        if layer in (None, "X"):
            return table.X
        if layer in table.layers:
            return table.layers[layer]
        if layer in table.obsm:
            return table.obsm[layer]
        raise ValueError(
            f"'{layer}' not found in X, layers, or obsm of the table."
        )

    def layer(
        self,
        table: Optional[AnnData] = None,
        common_mask: Optional[np.ndarray] = None,
        idx: Optional[np.ndarray] = None,
        layer: Optional[str] = None,
        **_,
    ):
        """
        Get the layer of the table with optional filtering and subsetting.
        """
        #
        table = self.table(table)
        #
        if common_mask is not None:
            table = table[common_mask]
        #
        _x = self._get_table_rep(table, layer)
        #
        if idx is not None:
            if _x.shape[1] <= idx.max():
                raise IndexError(
                    f"Index {idx.max()} is out of bounds for layer "
                    f"with shape {_x.shape}"
                )
            _x = _x[:, idx]
        #
        if isinstance(_x, np.ndarray) and _x.base is not None:
            _x = _x.copy()
        #
        if isspmatrix_coo(_x):
            _x = csr_matrix(_x)  # COO not subscriptable
        #
        if issparse(_x):
            _x.eliminate_zeros()
            _x = _x.todense()
        #
        if _x.ndim >= 1 and _x.shape[-1] == 1:
            return np.ravel(_x)
        #
        return _x

    def _get_obs_data(
        self,
        column: Optional[Union[str, list[str]]] = None,
        table: Optional[AnnData] = None,
        common_mask: Optional[np.ndarray] = None,
        **_,
    ):
        """
        See method :meth:`~.TablesFilter.get_data`
        """
        if common_mask is not None:
            return self.table(table).obs.loc[common_mask, column]
        return self.table(table).obs.loc[:, column]

    def _get_var_data(
        self,
        column: Optional[Union[str, list[str]]] = None,
        table: Optional[AnnData] = None,
        common_mask: Optional[np.ndarray] = None,
        layer: Optional[str] = None,
        var_column: Optional[str] = None,
        **_,
    ):
        """
        See method :meth:`~.TablesFilter.get_data`
        """
        table = self.table(table)
        idx = None
        #
        if column is not None:
            column = [column] if isinstance(column, str) else column
            if var_column not in (None, "None"):
                temp = table.var.set_index(var_column)
                idx = temp.index.get_indexer(column)
            else:
                idx = table.var.index.get_indexer(column)
        #
        return self.layer(table, layer=layer, common_mask=common_mask, idx=idx)

    def _get_obsm_data(
        self,
        column: Optional[Union[str, list[str]]] = None,
        table: Optional[AnnData] = None,
        common_mask: Optional[np.ndarray] = None,
        layer: Optional[str] = None,
        **_,
    ):
        """
        See method :meth:`~.TablesFilter.get_data`
        """
        return self.layer(
            table, common_mask=common_mask, idx=column, layer=layer
        )

    def _get_obsm_awkward_data(
        self,
        column: Optional[Union[str, list[str]]] = None,
        table: Optional[AnnData] = None,
        common_mask: Optional[np.ndarray] = None,
        awk_mask: Optional[ak.Array] = None,
        **_,
    ):
        """
        See method :meth:`~.TablesFilter.get_data`

        Args:
            column: The column to get the data from. If the column is in the
                format "obsm_field:group1:group2", will look for the
                corresponding groups in the obsm field and return the
                corresponding data.
            table: The table to get the data from. If None, will use the
                default table for the accessor.
            common_mask: A boolean mask to apply to the obs of the table to
                filter the data. This is applied before any obsm group filters.
            awk_mask: A boolean mask to apply to the obsm field after applying
                any obsm group filters. This is used to further filter the data
                based on conditions in the obsm field.
        """
        table = self.table(table)
        obsm_field = self._get_awkward_field_from_iter(column, table)
        #
        if awk_mask is not None:
            obsm_field = obsm_field[awk_mask]
        # if categorical, would do this
        # obsm_field = ak.firsts(obsm_field[obsm_mask])
        obsm_field = ak.sum(obsm_field, axis=1)
        #
        # obsm_field = ak.to_numpy(obsm_field)[common_mask]
        # .convert_dtypes()
        #
        # if self.cmin is not None:
        #    idx = table.obs.loc[table.obs.loc[:, column] > self.cmin].index
        #    table = table[idx]
        #
        # pylint: disable=unsubscriptable-object
        return ak.to_numpy(obsm_field)[common_mask]

    def get_data(self, element=None, column=None, field=None, **kwargs):
        """
        Returns the data from the specified element.
        """
        #
        if element is None:
            #
            table = kwargs.get("table", None)
            var_column = kwargs.get("var_column")
            #
            column_keys = _get_table_value_keys(
                self.table(table), column, var_column
            )
            elements = list(set(column_keys))
            if len(elements) > 1:
                raise ValueError(
                    f"Column {column} is found in multiple elements: "
                    f"{elements}. Please specify the element to get the data "
                    f"from."
                )
            element = elements[0]
        #
        if element in ("var", "var_columns", "obs"):
            return getattr(self, f"_get_{element}_data")(
                column=column, **kwargs
            )
        return getattr(self, f"_get_{element}_data")(column, field, **kwargs)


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


def _get_adata_rep(adata: AnnData, use_rep: str = "X") -> np.ndarray:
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


def __get_spatial_keys_from_dataframe(
    data: pd.DataFrame,
    sample_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    label: Optional[str] = None,
):
    """
    Convert columns to correct types and find distinct regions.

    Args:
        data: A pandas DataFrame to get the keys from
        sampleid: The sampleid column (Defaults to "sampleid").
        instance_id: The instance key column (Defaults to "cellid").
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").

    Returns:
        Updated dataframe and unique regions
    """
    if not is_string_dtype(data[sample_id]):
        data[sample_id] = data[sample_id].astype(str)
    data[sample_id] = data[sample_id].astype("category")
    #
    if "ptype" in data.columns and not isinstance(
        data["ptype"], pd.CategoricalDtype
    ):
        data["ptype"] = data["ptype"].astype(int)
        data["ptype"] = data["ptype"].astype("category")
    # sample_keys
    samples = list(data[sample_id].unique())
    #
    if label is None:
        label = sidus_element_label(
            samples[0], MODALITYCONST.MIF_DATATYPE, True
        )
    #
    if region_id not in data.columns:
        raise ValueError("add region_id to data")
    _column_to_category(data, region_id)
    regions = list(data[region_id].unique())
    #
    return data, regions, label, samples


# pylint: disable=too-many-positional-arguments
# pylint: disable=too-many-branches
def add_table_from_dataframe(
    sdata: SpatialData,
    cells: pd.DataFrame,
    expression_ids: list[str],
    metadata_ids: list[str] = None,
    sample_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
    region_id: Optional[str] = TableModel.REGION_KEY,
    instance_id: Optional[str] = AstroPathCONST.CELLID,
    coordinate_ids: Optional[list[str]] = None,
    label: Optional[str] = None,
    datatype_key: Optional[str] = "misc",
    modality_key: Optional[str] = "misc",
    merged_key: Optional[str] = None,
    uns: Optional[dict] = None,
):
    """
    Add a :class:`~pandas.DataFrame` to the tables element.

    The input is converted to a :class:`~anndata.AnnData` which
    is subsequently added to the :class:`~spatialdata.SpatialData`
    :attr:`~spatialdata.SpatialData.tables` with
    :meth:`spatialdata.models.TableModel.parse`.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        cells: A :class:`~pandas.DataFrame` to add to the instance.
        expression_ids: A list of expression columns to use for the
            `var` elements of :class:`~anndata.AnnData`.
        sample_id: The sampleid column (Defaults to "sampleid").
        region_key: The region_key column (Defaults to "region")
            and is added filled with "sampleid_X_cells_boundaries"
            if not already present.
        instance_id: The column to use for the
            :class:`~spatialdata.SpatialData` instance key (Defaults
            to 'cellid').
        coordinate_ids: A list of coordinate columns to use
            (Defaults to 'px', 'py').
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").
        datatype_key: for :term:`sidus attributes` (Defaults to "misc")
        modality_key: for :term:`sidus attributes` (Defaults to "misc")
        merged_key: for :term:`sidus attributes` (Defaults to "merged")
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
        obsm={SDCONST.SPATIAL: cells[coordinate_ids].to_numpy()},
    )
    cells.index = cells.index.astype(str)
    adata.obs = cells.loc[:, metadata_ids]
    sdata[label] = TableModel.parse(
        adata,
        instance_key=instance_id,
        region=regions,
        region_key=region_id,
    )
    if uns is not None:
        sdata[label].uns["astropath_keys"] = uns
    #
    update_sidus_attrs(
        sdata,
        table_key=label,
        datatype_key=datatype_key,
        modality_key=modality_key,
        merged_key=merged_key,
        sampleid=sampleids,
    )
