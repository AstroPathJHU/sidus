"""Methods for accessing elements in with :class:`~spatialdata.SpatialData`."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from numbers import Number
from types import MappingProxyType
from typing import Any

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from spatialdata import SpatialData

from sidus.shared._docs import _docstring
from sidus.shared.utils._tables import (
    _awkward_mask_like,
    _get_table_groups,
    _get_table_value_keys,
    _validate_awkward_field,
    get_sidus_keys,
)
from sidus.shared.utils._utils import SIDUSRAND
from sidus.shared.utils.sdata_utils import lookup_element
from sidus.tools.elements._elements import DataElementType
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigSet,
    QueryOperator,
)
from sidus.tools.handlers._handler_base import DataHandlerBase


class TablesHandler(DataHandlerBase):
    """General utilities for table access, filtering, and preprocessing.

    This class is used as an accessor for many of the methods that are applied
    to all samples of a particular datatype using the :term:`datatype_key`
    to group samples of a datatype. Also references a project table for the
    group using the :term:`merged_key`. By applying a `table_name` this
    can reference a single table instead of the entire group.
    """

    element_type = DataElementType.TABLES

    def __init__(self, *args, dtype: str | None = None, **kwargs):
        #
        super().__init__(*args, **kwargs)
        #
        self.table_name: str = None
        """
        The table name for the accessor.

        Adding an input `table_name`, specifies for that table vs an entire
        `datatype` or 'project'. Downstream methods will only run on
        this `table_name` if provided.
        """
        self.layer_name = None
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
            msg = (
                f"datatype key of detected table ({keys[0]}) does not match "
                f"dtype input ({dtype})."
            )
            raise ValueError(msg)
        self.dtype: str = keys[0]
        """
        The :term:`datatype_key` for the accessor.

        By default will be inferred from the input `table_name` or the
        `project_table_name` :term:`datatype_key`.
        """
        self.project_table_name: str = keys[1]
        """
        The primary `project_table_name` for datatype to access.

        Inferred from the input `table_name` or the `project_table_name`
        :term:`datatype_key` for the group. Used for grouping operations
        across tables.
        """

    @property
    def project_table(self) -> AnnData:
        """The primary `project_table` for datatype access."""
        if self.project_table_name is None:
            return None
        return self.sdata[self.project_table_name]

    @property
    def has_project_table(self) -> bool:
        """Check if the current instance has a project table."""
        return self.project_table_name in self.sdata

    @property
    def sample_keys(self) -> list:
        """The :term:`sampleid` values for the :attr:`~.TablesHandler.dtype`."""
        return self.__get_dtype_keys(self.sidus_key_groups[2])

    @property
    def table_keys(self) -> list:
        """Tables with :term:`datatype_key` for current ``dtype``."""
        return self.__get_dtype_keys(self.sidus_key_groups[1])

    def __get_dtype_keys(self, datatype_group: Mapping[str, Any]) -> list[str]:
        """Get the keys for the specified groups."""
        if self.dtype is None:
            dtype_elements = set()
            for samples in datatype_group.values():
                dtype_elements.update(samples)
            return list(dtype_elements)
        #
        return datatype_group[self.dtype]

    def _find_table_for_keys_inference(self, dtype: str | None = None) -> str:
        """Infers a table to get the ``project_table_name`` and ``dtype``.

        If a table name is input or if there is only one table in the instance
        the project table name is inferred from that. If a ``dtype`` is input
        or if there is only one datatype in the instance the project table name
        is inferred from one of those tables. Otherwise the first "merged"
        table or the first table is used to infer the project name.
        """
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
            _elements = {
                e.element_id
                for e in self.elements
                if e.element_id in dtype_tables
            }
            if _elements:
                valid_tables = []
                for element in _elements:
                    valid_tables.extend(lookup_element(dtype_tables, element))
                dtype_tables = valid_tables
            #
            if len(dtype_tables) == 0:
                msg = (
                    f"No tables found for datatype {dtype} and sampleid "
                    f"{self.samples!r}. Available tables: {dtype_tables}. "
                    "Tables resolved from dtype keys: "
                    f"{self.sidus_key_groups[1][dtype]}. Elements: "
                    f"{self.elements}"
                )
                raise ValueError(msg)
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
        table_name: str | AnnData | None = None,
        sampleid: str | int | None = None,
    ) -> list[str]:
        """Search for tables matching the input `table_name` and `sampleid`.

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
        elements = self.element_ids()
        return lookup_element(elements, table_name, sampleid, expected=True)

    def table(
        self,
        table_name: str | list[str] | AnnData | None = None,
        sampleid: str | int | None = None,
    ) -> AnnData:
        """Get one table (defaults to :attr:`~.TablesHandler.table_name`)."""
        if isinstance(table_name, AnnData):
            return table_name
        if isinstance(table_name, list):
            tables = table_name
        elif table_name is None or isinstance(table_name, str):
            tables = self.search_tables(table_name, sampleid)
        else:
            msg = (
                f"table_name must be a list of table names, an AnnData "
                f"instance, or a string. Got {type(table_name)}"
            )
            raise TypeError(msg)
        #
        if len(tables) > 1:
            msg = (
                f"Multiple tables found for table_name {table_name} and "
                f"sampleid {sampleid}: {tables}. Please specify a more "
                "specific table_name or sampleid to disambiguate."
            )
            raise ValueError(msg)
        #
        return self.sdata[tables[0]]

    def get_tables_to_iter(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
    ) -> list:
        """Builds a list of tables to iter on based on the input."""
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

    def get_samples_to_iter(
        self, *, on_project: bool = True, on_samples: bool = True
    ) -> list:
        """Builds a list of sampleids to iter on based on the input."""
        if self.sampleid is not None:
            return [self.sampleid]
        #
        samples = set()
        #
        if on_samples:
            samples |= set(self.sample_keys)
        #
        if on_project and self.has_project_table:
            samples.add("merged")
        #
        return list(samples)

    # pylint: disable=keyword-arg-before-vararg
    @_docstring.interpd
    def apply_method_to_tables(
        self,
        func: Callable[..., None],
        *args,
        on_project: bool = True,
        on_samples: bool = True,
        **kwargs,
    ) -> None:
        """Apply a function to tables.

        `on_samples` and `on_project` arguments are resolved by
        :meth:`~.TablesHandler.get_tables_to_iter`.

        Args:
            func: The function to apply to each table.
            %{on_project}s
            %{on_samples}s
            *args: Positional arguments to pass to func.
            **kwargs: Keyword arguments to pass to func.
        """
        table_names = self.get_tables_to_iter(
            on_project=on_project, on_samples=on_samples
        )
        for c_table_name in table_names:
            #
            try:
                func(c_table_name, *args, **kwargs)
            except Exception as e:  # pylint: disable=broad-except
                msg = f"Error applying {func} to table {c_table_name}: {e}"
                raise RuntimeError(msg) from e

    # pylint: disable=keyword-arg-before-vararg
    @_docstring.interpd
    def apply_method_from_class_to_tables(
        self,
        cls: type,
        method=None,
        *args,
        on_project: bool = True,
        on_samples: bool = True,
        cls_kwargs: Mapping[Any, Any] = MappingProxyType({}),
        **kwargs,
    ) -> None:
        """Apply a function to tables.

        `on_samples` and `on_project` arguments are resolved by
        :meth:`~.TablesHandler.get_tables_to_iter`.

        Args:
            cls: The class to apply the method from.
            method: The method to apply.
            cls_kwargs: Keyword arguments to pass to the class constructor.
            %{on_project}s
            %{on_samples}s
            *args: Positional arguments to pass to func.
            **kwargs: Keyword arguments to pass to func.
        """
        table_names = self.get_tables_to_iter(
            on_project=on_project, on_samples=on_samples
        )
        for c_table_name in table_names:
            #
            table = self.table(c_table_name)
            instance = cls(table=table, table_name=c_table_name, **cls_kwargs)
            func = getattr(instance, method.__name__)
            try:
                func(*args, **kwargs)
            except Exception as e:  # pylint: disable=broad-except
                msg = (
                    f"Error applying {cls.__name__}.{method.__name__} to "
                    f"table {c_table_name}: {e}"
                )
                raise RuntimeError(msg) from e

    def apply_method_to_tables_from_dict(
        self, method_kwargs, input_kwargs, table_name
    ):
        """Apply method configs from a dictionary to a selected table.

        Args:
            method_kwargs: A dictionary of methods to apply to each table
                with the key "name" specifying the method to apply and other
                keys specifying default keyword arguments to pass to the
                method.
            input_kwargs: A dictionary of keyword arguments to pass to the
                method that will override the default keyword arguments in
                method_kwargs.
            table_name: The table name to apply the method to.
        """
        #
        if not input_kwargs:
            return
        if isinstance(input_kwargs, bool):
            input_kwargs = {}
        input_kwargs = dict(input_kwargs)
        #
        method_kwargs = deepcopy(method_kwargs)
        method: Callable = method_kwargs.pop("name", None)
        #
        if method is None:
            msg = (
                "`name` key not found in methods dictionary "
                "This is likely an internal error, please report "
                "this to the developers."
            )
            raise ValueError(msg)
        #
        combined_kwargs = {**method_kwargs, **input_kwargs}
        # values with "<>" are references to attributes of the class
        for key, value in combined_kwargs.items():
            if (
                isinstance(value, str)
                and value.startswith("<")
                and value.endswith(">")
            ):
                combined_kwargs[key] = getattr(self, value[1:-1])
        #
        method(self.table(table_name), **combined_kwargs)

    def set_valid_random_state(
        self, table_name: str | AnnData | None = None
    ) -> None:
        """Set the random state for all keys in use of anndata.

        used to override the random state class generator.

        Args:
            table_name: The table name to set the random state for.
        """
        table = self.table(table_name)
        #
        for key1 in table.uns:
            for key2 in table.uns[key1]:
                if key2 != "params":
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


class AwkwardFilter:
    """Collection of normalized Awkward field filters.

    Filter sets accept the public filter input shapes, for
    ``None``, a field name, one :class:`.AwkwardFilter`, a
    mapping of field names to filter values or
    filter configuration mappings, or a sequence of filters.
    """

    def __init__(
        self,
        table: AnnData | None = None,
        sampleid: str | None = None,
        table_name: str | None = None,
        array: ak.Array | None = None,
        queries: QueryConfigSet | None = None,
    ):
        self.table = table
        self.sampleid = sampleid
        self.table_name = table_name
        #
        self.array = array
        self.queries = QueryConfigSet.parse(queries)
        #
        if (self.table is None and self.array is None) or (
            self.table is not None and self.array is not None
        ):
            msg = "Must provide either a table or an array, but not both."
            raise ValueError(msg)

    def _get_awkward_field_from_iter(self, query: QueryConfig) -> ak.Array:
        """Get the awkward field from the table using the obsm_group."""
        field = query.field
        field = field.split(":") if isinstance(field, str) else list(field)
        #
        array = self.table.obsm if self.array is None else self.array
        _validate_awkward_field(array, field[0])
        #
        obsm_field = self.table.obsm[field[0]]
        #
        if len(field) == 1:
            return obsm_field
        #
        for group in field[1:]:
            _validate_awkward_field(obsm_field, group)
            obsm_field = obsm_field[group]
        #
        return obsm_field

    def _is_in(self, query: QueryConfig) -> ak.Array:
        """Apply the ``in`` filter."""
        values = self._get_awkward_field_from_iter(query)
        #
        if not query.value:
            return _awkward_mask_like(values, include=False)
        #
        if isinstance(query.value[0], str):
            return ak.str.is_in(values, query.value)
        #
        if (
            isinstance(query.value[0], Number)
            and len(np.unique(ak.num(values))) == 1
        ):
            return ak.from_regular(np.isin(values, query.value))
        #
        mask = ak.zeros_like(values, dtype=bool)
        for value in query.value:
            mask = mask | (values == value)
        #
        return mask

    def _eval_op(self, query: QueryConfig) -> ak.Array:
        """Apply the operator filter."""
        if query.operator in QueryOperator.IN:
            return self._is_in(query)
        values = self._get_awkward_field_from_iter(query)
        return query.apply(values)

    def get_queries_mask(self) -> ak.Array | None:
        """Combine all non-no-op filters with logical AND.

        Returns:
            A boolean Awkward mask matching ``array`` or ``None`` when all
            filters are no-ops.

        Raises:
            ValueError: If a requested Awkward field is not present.
        """
        obsm_mask = []
        #
        for query in self.queries.queries:
            #
            if query.is_noop():
                continue
            #
            filter_mask = ak.fill_none(self._eval_op(query), value=False)
            #
            obsm_mask.append(filter_mask)
        #
        if not obsm_mask:
            return None
        #
        return ak.prod(obsm_mask, axis=0) == 1

    def get_queries_data(
        self,
        common_mask: np.ndarray | None,
        awkward_mask: ak.Array | None = None,
    ) -> ak.Array | None:
        """Combine all non-no-op filters with logical AND.

        Returns:
            A boolean Awkward mask matching ``array`` or ``None`` when all
            filters are no-ops.

        Raises:
            ValueError: If a requested Awkward field is not present.
        """
        if not self.queries.queries:
            return None
        #
        array = self._get_awkward_field_from_iter(self.queries.queries[0])
        #
        if awkward_mask is not None:
            array = array[awkward_mask]
        # if categorical, would do this
        # obsm_field = ak.firsts(obsm_field[obsm_mask]) noqa: ERA001
        array = ak.sum(array, axis=1)
        #
        # obsm_field = ak.to_numpy(obsm_field)[common_mask] noqa: ERA001
        # .convert_dtypes()
        #
        # if self.cmin is not None:
        #    idx = table.obs.loc[ noqa: ERA001
        #       table.obs.loc[:, column] > self.cmin noqa: ERA001
        # ].index noqa: ERA001
        #    table = table[idx] noqa: ERA001
        #
        # pylint: disable=unsubscriptable-object
        return ak.to_numpy(array)[common_mask]


class TablesFilter:
    """General utilities for filtering table elements and selecting data.

    Args:
        table: The AnnData object to analyze.
        sampleid: The sample id to use for the table.
        table_name: The name of the table used from a SpatialData
            object, if applicable.
        column: The column filter to use for the table.
        groups: The groups filter to use for the table.
    """

    def __init__(
        self,
        table: AnnData,
        sampleid: str | None = None,
        table_name: str | None = None,
        column: (
            QueryConfig
            | str
            | Mapping[str, Any]
            | Sequence[QueryConfig | str | Mapping[str, Any]]
            | None
        ) = None,
        groups: (
            QueryConfigSet
            | Mapping[str, Any]
            | Sequence[QueryConfigSet | Mapping[str, Any]]
            | None
        ) = None,
        **kwargs,
    ):
        self.table = table
        self.sampleid = sampleid
        self.table_name = table_name
        columns = QueryConfigSet.parse(column)
        if len(columns.queries) > 1:
            msg = (
                "Only one column filter is allowed. "
                f"Got {len(columns.queries)} filters: {columns.queries}"
            )
            raise NotImplementedError(msg)
        if len(columns.queries) == 1:
            self.column = columns.queries[0].with_keys(**kwargs)
        elif kwargs:
            self.column = QueryConfig.from_inputs(field=None, value=kwargs)
        else:
            self.column = None
        #
        self.groups = QueryConfigSet.parse(groups)

    @classmethod
    def from_handler(
        cls,
        tables: TablesHandler,
        table: str | AnnData | None = None,
        sampleid: str | None = None,
        **kwargs,
    ):
        """Build a local-scope handler by normalizing and resolving inputs.

        Args:
            tables: A :class:`~.TablesHandler` instance to use for filtering
                and data selection.
            table: The table name or an :class:`~anndata.AnnData` instance
                containing the table of interest.
            sampleid: The :term:`sampleid` to filter the table by.
            **kwargs: Additional keyword arguments to pass to the constructor.
        """
        if not isinstance(tables, TablesHandler):
            msg = f"tables must be a TablesHandler instance, got {type(tables)}"
            raise TypeError(msg)
        #
        sampleid = tables.sampleid if sampleid is None else sampleid
        table_name = table if isinstance(table, str) else None
        #
        if table is None or (isinstance(table, str)):
            table = tables.table(table_name, sampleid)
        #
        if not isinstance(table, AnnData):
            msg = (
                "The table must be an AnnData object or a string "
                f"for the table name. Got {type(table)} and {table_name=}."
            )
            raise TypeError(msg)
        #
        return cls(table, sampleid, table_name, **kwargs)

    @_docstring.interpd
    @classmethod
    def from_inputs(
        cls,
        data: SpatialData | AnnData,
        sampleid: (
            str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None
        ) = None,
        tables: str | list | Mapping[str, Any] | AnnData | None = None,
        column: (
            QueryConfig
            | str
            | Mapping[str, Any]
            | Sequence[QueryConfig | str | Mapping[str, Any]]
            | None
        ) = None,
        groups: (
            QueryConfigSet
            | Mapping[str, Any]
            | Sequence[QueryConfigSet | Mapping[str, Any]]
            | None
        ) = None,
        **kwargs,
    ):
        """Build a local-scope handler by normalizing and resolving inputs.

        Args:
            data: The :class:`~spatialdata.SpatialData` instance or an
                :class:`~anndata.AnnData` instance containing the table of
                interest.
            %{sampleid}s
            %{tables}s
            %{column}s
            %{groups}s
            dtype: The datatype for the view. By default will be inferred from
                the `table_name` :term:`datatype_key`.
            layer_name: The layer name of :attr:`~anndata.AnnData.X` for the
                table of interest to use.
            **kwargs: Additional keyword arguments to pass to the constructor.
        """
        tables = TablesHandler.from_inputs(
            data,
            sampleid=sampleid,
            tables=tables,
            column=column,
            groups=groups,
            **kwargs,
        )
        return cls.from_handler(tables, column=column, groups=groups)

    def _get_sample_mask(self, common_mask: np.ndarray) -> np.ndarray:
        """Get the sample mask for the table."""
        if self.sampleid is None:
            return common_mask
        #
        if common_mask is None:
            common_mask = np.ones(self.table.n_obs, dtype=bool)
        #
        sample_mask = (
            self.table.obs[get_sidus_keys(self.table)[2]] == self.sampleid
        ).to_numpy(dtype=bool, na_value=False)
        return sample_mask & common_mask

    def _eval_op(self, query: QueryConfig) -> ak.Array:
        """Apply the operator filter."""
        if query.operator == QueryOperator.NOT_IN:
            return ~self.table.obs[query.field].isin(query.value)
        op = query.operator.lower()
        return getattr(self.table.obs[query.field], op)(query.value)

    def _handle_tables_groups_filter(
        self, common_mask: np.ndarray
    ) -> np.ndarray:
        """Handle the groups filter input."""
        table_groups = [v for name, v in self.groups.queries if ":" not in name]
        if not table_groups:
            return common_mask
        #
        for query in table_groups:
            #
            if query.is_noop():
                continue
            #
            query.apply_join(
                self._eval_op(query).to_numpy(dtype=bool, na_value=False),
                common_mask,
            )
        #
        return pd.Series(common_mask, index=self.table.obs.index)

    def _handle_obsm_groups_filter(self) -> ak.Array | None:
        #
        obsm_groups = {
            name: v for name, v in self.groups.queries if ":" in name
        }
        #
        awkward_filter = AwkwardFilter(
            self.table, self.sampleid, self.table_name, queries=obsm_groups
        )
        #
        return awkward_filter.get_queries_mask()

    def handle_groups_filter(
        self, common_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, ak.Array | None]:
        """Return table and obsm masks from the provided groups filter."""
        common_mask = self._get_sample_mask(common_mask)
        #
        if not self.groups.queries:
            return common_mask, None
        #
        if common_mask is None:
            common_mask = np.ones(self.table.n_obs, dtype=bool)
        #
        common_mask = self._handle_tables_groups_filter(common_mask)
        # convert awkward filter and join with common mask if column not awk
        awkward_mask = self._handle_obsm_groups_filter()
        #
        if awkward_mask is None:
            return common_mask, None
        #
        if self.column is None or ":" not in self.column.field:
            awkward_mask = np.asarray(ak.any(awkward_mask, axis=1))
            if common_mask is not None:
                return awkward_mask & common_mask, None
            return awkward_mask, None
        #
        return common_mask, awkward_mask

    def _get_table_rep(
        self, common_mask: np.ndarray | None = None
    ) -> np.ndarray | csr_matrix:
        #
        table = self.table if common_mask is None else self.table[common_mask]
        #
        if self.column.layer_name in (None, "X"):
            return table.X
        if self.column.layer_name in table.layers:
            return table.layers[self.column.layer_name]
        if self.column.layer_name in table.obsm:
            return table.obsm[self.column.layer_name]
        msg = (
            f"'{self.column.layer_name}' not found in .obsm or "
            ".layers of adata. "
            f" Available obsm keys: {list(table.obsm.keys())}, "
            f" Available layers keys: {list(table.layers.keys())}"
        )
        raise ValueError(msg)

    def layer(
        self,
        common_mask: np.ndarray | None = None,
        idx: np.ndarray | None = None,
        **_,
    ):
        """Get the layer of the table with optional filtering and subsetting."""
        #
        _x = self._get_table_rep(common_mask)
        #
        if idx is not None:
            if _x.shape[1] <= idx.max():
                msg = (
                    f"Index {idx.max()} is out of bounds for layer "
                    f"with shape {_x.shape}"
                )
                raise IndexError(msg)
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
        common_mask: np.ndarray | None = None,
        **_,
    ):
        """See method :meth:`~.TablesFilter.get_data`."""
        if common_mask is not None:
            return self.table.obs.loc[common_mask, self.column.field]
        return self.table.obs.loc[:, self.column.field]

    def _get_var_data(
        self,
        common_mask: np.ndarray | None = None,
        **_,
    ):
        """See method :meth:`~.TablesFilter.get_data`."""
        idx = None
        #
        if self.column is not None:
            column_names = (
                [self.column.field]
                if isinstance(self.column.field, str)
                else self.column.field
            )
            if self.column.var_column not in (None, "None"):
                temp = self.table.var.set_index(self.column.var_column)
                idx = temp.index.get_indexer(column_names)
            else:
                idx = self.table.var.index.get_indexer(column_names)
        #
        return self.layer(common_mask=common_mask, idx=idx)

    def _get_obsm_data(
        self,
        common_mask: np.ndarray | None = None,
        **_,
    ):
        """See method :meth:`~.TablesFilter.get_data`."""
        return self.layer(common_mask, idx=self.column.value)

    def _get_obsm_awkward_data(
        self,
        common_mask: np.ndarray | None = None,
        awkward_mask: ak.Array | None = None,
        **_,
    ):
        """See method :meth:`~.TablesFilter.get_data`.

        Args:
            common_mask: A boolean mask to apply to the obs of the table to
                filter the data. This is applied before any obsm group filters.
            awkward_mask: A boolean mask to apply to the obsm field after
                applying any obsm group filters. This is used to further
                filter the data based on conditions in the obsm field.
        """
        return AwkwardFilter(self.table, queries=self.column).get_queries_data(
            common_mask, awkward_mask
        )

    def get_data(
        self,
        element: str | None = None,
        common_mask: np.ndarray | None = None,
        **kwargs,
    ):
        """Returns the data from the specified element.

        Args:
            element: The element to get the data from. Can be "var",
                "var_columns", "obs", or "obsm". If None, will try to infer
                the element from the column name.
            common_mask: A boolean mask to apply to the obs of the table to
                filter the data. This is applied before any obsm group filters.
            **kwargs: Additional keyword arguments to pass to the underlying
                methods for getting data from the specified element.
        """
        if self.column is None or self.column.field is None:
            msg = (
                "Column field must be specified to get data. "
                "Please provide a column filter or specify the column field."
            )
            raise ValueError(msg)
        #
        if element is None:
            #
            column_keys = _get_table_value_keys(
                self.table, self.column.field, self.column.var_column
            )
            elements = list(set(column_keys))
            if len(elements) > 1:
                msg = (
                    f"Column {self.column.field} was found in multiple "
                    f"elements: {elements}. Please specify the element to "
                    "get the data from."
                )
                raise ValueError(msg)
            element = elements[0]
        #
        return getattr(self, f"_get_{element}_data")(common_mask, **kwargs)


def _unique_adata_obs_var(adata: AnnData, element: str) -> dict:
    """Get the unique values for a specific element in obs and var.

    Args:
        adata: AnnData object to get the unique values from.
        element: The element to get unique values for. Can be "obs" or "var".
    """
    if element == "obs":
        unique = adata.obs.nunique()
    elif element == "var":
        unique = adata.var.nunique()
    else:
        msg = f"Unknown element: {element}"
        raise ValueError(msg)

    return {"inds": unique.index.to_numpy(), "vals": unique.to_numpy()}


def set_adata_nunique(adata: AnnData, unique_key: str = "data_nunique") -> None:
    """Set the nunique for obs and var in adata."""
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
    min_nunique: int | None = None,
    max_nunique: int | None = None,
    unique_key: str = "data_nunique",
) -> AnnData:
    """Select elements in obs or var by their nunique values.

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


@_docstring.interpd
class TablesAnalyzer:
    """Mixin class for analyzing tables.

    Args:
        data: The :class:`~spatialdata.SpatialData` instance or an
            :class:`~anndata.AnnData` instance containing the table of
            interest.
        %{sampleid}s
        %{tables}s
        %{column}s
        %{groups}s
        dtype: The datatype for the view. By default will be inferred from
            the `table_name` :term:`datatype_key`.
        layer_name: The layer name of :attr:`~anndata.AnnData.X` for the table
            of interest to use.
    """

    def __init__(self, *args, dtype: str | None = None, **kwargs):
        #
        kwargs = dict(kwargs)
        kwargs.setdefault("strict", False)
        self.tables = TablesHandler.from_inputs(
            *args, cls_kwargs={"dtype": dtype}, **kwargs
        )

    def tables_filter(self, *args, **kwargs) -> TablesFilter:
        """Get a :class:`~.TablesFilter` instance for the specified table."""
        return TablesFilter.from_handler(self.tables, *args, **kwargs)
