"""Data filters for handling query configurations."""

from collections.abc import Mapping, Sequence
from numbers import Number
from typing import Any

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo

from sidus.shared.utils._tables import (
    _awkward_mask_like,
    _get_table_value_keys,
    _validate_awkward_field,
    get_sidus_keys,
)
from sidus.tools._operator import Operation
from sidus.tools.elements._query_config import QueryConfig, QueryConfigSet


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
        array: ak.Array | None = None,
        queries: QueryConfigSet | None = None,
    ):
        self.table = table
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
        if not query.value:
            return _awkward_mask_like(values, include=False)
        if isinstance(query.value[0], str):
            # pylint: disable=no-member
            return ak.str.is_in(values, query.value)
        if isinstance(query.value[0], Number) and len(np.unique(ak.num(values))) == 1:
            return ak.from_regular(np.isin(values, query.value))
        mask = ak.zeros_like(values, dtype=bool)
        for value in query.value:
            mask = mask | (values == value)
        return mask

    def _eval_op(self, query: QueryConfig) -> ak.Array:
        """Apply the operator filter."""
        if query.operator.operation in Operation.IN:
            return self._is_in(query)
        values = self._get_awkward_field_from_iter(query)
        return query.operator.apply(values)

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
            if query.operator.is_noop():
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
        self, common_mask: np.ndarray | None, awkward_mask: ak.Array | None = None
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
        array = self._get_awkward_field_from_iter(self.queries.queries[0])
        if awkward_mask is not None:
            array = array[awkward_mask]
        array = ak.sum(array, axis=1)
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
            query = columns.queries[0]
            self.column = QueryConfig.from_inputs(
                query.field, {**query.to_dict("field"), **kwargs}
            )
        elif kwargs:
            self.column = QueryConfig.from_inputs(field=None, value=kwargs)
        else:
            self.column = None
        #
        self.groups = QueryConfigSet.parse(groups)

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
        if query.operator.operation == Operation.NOT_IN:
            return ~self.table.obs[query.field].isin(query.value)
        op = query.operator.operation.lower()
        return getattr(self.table.obs[query.field], op)(query.value)

    def _handle_tables_groups_filter(self, common_mask: np.ndarray) -> np.ndarray:
        """Handle the groups filter input."""
        table_groups = [v for v in self.groups.queries if ":" not in v.field]
        if not table_groups:
            return common_mask
        for query in table_groups:
            if query.operator.is_noop():
                continue
            query.operator.apply_join(
                self._eval_op(query).to_numpy(dtype=bool, na_value=False),
                common_mask,
            )
        return pd.Series(common_mask, index=self.table.obs.index)

    def _handle_obsm_groups_filter(self) -> ak.Array | None:
        """Handle the obsm groups filter input."""
        obsm_groups = [v for v in self.groups.queries if ":" in v.field]
        return AwkwardFilter(self.table, queries=obsm_groups).get_queries_mask()

    def handle_groups_filter(
        self, common_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, ak.Array | None]:
        """Return table and obsm masks from the provided groups filter."""
        common_mask = self._get_sample_mask(common_mask)
        if not self.groups.queries:
            return common_mask, None
        if common_mask is None:
            common_mask = np.ones(self.table.n_obs, dtype=bool)
        common_mask = self._handle_tables_groups_filter(common_mask)
        # convert awkward filter and join with common mask if column not awk
        awkward_mask = self._handle_obsm_groups_filter()
        if awkward_mask is None:
            return common_mask, None
        if self.column is None or ":" not in self.column.field:
            awkward_mask = np.asarray(ak.any(awkward_mask, axis=1))
            if common_mask is not None:
                return awkward_mask & common_mask, None
            return awkward_mask, None
        return common_mask, awkward_mask

    def _get_table_rep(
        self, common_mask: np.ndarray | None = None
    ) -> np.ndarray | csr_matrix:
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
                    f"Index {idx.max()} is out of bounds for layer with shape {_x.shape}"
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
        """See method :meth:`~.TablesFilter.get_data`."""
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
