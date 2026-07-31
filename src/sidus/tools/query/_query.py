"""Data filters for handling query configurations."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata.acc import A, GraphMapAcc, LayerAcc, MetaAcc, MultiMapAcc
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo

from sidus.tools.query._query_config import Query, QuerySet
from sidus.utils._tables import (
    _validate_table_key_lookup_value,
    get_sampleid,
    get_sidus_keys,
)
from sidus.utils._utils import _as_list


class AwkwardFilter:
    """Collection of normalized Awkward field filters.

    Filter sets accept the public filter input shapes, for
    ``None``, a field name, one :class:`.AwkwardFilter`, a
    mapping of field names to filter values or
    filter configuration mappings, or a sequence of filters.
    """

    def __init__(self, table: AnnData | None = None, array: ak.Array | None = None):
        self.table = table
        self.array = array
        #
        if (self.table is None and self.array is None) or (
            self.table is not None and self.array is not None
        ):
            msg = "Must provide either a table or an array, but not both."
            raise ValueError(msg)

    def get_queries_mask(self, queries: QuerySet) -> ak.Array | None:
        """Combine all non-no-op filters with logical AND.

        Returns:
            A boolean Awkward mask matching ``array`` or ``None`` when all
            filters are no-ops.

        Raises:
            ValueError: If a requested Awkward field is not present.
        """
        obsm_mask = []
        for query in queries:
            if query.operator.is_noop():
                continue
            filter_mask = ak.fill_none(query.operation.eval(query), value=False)
            obsm_mask.append(filter_mask)
        #
        if not obsm_mask:
            return None
        #
        return ak.prod(obsm_mask, axis=0) == 1

    def _select_query_data(
        self,
        query: Query,
        common_mask: np.ndarray | None,
        awkward_mask: ak.Array | None = None,
    ) -> np.ndarray:
        """Select the data from the Awkward array based on the query and masks.

        Returns:
            A data array matching ``array`` or ``None`` when all filters are no-ops.

        Raises:
            ValueError: If a requested Awkward field is not present.
        """
        array = self._get_awkward_field_from_iter(query)
        if awkward_mask is not None:
            array = array[awkward_mask]
        array = ak.sum(array, axis=1)
        # pylint: disable=unsubscriptable-object
        return ak.to_numpy(array)[common_mask]

    def select(
        self, common_mask: np.ndarray | None, awkward_mask: ak.Array | None = None
    ) -> np.ndarray | None:
        """Select the data from the Awkward array based on the queries and masks.

        Returns:
            A data array matching ``array`` or ``None`` when all filters are no-ops.

        Raises:
            ValueError: If a requested Awkward field is not present.
        """
        if not self.queries:
            return None
        data = []
        for query in self.queries:
            if query.operator.is_noop():
                continue
            data.append(self._select_query_data(query, common_mask, awkward_mask))
        if not data:
            return None
        return np.concatenate(data, axis=0)


class _AnnDataSelector:
    """Resolves one query against an AnnData instance, does not evaluate the query.

    The filters in the queries are not applied, this selects the data
    from the table only.
    """

    @classmethod
    def get_layer(
        cls,
        table: AnnData,
        axis: str = "obs",
        layer: LayerAcc | None = None,
        query: Query | None = None,
        idx: np.ndarray | None = None,
    ) -> np.ndarray:
        """Get the layers of the table for the given query."""
        if layer is None:
            layer = A.layers[None] if query.layer_name == "X" else A.layers[query.layer_name]
        if idx is None:
            return table[layer]
        return table[layer][idx] if axis == "var" else table[layer][:, idx]

    @classmethod
    def to_dense(cls, _x: np.ndarray | csr_matrix) -> np.ndarray:
        """Get the layers of the table for the given query and return dense arrays."""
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

    @classmethod
    def _validate_lookup_keys(
        cls,
        table: AnnData,
        query: Query,
        table_key: MetaAcc | MultiMapAcc | GraphMapAcc | None = None,
    ) -> MetaAcc | MultiMapAcc | GraphMapAcc:
        """Validate the lookup keys for the given query."""
        verified = _validate_table_key_lookup_value(
            query.field, query.var_column, query.layer_name, table_key
        )
        if table_key is None:
            table_key = query.get_query_keys(table=table, strict=True)
        if table_key in (A.obsp, A.varp):
            msg = f"Table key {table_key} is not supported for selection."
            raise NotImplementedError(msg)

        return table_key, verified

    @classmethod
    def select_view(
        cls,
        table: AnnData,
        query: Query,
        table_key: MetaAcc | MultiMapAcc | GraphMapAcc | None = None,
    ) -> pd.Series | np.ndarray | ak.Array:
        """Returns the data from the specified element.

        Args:
            table: The AnnData object to analyze.
            query: The query to evaluate on the data.
            axis: The axis to filter on, either "obs" or "var".
            table_key: The table_key to get the data from. Can be "var",
                "var_columns", "obs", or "obsm". If None, will try to infer
                the table_key from the column name.
        """
        table_key, verified = cls._validate_lookup_keys(table, query, table_key)
        if query.is_awkfield(table_key):
            return AwkwardFilter(table=table, queries=[query]).select(None)
        return table[table_key[verified]]

    @classmethod
    def select_data(
        cls,
        table: AnnData,
        query: Query,
        axis: str = "obs",
        table_key: MetaAcc | MultiMapAcc | GraphMapAcc | None = None,
    ) -> pd.Series | np.ndarray | ak.Array:
        """Returns the data from the specified element.

        Args:
            table: The AnnData object to analyze.
            query: The query to evaluate on the data.
            axis: The axis to filter on, either "obs" or "var".
            table_key: The table_key to get the data from. Can be "var",
                "var_columns", "obs", or "obsm". If None, will try to infer
                the table_key from the column name.
        """
        table_key, verified = cls._validate_lookup_keys(table, query, table_key)
        #
        if query.is_awkfield(table_key):
            return AwkwardFilter(table=table, queries=[query]).select(None)
        #
        if table_key in (A.layers, A.varm, A.obsm) or table_key.dim == axis:
            return cls.to_dense(table[table_key[verified]])
        #
        if query.var_column is None:
            var_index = pd.Index(table[table_key[None]]).get_indexer(_as_list(query.field))
            return cls.to_dense(cls.get_layer(table, axis, query=query, idx=var_index))
        #
        var_index = pd.Index(table[table_key[query.var_column]]).get_indexer(
            _as_list(query.field)
        )
        return cls.to_dense(cls.get_layer(table, axis, query=query, idx=var_index))


class TablesFilter:
    """General utilities for filtering table elements and selecting data.

    Args:
        table: The AnnData object to analyze.
        sampleid: The sample id to use for the table.
        groups: The groups filter to use for the table.
        axis: The axis to filter on, either "obs" or "var".
        **kwargs: An additional query for the table allowing for a single query
            to be passed as keyword arguments. This is combined with the ``groups``
            argument to form a single groups filter.
    """

    def __init__(
        self,
        table: AnnData,
        sampleid: str | None = None,
        groups: (
            QuerySet | Mapping[str, Any] | Sequence[QuerySet | Mapping[str, Any]] | None
        ) = None,
        axis: Literal["obs", "var"] = "obs",
        **kwargs,
    ):
        self.table = table
        self.sampleid = sampleid
        self.axis = axis
        self._selector = _AnnDataSelector
        self.groups = QuerySet.from_inputs(groups, **kwargs)
        self.source_axes = [
            query.get_query_keys(table=table, strict=True) for query in self.groups
        ]

    @property
    def _default_mask(self) -> np.ndarray:
        """Get the default mask for the table."""
        return (
            np.ones(self.table.n_obs, dtype=bool)
            if self.axis == "obs"
            else np.ones(self.table.n_vars, dtype=bool)
        )

    def _resolve_sample_mask(self) -> None:
        """Get the sample query if not present in queries and the table has the sampleid."""
        if (
            self.sampleid is None
            or any(q.field == self.sampleid for q in self.groups)
            or self.sampleid not in get_sampleid(self.table)
        ):
            return
        sample_query = Query(field=get_sidus_keys(self.table)[2], value=self.sampleid)
        self.groups.root.append(sample_query)

    def _get_query_plan(self) -> dict[str, list[list[Query]]]:
        """Separate queries into a plan for execution.

        Separate into the following tiers:
        - The top level distiguishes between 'var' and 'obs' queries
        - The second level groups queries from left to right separated by OR
          or XOR operators
        - The third level is a list of queries that are ANDed together.
        """
        outer_queries = {"obs": [], "var": [], "awk": []}
        inner_queries = {"obs": [], "var": [], "awk": []}
        #
        for k, query in zip(self.source_axes, self.groups, strict=True):
            if query.operator.is_noop():
                continue
            if k == A.layers:
                msg = (
                    "layer queries do not have an axis and cannot be used to "
                    "select data from a table."
                )
                raise ValueError(msg)
            inner_queries[k.dim].append(query)
            if query.operator.is_or():
                outer_queries[k.dim].append(inner_queries[k.dim])
                inner_queries[k.dim] = []
        # shape is 'var': [[query1, query2], [query3]], 'obs': [[query4, query5]]
        for axis in ("obs", "var", "awk"):
            if inner_queries[axis]:
                outer_queries[axis].append(inner_queries[axis])
        return outer_queries

    def _join_awkward_groups(self, axis_plan: list[list[Query]]) -> ak.Array | None:
        """Handle the obsm groups filter input."""
        if not axis_plan:
            return None
        axis_mask = None
        for or_group in axis_plan:
            group_mask = AwkwardFilter(self.table).get_queries_mask(or_group)
            if group_mask is None:
                continue
            if axis_mask is None:
                axis_mask = group_mask
            else:
                axis_mask = ak.any([group_mask, axis_mask], axis=0)
        return AwkwardFilter(self.table, queries=axis_plan).get_queries_mask()

    def _join_groups(self, axis_plan: list[list[Query]]) -> np.ndarray | None:
        """Join a single axis plan of queries with logical AND and OR."""
        if not axis_plan:
            return None
        #
        axis_mask = None
        for or_group in axis_plan:
            initial_group_query = or_group[0]
            group_mask = initial_group_query.operator.eval(
                self._selector.select_view(self.table, initial_group_query)
            )
            for query in or_group[1:]:
                group_mask = query.operator.join(
                    query.operator.eval(self._selector.select_view(self.table, query)),
                    group_mask,
                )
            if axis_mask is None:
                axis_mask = group_mask
            else:
                axis_mask = initial_group_query.operator.join(group_mask, axis_mask)
        #
        return axis_mask

    def get_group_masks(self) -> None:
        """Return table and obsm masks from the provided groups filter."""
        if self.groups is self.sampleid is None:
            return
        self._resolve_sample_mask()
        #
        if self.groups is None:
            return
        #
        plan = self._get_query_plan()
        #
        axes_masks = {axis: self._join_groups(plan[axis]) for axis in ("obs", "var")}
        axes_masks["awk"] = self._join_awkward_groups(plan["awk"])


class TablesSelector:
    """Resolves a set of queries for selecting data from and an AnnData instance.

    Args:
        table: The AnnData object to analyze.
        column: The column filter to use for the table.
        mask: A boolean mask to filter the table.
        awkward_mask: A boolean mask to filter the awkward array.
        axis: The axis to filter on, either "obs" or "var".
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        table: AnnData,
        column: (
            QuerySet | Mapping[str, Any] | Sequence[QuerySet | Mapping[str, Any]] | None
        ) = None,
        mask: np.ndarray | None = None,
        awkward_mask: ak.Array | None = None,
        axis: Literal["obs", "var"] = "obs",
        **kwargs,
    ):
        self.table = table
        self.axis = axis
        self._awkward_mask, self._current_mask = self._resolve_masks(mask, awkward_mask)
        self._selector = _AnnDataSelector
        self.columns = QuerySet.from_inputs(column, **kwargs)
        self.source_axes = [
            query.get_query_keys(table=table, strict=True) for query in self.columns
        ]

    def _resolve_masks(
        self, mask: np.ndarray | None, awkward_mask: ak.Array | None
    ) -> tuple[tuple[np.ndarray | None, ak.Array | None], np.ndarray | None]:
        """Set the masks for the table and awkward array."""
        if awkward_mask is None:
            return (mask, None), mask
        if all(
            query.is_awkfield(k)
            for query, k in zip(self.columns, self.source_axes, strict=True)
        ):
            return (mask, awkward_mask), None
        tmp_awkward = np.asarray(ak.any(awkward_mask, axis=1))
        composite_mask = tmp_awkward if mask is None else tmp_awkward & mask
        return (mask, awkward_mask), composite_mask

    def select_from_queries(self) -> pd.Series | np.ndarray | None:
        """Returns the data from the specified element."""
        #
        adata = (
            self.table[self._current_mask] if self._current_mask is not None else self.table
        )
        if not self.columns:
            return adata.X if self.axis == "obs" else adata.layers
        #
        out = [
            _AnnDataSelector.select_data(adata, query, self.axis, table_key)
            for table_key, query in zip(self.source_axes, self.columns, strict=True)
        ]
        #
        return None if not out else out[0] if len(out) == 1 else np.concatenate(out, axis=0)
