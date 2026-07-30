"""Data filters for handling query configurations."""

from collections.abc import Mapping, Sequence
from numbers import Number
from typing import Any, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata.acc import A, GraphMapAcc, LayerAcc, MetaAcc, MultiMapAcc
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo

from sidus.tools.query._operator import LogicalOperation, Operation
from sidus.tools.query._query_config import QueryConfig, QueryConfigSet
from sidus.utils._tables import (
    _awkward_mask_like,
    _validate_awkward_field,
    _validate_table_key_lookup_value,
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

    def __init__(
        self,
        table: AnnData | None = None,
        array: ak.Array | None = None,
        queries: QueryConfigSet | None = None,
    ):
        self.table = table
        #
        self.array = array
        self.queries = QueryConfigSet(queries)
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
        for query in self.queries:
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

    def _select_query_data(
        self,
        query: QueryConfig,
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
        query: QueryConfig | None = None,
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
        query: QueryConfig,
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
        query: QueryConfig,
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
        query: QueryConfig,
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
            QueryConfigSet
            | Mapping[str, Any]
            | Sequence[QueryConfigSet | Mapping[str, Any]]
            | None
        ) = None,
        axis: Literal["obs", "var"] = "obs",
        **kwargs,
    ):
        self.table = table
        self.sampleid = sampleid
        self.axis = axis
        self._selector = _AnnDataSelector
        self.groups = QueryConfigSet.from_inputs(groups, **kwargs)
        self.source_axes = [
            query.get_query_keys(table=table, strict=True) for query in self.groups
        ]

    def _resolve_sample_mask(self, common_mask: np.ndarray) -> np.ndarray:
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

    def _filter_on_groups(self, common_mask: np.ndarray) -> np.ndarray:
        """Handle the groups filter input."""
        table_groups = (
            (k, query)
            for query, k in zip(self.groups, self.source_axes, strict=True)
            if not query.is_awkfield(k)
        )
        #
        if not table_groups:
            return common_mask
        #
        set_masks = [common_mask.copy()]
        join_types = [
            q.operator.join
            for _, q in table_groups
            if q.operator.join in (LogicalOperation.OR, LogicalOperation.XOR)
            and not q.operator.is_noop()
        ]
        #
        for table_key, query in table_groups:
            if query.operator.is_noop():
                continue
            if query.operator.join in (LogicalOperation.OR, LogicalOperation.XOR):
                set_masks.append(common_mask.copy())
            query.operator.apply_join(
                query.operator.apply(self._selector.select_view(self.table, query, table_key)),
                set_masks[-1],
            )
        #
        common_mask = set_masks[0]
        #
        if len(set_masks) > 1:
            for join_type, mask in zip(join_types, set_masks[1:], strict=True):
                join_type.numpy(common_mask, mask, out=common_mask)
        #
        return pd.Series(common_mask, index=self.table.obs.index)

    def _filter_on_awk_obsm_groups(self) -> ak.Array | None:
        """Handle the obsm groups filter input."""
        obsm_groups = [
            query
            for query, k in zip(self.groups, self.source_axes, strict=True)
            if query.is_awkfield(k)
        ]
        return AwkwardFilter(self.table, queries=obsm_groups).get_queries_mask()

    def get_group_masks(
        self, common_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, ak.Array | None]:
        """Return table and obsm masks from the provided groups filter."""
        common_mask = self._resolve_sample_mask(common_mask)
        #
        if not self.groups:
            return common_mask, None
        #
        if common_mask is None:
            common_mask = np.ones(self.table.n_obs, dtype=bool)
        #
        common_mask = self._filter_on_groups(common_mask)
        # convert awkward filter and join with common mask if column not awk
        awkward_mask = self._filter_on_awk_obsm_groups()
        #
        return common_mask, awkward_mask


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
            QueryConfigSet
            | Mapping[str, Any]
            | Sequence[QueryConfigSet | Mapping[str, Any]]
            | None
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
        self.columns = QueryConfigSet.from_inputs(column, **kwargs)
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
