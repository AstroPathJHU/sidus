"""Data filters for handling query configurations."""

from collections.abc import Mapping, Sequence
from numbers import Number
from typing import Any, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata.acc import A, GraphMapAcc, LayerMapAcc, MetaAcc, MultiMapAcc
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo

from sidus.tools.query._operator import LOGICAL_OPS, LogicalOperation, Operation
from sidus.tools.query._query_config import QueryConfig, QueryConfigSet
from sidus.utils._tables import _awkward_mask_like, _validate_awkward_field, get_sidus_keys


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


def _validate_x(_x: np.ndarray | csr_matrix | ak.Array) -> None:
    """AnnData acc should return a sparse numpy array, but not tested.

    Will be removed once validated.
    """
    if (  # pylint: disable=too-many-boolean-expressions
        (isinstance(_x, np.ndarray) and _x.base is not None)
        or isspmatrix_coo(_x)
        or issparse(_x)
        or (_x.ndim >= 1 and _x.shape[-1] == 1)
    ):
        msg = (
            "Not normalized by anndata internals "
            f"correctly. Got {type(_x)} with shape {_x.shape}."
        )
        raise ValueError(msg)


class _AnnDataSelector:
    """Resolves one query against an AnnData instance, does not evaluate the query.

    The filters in the queries are not applied, this selects the data
    from the table only.

    Args:
        table: The AnnData object to analyze.
        axis: The axis to filter on, either "obs" or "var".
        awkward_query_masks: A tuple of (common_mask, awkward_mask) to filter the table
            and awkward array, respectively.
        common_query_masks: A boolean mask to filter the table.
    """

    def __init__(
        self,
        table: AnnData,
        axis: Literal["obs", "var"] = "obs",
        awkward_query_masks: tuple[np.ndarray | None, ak.Array | None] = (None, None),
        common_query_masks: np.ndarray | None = None,
    ):
        self.table = table
        self.axis = axis
        self.awkward_query_masks = awkward_query_masks
        self.common_query_masks = common_query_masks

    @property
    def _adata(self) -> AnnData:
        """Get the table with optional filtering."""
        return (
            self.table
            if self.common_query_masks is None
            else (
                self.table[self.common_query_masks]
                if self.axis == "obs"
                else self.table[:, self.common_query_masks]
            )
        )

    def get_representation_acc_ref(
        self, query: QueryConfig
    ) -> LayerMapAcc | MultiMapAcc | GraphMapAcc:
        """Get the representation of the table for the given query."""
        if query.layer_name in (None, "X"):
            return A.X
        if query.layer_name in self.table.layers:
            return A.layers
        if query.layer_name in self.table.obsm:
            return A.obsm
        if query.layer_name in self.table.varm:
            return A.varm
        raise NotImplementedError

    def _get_representation(self, query: QueryConfig) -> np.ndarray:
        """Get the representation of the table for the given query."""
        acc = self.get_representation_acc_ref(query)
        return self._adata[acc[query.layer_name]]

    def get_layers(self, query: QueryConfig, idx: np.ndarray | None = None) -> np.ndarray:
        """Get the layers of the table for the given query."""
        _x = self._get_representation(query)
        _validate_x(_x)
        return _x if idx is None else _x[idx] if self.axis == "obs" else _x[:, idx]

    def _get_data_view(
        self, query: QueryConfig, table_key: MetaAcc | MultiMapAcc | GraphMapAcc
    ) -> pd.Series | pd.DataFrame | np.ndarray | csr_matrix | ak.Array:
        """Returns the data from the specified element.

        Args:
            query: The query to evaluate on the data.
            table_key: The table_key to get the data from. Can be "var",
                "var_columns", "obs", or "obsm". If None, will try to infer
                the table_key from the column name.
        """
        match table_key:
            case A.var if query.field is not None:
                return self._adata[A.var[query.field]]
            case A.var if query.var_column is not None:
                return self._adata[A.var[query.var_column]]
            case A.varm:
                return self._adata[A.varm[query.field]]
            case A.obs:
                return self._adata[A.obs[query.field]]
            case A.obsm if ":" in query.field:
                return AwkwardFilter(self.table, queries=query).select(
                    *self.awkward_query_masks
                )
            case A.obsm:
                return self._adata[A.obsm[query.field]]
            case None:
                return self._get_representation(query)
        raise NotImplementedError

    def get_table_key_from_query(
        self,
        query: QueryConfig,
        table_key: MetaAcc | MultiMapAcc | GraphMapAcc | None = None,
    ) -> MetaAcc | MultiMapAcc | GraphMapAcc | None:
        """Get the table key from the query."""
        if table_key is None and query.field is not None:
            return query.get_query_keys(table=self.table, strict=True)
        return table_key

    def select(
        self,
        query: QueryConfig,
        table_key: MetaAcc | MultiMapAcc | GraphMapAcc | None = None,
    ) -> pd.Series | np.ndarray | ak.Array:
        """Returns the data from the specified element.

        Args:
            query: The query to evaluate on the data.
            table_key: The table_key to get the data from. Can be "var",
                "var_columns", "obs", or "obsm". If None, will try to infer
                the table_key from the column name.
        """
        table_key = self.get_table_key_from_query(query, table_key)
        return self._get_data_view(query, table_key)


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
        self._selector = _AnnDataSelector(
            table=self.table,
            axis=self.axis,
            awkward_query_masks=self._awkward_mask,
            common_query_masks=self._current_mask,
        )
        self.columns = QueryConfigSet.from_inputs(column, **kwargs)

    def _resolve_masks(
        self, mask: np.ndarray | None, awkward_mask: ak.Array | None
    ) -> tuple[tuple[np.ndarray | None, ak.Array | None], np.ndarray | None]:
        """Set the masks for the table and awkward array."""
        if awkward_mask is None:
            return (mask, None), mask
        #
        table_keys = [(q.field, q.get_query_keys(table=self.table)) for q in self.columns]
        if all(":" in field and k == A.obsm for field, k in table_keys):
            return (mask, awkward_mask), None
        tmp_awkward = np.asarray(ak.any(awkward_mask, axis=1))
        composite_mask = tmp_awkward if mask is None else tmp_awkward & mask
        return (mask, awkward_mask), composite_mask

    def select_from_queries(
        self, table_key: MetaAcc | MultiMapAcc | GraphMapAcc | None = None
    ) -> pd.Series | np.ndarray | None:
        """Returns the data from the specified element."""
        if not self.columns:
            return None
        #
        data = []
        for query in self.columns:
            #
            table_key = self._selector.get_table_key_from_query(query, table_key)
            d = self._selector.select(query, table_key)
            #
            if table_key is None:
                table_key = self._selector.get_representation_acc_ref(query)
            if table_key not in (None, A.layers) and table_key.dim != self.axis:
                d = self._selector.get_layers(query, idx=query.operator.apply(d))
            data.append(d)
        #
        return (
            None if not data else data[0] if len(data) == 1 else np.concatenate(data, axis=0)
        )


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
        mask: np.ndarray | None = None,
        awkward_mask: ak.Array | None = None,
        axis: Literal["obs", "var"] = "obs",
        **kwargs,
    ):
        self.table = table
        self.sampleid = sampleid
        self.axis = axis
        self._selector = _AnnDataSelector(
            table=self.table,
            axis=self.axis,
            awkward_query_masks=awkward_mask,
            common_query_masks=mask,
        )
        self.groups = QueryConfigSet.from_inputs(groups, **kwargs)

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
        table_groups = [v for v in self.groups if ":" not in v.field]
        #
        if not table_groups:
            return common_mask
        #
        set_masks = [common_mask.copy()]
        join_types = [
            q.operator.join
            for q in table_groups
            if q.operator.join in (LogicalOperation.OR, LogicalOperation.XOR)
            and not q.operator.is_noop()
        ]
        #
        for query in table_groups:
            if query.operator.is_noop():
                continue
            if query.operator.join in (LogicalOperation.OR, LogicalOperation.XOR):
                set_masks.append(common_mask.copy())
            query.operator.apply_join(
                query.operator.apply(self._selector.select(query)), set_masks[-1]
            )
        #
        common_mask = set_masks[0]
        #
        if len(set_masks) > 1:
            for join_type, mask in zip(join_types, set_masks[1:], strict=True):
                LOGICAL_OPS[join_type](common_mask, mask, out=common_mask)
        #
        return pd.Series(common_mask, index=self.table.obs.index)

    def _filter_on_awk_obsm_groups(self) -> ak.Array | None:
        """Handle the obsm groups filter input."""
        obsm_groups = [v for v in self.groups if ":" in v.field]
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
