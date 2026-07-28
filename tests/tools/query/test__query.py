"""Behavior tests for AnnData query selection."""

import numpy as np
import pytest
from anndata import AnnData
from anndata.acc import A

from sidus.tools.query._query import TablesSelector, _AnnDataSelector
from sidus.tools.query._query_config import QueryConfig


class TestAnnDataSelector:
    """Tests for resolving AnnData representations."""

    @pytest.mark.parametrize("layer_name", [None, "X"], ids=["default", "explicit-X"])
    def test_get_representation_acc_ref_returns_x_for_primary_matrix(
        self,
        mock_adata: AnnData,
        layer_name: str | None,
    ):
        """Default and explicit X inputs resolve to the primary matrix accessor."""
        selector = _AnnDataSelector(mock_adata)

        out = selector.get_representation_acc_ref(QueryConfig(layer_name=layer_name))

        assert out is A.X

    def test_get_representation_acc_ref_returns_layers_for_named_layer(
        self,
        mock_adata: AnnData,
    ):
        """A named AnnData layer remains distinct from the primary matrix."""
        selector = _AnnDataSelector(mock_adata)

        out = selector.get_representation_acc_ref(QueryConfig(layer_name="raw"))

        assert out is A.layers


class TestTablesSelector:
    """Tests for projecting resolved AnnData representations."""

    @pytest.mark.parametrize("layer_name", [None, "X"], ids=["default", "explicit-X"])
    def test_select_from_queries_projects_primary_matrix(
        self,
        mock_adata: AnnData,
        layer_name: str | None,
    ):
        """Default and explicit X projections return the complete primary matrix."""
        out = TablesSelector(
            mock_adata,
            layer_name=layer_name,
        ).select_from_queries()

        np.testing.assert_array_equal(out, np.asarray(mock_adata.X))
