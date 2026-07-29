"""Behavior tests for AnnData query selection."""

from typing import Any

import numpy as np
import pytest
from anndata import AnnData
from anndata.acc import A

from sidus.tools.query._query import TablesSelector, _AnnDataSelector
from sidus.tools.query._query_config import QueryConfig


class TestAnnDataSelector:
    """Tests for resolving AnnData representations."""

    VAR_NAMES = ("field", "var_column", "layer_name", "table_key")

    @pytest.mark.parametrize(
        ("config", "expected"),
        [  # column, var_column, layer, table_key
            pytest.param(
                (None, None, "normalized", None), A.layers["normalized"], id="from layer only"
            ),
            pytest.param((None, None, None, None), A.X, id="from none only"),
            pytest.param(
                (None, None, "embedding", None), A.obsm["embedding"], id="layer to obsm"
            ),
            pytest.param((None, None, None, "layers"), A.X, id="layer from Acc"),
        ],
    )
    def test_select_for_configs(
        self,
        mock_adata: AnnData,
        config: tuple[str | None, str | None, str | None, Any],
        expected: Any,
    ):
        """Default and explicit X inputs resolve to the primary matrix accessor."""
        keywords = dict(zip(self.VAR_NAMES, config, strict=True))
        out = _AnnDataSelector.select_view(mock_adata, QueryConfig(**keywords))
        if expected is None:
            assert out is None
        else:
            np.testing.assert_array_equal(out, np.array(mock_adata[expected]))

    @pytest.mark.parametrize(
        ("config", "expected"),
        [  # column, var_column, layer, table_key
            pytest.param(("shared", None, None, "var"), A.var["shared"], id="table key"),
            pytest.param(
                ("ENSG1", "gene_id", "normalized", None), A.var["gene_id"], id="feature layer"
            ),
        ],
    )
    def test_select_for_configs_on_var_obs(
        self,
        mock_adata: AnnData,
        config: tuple[str | None, str | None, str | None, Any],
        expected: Any,
    ):
        """Default and explicit X inputs resolve to the primary matrix accessor."""
        keywords = dict(zip(self.VAR_NAMES, config, strict=True))
        out = _AnnDataSelector.select_view(mock_adata, QueryConfig(**keywords))
        if expected is None:
            assert out is None
        else:
            np.testing.assert_array_equal(out, np.array(mock_adata[expected]))


class TestTablesSelector:
    """Tests for projecting resolved AnnData representations."""

    @pytest.mark.parametrize(
        "layer_name", [None, "X", "normalized"], ids=["default", "explicit-X", "named-layer"]
    )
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
        layer_name = None if layer_name == "X" else layer_name
        np.testing.assert_array_equal(out, np.asarray(mock_adata.layers[layer_name]))
