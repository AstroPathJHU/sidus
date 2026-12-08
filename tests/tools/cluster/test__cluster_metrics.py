"""Tests for the sidus.tools.cluster._cluster_metrics module."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array, csr_matrix

from sidus.logging.exceptions import ClusterEvalInputError
from sidus.testing import AnnDataConfig, create_anndata
from sidus.tools.cluster._cluster_metrics import evaluate_clustering


class TestInputs:
    """The method and Leiden keyword arguments are checked before anything is clustered."""

    @pytest.mark.parametrize(
        ("build", "match"),
        [
            ({"method": "dbscan", "param_list": [2]}, "is not a clustering method"),
            ({"leiden_kwargs": {"key_added": "x"}}, "'leiden_kwargs' cannot set"),
            ({"leiden_kwargs": {"resolution": "x"}}, "'leiden_kwargs' cannot set"),
            ({"leiden_kwargs": {"neighbors_key": "x"}}, "'leiden_kwargs' cannot set"),
        ],
        ids=["unknown-method", "key-added", "resolution", "neighbors-key"],
    )
    def test_raises_when_method_or_leiden_kwargs_invalid(self, adata, build, match):
        """An unknown method, or ``leiden_kwargs`` setting a key the run owns, is refused."""
        with pytest.raises(ClusterEvalInputError, match=match):
            evaluate_clustering(adata, **build)


class TestLeiden:
    """Leiden evaluation over a sweep of resolutions on a precomputed neighbors graph."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Plant two disconnected, equal four-node cliques and matching blobs in ``X_pca``."""
        # pylint: disable=attribute-defined-outside-init
        self.block = np.kron(np.eye(2), np.ones((4, 4)))
        self.adata = create_anndata(AnnDataConfig(count=8))
        blobs = np.repeat([[0.0, 0.0], [5.0, 5.0]], 4, axis=0)
        self.adata.obsm["X_pca"] = blobs + np.arange(8)[:, None] * 0.01
        self.adata.obsp["connectivities"] = csr_matrix(self.block - np.eye(8))
        self.adata.uns["neighbors"] = {"connectivities_key": "connectivities"}

    @pytest.mark.parametrize(
        ("sparse", "key", "obsp_key"),
        [(csr_array, "neighbors", "connectivities"), (csr_matrix, "knn", "knn_obsp")],
        ids=["array", "neighbors-key"],
    )
    def test_row_per_resolution_when_cliques_disconnected(self, sparse, key, obsp_key):
        """The two cliques of the ``neighbors_key`` graph score modularity 2 * (1/2 - 1/4)."""
        graph = sparse(self.adata.obsp.pop("connectivities"))
        del self.adata.uns["neighbors"]
        self.adata.obsp[obsp_key] = graph
        # scanpy reads both key names from a neighbors entry other than ``neighbors``
        self.adata.uns[key] = {"connectivities_key": obsp_key, "distances_key": "distances"}

        out = evaluate_clustering(
            self.adata, method="leiden", param_list=[0.5, 0.9], neighbors_key=key
        )

        rows = out.set_index("cluster_key")
        assert sorted(rows.index) == ["cluster_0.50", "cluster_0.90"]
        assert rows["n_clusters"].tolist() == [2, 2]
        np.testing.assert_allclose(rows["modularity"], 0.5, atol=1e-12)

    def test_resolution_sweeps_when_no_params_given(self):
        """Without ``param_list``, Leiden sweeps resolutions 0.1 to 0.95 in steps of 0.05."""
        out = evaluate_clustering(self.adata, method="leiden")

        expected = np.arange(10, 100, 5) / 100
        np.testing.assert_allclose(np.sort(out["param"]), expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(
        ("leiden_kwargs", "n_clusters"),
        [({}, 2), ({"use_weights": False}, 1)],
        ids=["weighted", "unweighted"],
    )
    def test_leiden_kwargs_reach_leiden_when_given(self, leiden_kwargs, n_clusters):
        """Weak edges between the cliques merge them only when Leiden ignores weights."""
        graph = self.block - np.eye(8) + 0.01 * (1 - self.block)
        self.adata.obsp["connectivities"] = csr_matrix(graph)

        evaluate_clustering(
            self.adata, method="leiden", param_list=[0.5], leiden_kwargs=leiden_kwargs
        )

        assert self.adata.obs["cluster_0.50"].nunique() == n_clusters

    def test_modularity_scored_when_labels_are_not_integers(self):
        """Labels such as ``restrict_to`` writes, ``"A,0"`` beside ``"B"``, are scored."""
        self.adata.obs["group"] = pd.Categorical(["A"] * 4 + ["B"] * 4)
        restrict = {"restrict_to": ("group", ["A"])}

        out = evaluate_clustering(
            self.adata, method="leiden", param_list=[0.5], leiden_kwargs=restrict
        )

        assert out["n_clusters"].tolist() == [2]
        np.testing.assert_allclose(out["modularity"], 0.5, atol=1e-12)


class TestKMeans:
    """k-means evaluation over a sweep of k, on each table."""

    def test_row_per_table_and_k_when_k_gives_two_or_more_clusters(self, sdata):
        """k-means on ``use_rep`` labels each table per k; a k with one cluster adds no row."""
        pairs = np.array([[0.0, 0.0], [5.0, 5.0], [0.1, 0.0], [5.1, 5.0]])
        for name in ("dummy", "test_rna"):
            sdata[name].obsm["X_pca"] = pairs.copy()

        out = evaluate_clustering(
            sdata,
            layer_name="normalized",
            method="kmeans",
            param_list=[1, 2, 3],
            cluster_prefix="grp",
        )

        assert sorted(out["table_name"]) == ["dummy", "dummy", "test_rna", "test_rna"]
        assert out["modularity"].isna().all()
        for name in ("dummy", "test_rna"):
            rows = out[out["table_name"] == name].set_index("cluster_key")
            assert rows["n_clusters"].to_dict() == {"grp_k2": 2, "grp_k3": 3}
            assert rows.loc["grp_k2", "calinski_harabasz"] == pytest.approx(10000)
            assert {"grp_k1", "grp_k2", "grp_k3"} <= set(sdata[name].obs.columns)
            labels = sdata[name].obs["grp_k2"].tolist()
            assert labels[0] == labels[2] != labels[1] == labels[3]

    def test_k_sweeps_5_to_19_when_no_params_given(self):
        """Without ``param_list``, k-means sweeps k from 5 to 19."""
        adata = create_anndata(AnnDataConfig(count=20))
        adata.obsm["X_pca"] = np.random.default_rng(0).normal(size=(20, 2))

        out = evaluate_clustering(adata, method="kmeans")

        assert sorted(out["param"]) == list(range(5, 20))
