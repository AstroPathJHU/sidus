"""tests for the sidus.tools.cluster._cluster_metrics module."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array, csr_matrix

from sidus.logging.exceptions import ClusterEvalInputError
from sidus.testing import AnnDataConfig, create_anndata
from sidus.tools.cluster._cluster_metrics import evaluate_clustering


class TestMethod:
    """The clustering method is checked before anything is clustered."""

    @pytest.mark.parametrize("param_list", [None, [2]], ids=["default-params", "given-params"])
    def test_raises_when_method_is_unknown(self, adata, param_list):
        """An unknown method is refused whether or not parameters are given."""
        adata.obsm["X_pca"] = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])

        with pytest.raises(ClusterEvalInputError, match="is not a clustering method"):
            evaluate_clustering(adata, method="dbscan", param_list=param_list)

    @pytest.mark.parametrize("key", ["key_added", "resolution", "neighbors_key"])
    def test_raises_when_leiden_kwargs_set_an_owned_argument(self, adata, key):
        """``leiden_kwargs`` cannot set what the evaluation sets on each Leiden run."""
        with pytest.raises(ClusterEvalInputError, match="'leiden_kwargs' cannot set"):
            evaluate_clustering(adata, method="leiden", leiden_kwargs={key: "x"})


class TestKMeans:
    """k-means evaluation over a sweep of k."""

    @pytest.fixture(autouse=True)
    def setup(self, adata):
        """Plant two tight pairs of points in ``obsm["X_pca"]``."""
        # pylint: disable=attribute-defined-outside-init
        adata.obsm["X_pca"] = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
        self.adata = adata

    def test_row_per_k_when_k_gives_two_or_more_clusters(self):
        """Each k writes ``<prefix>_k<k>`` to ``obs``; only k giving two clusters adds a row."""
        out = evaluate_clustering(
            self.adata, method="kmeans", param_list=[1, 2, 3], cluster_prefix="grp"
        )

        rows = out.set_index("cluster_key")
        assert sorted(rows.index) == ["grp_k2", "grp_k3"]
        assert {"grp_k1", "grp_k2", "grp_k3"} <= set(self.adata.obs.columns)
        assert rows["n_clusters"].to_dict() == {"grp_k2": 2, "grp_k3": 3}
        assert rows.loc["grp_k2", "calinski_harabasz"] == pytest.approx(10000)
        assert rows["modularity"].isna().all()

    def test_kmeans_clusters_use_rep_when_tables_name_a_layer(self, sdata):
        """k-means reads ``use_rep``, whatever layer the tables were selected with."""
        table = sdata["test_rna"]
        table.obsm["X_pca"] = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])

        out = evaluate_clustering(
            sdata, tables="test_rna", layer_name="normalized", method="kmeans", param_list=[2]
        )

        labels = table.obs["cluster_k2"].tolist()
        assert out["n_clusters"].tolist() == [2]
        assert labels[0] == labels[1] != labels[2] == labels[3]

    def test_k_sweeps_5_to_19_when_no_params_given(self):
        """Without ``param_list``, k-means sweeps k from 5 to 19."""
        adata = create_anndata(AnnDataConfig(count=20))
        adata.obsm["X_pca"] = np.random.default_rng(0).normal(size=(20, 2))

        out = evaluate_clustering(adata, method="kmeans")

        assert sorted(out["param"]) == list(range(5, 20))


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

    @pytest.mark.parametrize("sparse_format", [csr_matrix, csr_array], ids=["matrix", "array"])
    def test_row_per_resolution_when_cliques_disconnected(self, sparse_format):
        """Each resolution finds the two cliques, whose modularity is 2 * (1/2 - 1/4)."""
        graph = self.adata.obsp["connectivities"]
        self.adata.obsp["connectivities"] = sparse_format(graph)

        out = evaluate_clustering(self.adata, method="leiden", param_list=[0.5, 0.9])

        rows = out.set_index("cluster_key")
        assert sorted(rows.index) == ["cluster_0.50", "cluster_0.90"]
        assert rows["n_clusters"].tolist() == [2, 2]
        np.testing.assert_allclose(rows["modularity"], 0.5, atol=1e-12)

    def test_resolution_sweeps_when_no_params_given(self):
        """Without ``param_list``, Leiden sweeps resolutions 0.1 to 0.95 in steps of 0.05."""
        out = evaluate_clustering(self.adata, method="leiden")

        np.testing.assert_allclose(np.sort(out["param"]), np.arange(10, 100, 5) / 100)

    def test_graph_read_from_neighbors_key_when_given(self):
        """Clusters and modularity come from the graph ``neighbors_key`` names."""
        self.adata.obsp["knn_connectivities"] = self.adata.obsp.pop("connectivities")
        keys = {"connectivities_key": "knn_connectivities", "distances_key": "knn_distances"}
        self.adata.uns["knn"] = keys
        del self.adata.uns["neighbors"]

        out = evaluate_clustering(
            self.adata, method="leiden", param_list=[0.5], neighbors_key="knn"
        )

        assert out["n_clusters"].tolist() == [2]
        np.testing.assert_allclose(out["modularity"], 0.5, atol=1e-12)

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


class TestTableSelection:
    """Evaluation runs on each selected table."""

    @pytest.mark.parametrize(
        ("tables", "expected"),
        [(None, ["dummy", "test_rna"]), ("dummy", ["dummy"]), (["dummy"], ["dummy"])],
        ids=["every-table", "one-name", "listed"],
    )
    def test_rows_per_table_when_tables_selected(self, sdata, tables, expected):
        """``tables`` narrows the evaluation, and each table it keeps gets its own rows."""
        pairs = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
        for name in ("dummy", "test_rna"):
            sdata[name].obsm["X_pca"] = pairs.copy()

        out = evaluate_clustering(sdata, tables=tables, method="kmeans", param_list=[2])

        assert sorted(out["table_name"]) == expected
