"""tests for the sidus.tools.cluster._cluster_metrics module."""

import numpy as np

from sidus.tools.cluster._cluster_metrics import evaluate_clustering


def test_kmeans_clusters_use_rep_when_tables_name_a_layer(sdata):
    """k-means reads ``use_rep``, whatever layer the tables were selected with."""
    table = sdata["test_rna"]
    table.obsm["X_pca"] = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])

    out = evaluate_clustering(
        sdata, tables="test_rna", layer_name="normalized", method="kmeans", param_list=[2]
    )

    labels = table.obs["cluster_k2"].tolist()
    assert out["n_clusters"].tolist() == [2]
    assert labels[0] == labels[1] != labels[2] == labels[3]
