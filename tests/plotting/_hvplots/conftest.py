"""Fixtures for the interactive HoloViews plotting tests."""

import numpy as np
import pytest
from spatialdata import SpatialData

from sidus.testing import AnnDataConfig, SpatialDataConfig, create_sdata


@pytest.fixture
def sdata_heatmap() -> SpatialData:
    """A 12-spot ``test_rna`` table in three marker groups, with ranking and PCA results.

    - ``X[i, j]`` is ``j``, plus 10 on the two marker genes of row ``i``'s ``group``: ``A``
      (rows 0, 3, ...) marks ``CD3E``, ``CD8A``; ``B`` marks ``MS4A1``, ``CD19``; ``C``
      marks ``EPCAM``, ``KRT8``. ``cluster`` holds the same groups as ``0``, ``1``, ``2``.
    - ``obs["total_counts"]`` and ``var["mean_counts"]`` are unique numbers to rank by;
      ``var["gene_ids"]`` is ``ENSG1`` to ``ENSG6``.
    - ``uns["rank_genes_groups"]["names"]`` ranks three genes per group;
      ``uns["dendrogram_group"]`` orders the groups ``B``, ``A``, ``C``.
    - ``obsm["X_pca"]`` is ``-arange(24).reshape(12, 2)``; ``varm["PCs"]`` holds loadings.
    """
    groups = ["A", "B", "C"]
    x = np.arange(6.0) + 10 * np.tile(np.kron(np.eye(3), np.ones(2)), (4, 1))
    ranked = [["CD3E", "CD8A", "MS4A1"], ["MS4A1", "CD19", "EPCAM"], ["EPCAM", "KRT8", "CD3E"]]
    icoord, dcoord = [[5, 5, 15, 15], [10, 10, 25, 25]], [[0, 1, 1, 0], [1, 2, 2, 0]]
    loadings = [[0.1, -0.3], [0.5, 0.1], [-0.2, 0.4], [0.3, -0.5], [-0.4, 0.2], [0.0, 0.3]]
    table_config = AnnDataConfig(
        count=12,
        n_vars=6,
        x=x,
        var_names=["CD3E", "CD8A", "MS4A1", "CD19", "EPCAM", "KRT8"],
        obs_cols={
            "group": groups * 4,
            "cluster": [0, 1, 2] * 4,
            "total_counts": [5.0, 12.0, 3.0, 8.0, 1.0, 11.0, 7.0, 2.0, 10.0, 4.0, 9.0, 6.0],
        },
        var_cols={
            "gene_ids": [f"ENSG{i}" for i in range(1, 7)],
            "mean_counts": [0.1, 0.6, 0.3, 0.5, 0.2, 0.4],
        },
        obsm={"X_pca": -np.arange(24.0).reshape(12, 2)},
        varm={"PCs": np.array(loadings)},
        uns={
            "rank_genes_groups": {"names": np.rec.fromarrays(ranked, names=groups)},
            "dendrogram_group": {
                "groupby": ["group"],
                "categories_ordered": ["B", "A", "C"],
                "dendrogram_info": {"icoord": icoord, "dcoord": dcoord},
            },
        },
    )
    return create_sdata(SpatialDataConfig(count=12, table_config=table_config))
