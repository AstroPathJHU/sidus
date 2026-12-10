"""Tests for the leiden clustering and group ranking pipelines."""

import numpy as np
import pandas as pd
import pytest

from sidus import externals as ext
from sidus.externals.cluster_expression import ClusterExprScanpy, RankAndDendrogramScanpy


class TestClusterLeiden:
    """`ClusterExprScanpy.cluster_leiden` runs the steps each step argument selects."""

    def test_runs_pca_to_leiden_without_scale_when_defaulted(self, clustering_sdata):
        """Bare defaults leave `X` unscaled and give each planted group its own cluster."""
        ClusterExprScanpy(clustering_sdata).cluster_leiden()

        planted = np.repeat([0, 1, 2], 20)
        for table in clustering_sdata.tables.values():
            assert {"X_pca", "X_umap"} <= set(table.obsm)
            assert "connectivities" in table.obsp
            assert "leiden" in table.uns
            assert table.X.min() >= 0
        for name in ("test_rna", "dummy"):
            leiden = clustering_sdata[name].obs["leiden"]
            # two-iteration leiden can move a boundary cell, so each group keeps 18 of its 20
            per_group = pd.crosstab(planted, leiden.to_numpy())
            assert leiden.nunique() == per_group.idxmax(axis=1).nunique() == 3
            assert per_group.max(axis=1).min() >= 18

    @pytest.mark.parametrize(
        ("project", "samples", "expected"),
        [(True, False, ["merged_rna"]), (False, True, ["dummy", "test_rna"])],
        ids=["project", "samples"],
    )
    def test_runs_on_tables_when_scoped(self, clustering_sdata, project, samples, expected):
        """`on_project` selects the merged table and `on_samples` the sample tables."""
        steps = {"pca": True, "neighbors": False, "umap": False, "leiden": False}
        ClusterExprScanpy(clustering_sdata).cluster_leiden(
            on_project=project, on_samples=samples, **steps
        )

        embedded = sorted(k for k, t in clustering_sdata.tables.items() if "X_pca" in t.obsm)
        assert embedded == expected

    def test_only_scale_runs_on_named_layer_when_others_off(self, clustering_sdata):
        """With the other steps off, only scale runs, on the named layer; `X` is untouched."""
        x_before = clustering_sdata["test_rna"].X.copy()

        ClusterExprScanpy(clustering_sdata, layer_name="normalized").cluster_leiden(
            scale=True, pca=False, neighbors=False, umap=False, leiden=False
        )

        table = clustering_sdata["test_rna"]
        np.testing.assert_allclose(table.layers["normalized"].mean(axis=0), 0, atol=1e-6)
        np.testing.assert_array_equal(table.X, x_before)
        assert not any("X_pca" in t.obsm for t in clustering_sdata.tables.values())


class TestImportClusters:
    """`ClusterExprScanpy.import_clusters` joins a CSV of clusters onto a table's `obs`."""

    def test_joins_by_name_when_listed_and_nan_otherwise(self, expression_sdata, tmp_path):
        """Listed cells join by name read as text, past the row numbers; the rest get NaN."""
        table = expression_sdata["test_rna"]
        table.obs_names = [str(i) for i in range(60)]
        clusters = pd.DataFrame({"index": table.obs_names[:30], "cluster": np.arange(30) % 3})
        path = tmp_path / "clusters.csv"
        clusters.to_csv(path)

        ClusterExprScanpy(expression_sdata).import_clusters("test_rna", path)

        expected = [*(np.arange(30) % 3), *[np.nan] * 30]
        np.testing.assert_array_equal(table.obs["cluster"], expected)
        assert "Unnamed: 0" not in table.obs

    def test_raises_when_cluster_column_already_in_obs(self, expression_sdata, tmp_path):
        """A CSV column already in `obs` raises."""
        table = expression_sdata["test_rna"]
        clusters = pd.DataFrame({"index": table.obs_names, "total_counts": np.zeros(60)})
        path = tmp_path / "clusters.csv"
        clusters.to_csv(path, index=False)

        with pytest.raises(ValueError, match="overlap"):
            ClusterExprScanpy(expression_sdata).import_clusters("test_rna", path)


class TestClusterWrappers:
    """The module wrappers route their step defaults to `ClusterExprScanpy.cluster_leiden`."""

    def test_cluster_leiden_forwards_steps_when_tables_given(self, clustering_sdata):
        """`cluster_leiden` forwards step arguments and table selection."""
        ext.cluster_leiden(clustering_sdata, tables="test_rna", leiden=False)

        embedded = [k for k, t in clustering_sdata.tables.items() if "X_umap" in t.obsm]
        assert embedded == ["test_rna"]
        assert "leiden" not in clustering_sdata["test_rna"].obs

    @pytest.mark.parametrize(
        ("wrapper", "expected"),
        [(ext.apply_umap, (True, False)), (ext.apply_leiden, (False, True))],
        ids=["apply-umap", "apply-leiden"],
    )
    def test_runs_only_own_step_when_defaulted(self, clustering_sdata, wrapper, expected):
        """`apply_umap` adds only the embedding and `apply_leiden` only the clusters."""
        ext.cluster_leiden(clustering_sdata, umap=False, leiden=False)

        wrapper(clustering_sdata)

        for table in clustering_sdata.tables.values():
            assert ("X_umap" in table.obsm, "leiden" in table.obs) == expected
            assert table.X.min() >= 0


class TestRankGenesGroups:
    """`rank_genes_groups` and its wrapper rank genes per leiden group and build the tree."""

    @pytest.fixture(autouse=True)
    def setup(self, clustering_sdata):
        """Label every table's cells with their planted group as `obs["leiden"]`."""
        # pylint: disable=attribute-defined-outside-init
        planted = np.repeat(["0", "1", "2"], 20)
        for table in clustering_sdata.tables.values():
            table.obs["leiden"] = pd.Categorical(np.tile(planted, table.n_obs // 60))
        self.sdata = clustering_sdata

    def test_ranks_markers_and_builds_dendrogram_when_defaulted(self):
        """Bare defaults rank each group's planted markers first and build the dendrogram."""
        RankAndDendrogramScanpy(self.sdata).rank_genes_groups()

        for table in self.sdata.tables.values():
            assert "dendrogram_leiden" in table.uns
            top = table.uns["rank_genes_groups"]["names"][0]
            assert [int(top[group][4:]) // 5 for group in "012"] == [0, 1, 2]

    @pytest.mark.parametrize(
        ("project", "samples", "expected"),
        [(True, False, ["merged_rna"]), (False, True, ["dummy", "test_rna"])],
        ids=["project", "samples"],
    )
    def test_only_scoped_tables_ranked_when_dendrogram_off(self, project, samples, expected):
        """The scope flags choose the tables ranked, and `False` skips the dendrogram."""
        RankAndDendrogramScanpy(self.sdata).rank_genes_groups(
            on_project=project, on_samples=samples, rank_genes_groups=True, dendrogram=False
        )

        tables = self.sdata.tables
        assert sorted(k for k, t in tables.items() if "rank_genes_groups" in t.uns) == expected
        assert not any("dendrogram_leiden" in t.uns for t in tables.values())

    def test_wrapper_runs_both_steps_and_forwards_mapping_when_given(self):
        """`rank_groups_and_get_dendrogram` runs both steps and forwards a step mapping."""
        ext.rank_groups_and_get_dendrogram(self.sdata, dendrogram={"use_rep": "X"})

        for table in self.sdata.tables.values():
            assert "rank_genes_groups" in table.uns
            assert table.uns["dendrogram_leiden"]["use_rep"] == "X"
