"""Tests for the leiden clustering and group ranking pipelines."""

import numpy as np
import pandas as pd
import pytest

from sidus import externals as ext
from sidus.externals.cluster_expression import ClusterExprScanpy, RankAndDendrogramScanpy


class TestClusterLeiden:
    """`ClusterExprScanpy.cluster_leiden` runs the steps each step argument selects."""

    @pytest.fixture(autouse=True)
    def setup(self, expression_sdata):
        """Filter, normalize, and select highly variable genes on every table."""
        # pylint: disable=attribute-defined-outside-init
        ext.preprocess(expression_sdata, filter_cells_kwargs={"min_counts": 1})
        ext.basic_scanpy(expression_sdata, find_hvg={"n_top_genes": 10})
        self.sdata = expression_sdata

    def test_defaults_run_pca_to_leiden_without_scale(self):
        """Bare defaults leave `X` unscaled and recover the planted groups in sample tables."""
        ClusterExprScanpy(self.sdata).cluster_leiden()

        planted = np.repeat([0, 1, 2], [20, 20, 19])
        for table in self.sdata.tables.values():
            assert {"X_pca", "X_umap"} <= set(table.obsm)
            assert "connectivities" in table.obsp
            assert "leiden" in table.uns
            assert table.X.min() >= 0
        for name in ("test_rna", "dummy"):
            leiden = self.sdata[name].obs["leiden"]
            assert len(set(zip(planted, leiden, strict=True))) == leiden.nunique() == 3

    @pytest.mark.parametrize(
        ("pca", "n_comps"), [(True, 9), ({"n_comps": 5}, 5)], ids=["true", "mapping"]
    )
    def test_step_runs_when_true_or_mapping(self, pca, n_comps):
        """`True` runs PCA over the 10 highly variable genes; a mapping sets its keywords."""
        ClusterExprScanpy(self.sdata).cluster_leiden(
            pca=pca, neighbors=False, umap=False, leiden=False
        )

        assert [t.obsm["X_pca"].shape[1] for t in self.sdata.tables.values()] == [n_comps] * 3

    @pytest.mark.parametrize("pca", [False, {}], ids=["false", "empty-mapping"])
    def test_step_skipped_when_false_or_empty_mapping(self, pca):
        """`False` or an empty mapping skips a step."""
        ClusterExprScanpy(self.sdata).cluster_leiden(
            pca=pca, neighbors=False, umap=False, leiden=False
        )

        assert not any("X_pca" in t.obsm for t in self.sdata.tables.values())

    @pytest.mark.parametrize(
        ("on_project", "on_samples", "expected"),
        [(True, False, ["merged_rna"]), (False, True, ["dummy", "test_rna"])],
        ids=["project", "samples"],
    )
    def test_runs_on_selected_tables_when_scoped(self, on_project, on_samples, expected):
        """`on_project` selects the merged table and `on_samples` the sample tables."""
        steps = {"pca": True, "neighbors": False, "umap": False, "leiden": False}
        ClusterExprScanpy(self.sdata).cluster_leiden(
            on_project=on_project, on_samples=on_samples, **steps
        )

        assert sorted(k for k, t in self.sdata.tables.items() if "X_pca" in t.obsm) == expected

    def test_step_reads_layer_when_layer_name_given(self):
        """A named layer is the one a step reads; `X` is left untouched."""
        x_before = self.sdata["test_rna"].X.copy()

        ClusterExprScanpy(self.sdata, layer_name="normalized").cluster_leiden(
            scale=True, pca=False, neighbors=False, umap=False, leiden=False
        )

        table = self.sdata["test_rna"]
        np.testing.assert_allclose(table.layers["normalized"].mean(axis=0), 0, atol=1e-6)
        np.testing.assert_array_equal(table.X, x_before)


class TestImportClusters:
    """`ClusterExprScanpy.import_clusters` joins a CSV of clusters onto a table's `obs`."""

    @pytest.mark.parametrize("index", [False, True], ids=["index-column", "row-number-column"])
    def test_joins_clusters_when_csv_has_index_column(self, expression_sdata, tmp_path, index):
        """A CSV with an `index` column of observation names joins without `Unnamed: 0`."""
        table = expression_sdata["test_rna"]
        clusters = pd.DataFrame({"index": table.obs_names, "cluster": np.arange(60) % 3})
        path = tmp_path / "clusters.csv"
        clusters.to_csv(path, index=index)

        ClusterExprScanpy(expression_sdata).import_clusters("test_rna", path)

        np.testing.assert_array_equal(table.obs["cluster"], np.arange(60) % 3)
        assert "Unnamed: 0" not in table.obs

    def test_joins_clusters_when_obs_names_look_numeric(self, expression_sdata, tmp_path):
        """Observation names made only of digits join as the text they are."""
        table = expression_sdata["test_rna"]
        table.obs_names = [str(i) for i in range(60)]
        clusters = pd.DataFrame({"index": table.obs_names, "cluster": np.arange(60) % 3})
        path = tmp_path / "clusters.csv"
        clusters.to_csv(path, index=False)

        ClusterExprScanpy(expression_sdata).import_clusters("test_rna", path)

        np.testing.assert_array_equal(table.obs["cluster"], np.arange(60) % 3)

    def test_unlisted_observations_get_nan(self, expression_sdata, tmp_path):
        """Observations the CSV does not list get NaN."""
        table = expression_sdata["test_rna"]
        clusters = pd.DataFrame({"index": table.obs_names[:30], "cluster": np.zeros(30)})
        path = tmp_path / "clusters.csv"
        clusters.to_csv(path, index=False)

        ClusterExprScanpy(expression_sdata).import_clusters("test_rna", path)

        np.testing.assert_array_equal(table.obs["cluster"].isna(), np.arange(60) >= 30)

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

    @pytest.fixture(autouse=True)
    def setup(self, expression_sdata):
        """Filter, normalize, and select highly variable genes on every table."""
        # pylint: disable=attribute-defined-outside-init
        ext.preprocess(expression_sdata, filter_cells_kwargs={"min_counts": 1})
        ext.basic_scanpy(expression_sdata, find_hvg={"n_top_genes": 10})
        self.sdata = expression_sdata

    def test_cluster_leiden_routes_steps_and_tables(self):
        """`cluster_leiden` forwards step arguments and table selection."""
        ext.cluster_leiden(self.sdata, tables="test_rna", leiden=False)

        embedded = [k for k, t in self.sdata.tables.items() if "X_umap" in t.obsm]
        assert embedded == ["test_rna"]
        assert "leiden" not in self.sdata["test_rna"].obs

    def test_apply_umap_runs_only_umap(self):
        """`apply_umap` adds the embedding and runs no other step."""
        ext.cluster_leiden(self.sdata, umap=False, leiden=False)

        ext.apply_umap(self.sdata)

        for table in self.sdata.tables.values():
            assert "X_umap" in table.obsm
            assert "leiden" not in table.obs
            assert table.X.min() >= 0

    def test_apply_leiden_runs_only_leiden(self):
        """`apply_leiden` adds clusters and runs no other step."""
        ext.cluster_leiden(self.sdata, umap=False, leiden=False)

        ext.apply_leiden(self.sdata)

        for table in self.sdata.tables.values():
            assert "leiden" in table.obs
            assert "X_umap" not in table.obsm
            assert table.X.min() >= 0


class TestRankGenesGroups:
    """`RankAndDendrogramScanpy.rank_genes_groups` ranks genes per leiden group."""

    @pytest.fixture(autouse=True)
    def setup(self, expression_sdata):
        """Filter, normalize, select highly variable genes, and cluster every table."""
        # pylint: disable=attribute-defined-outside-init
        ext.preprocess(expression_sdata, filter_cells_kwargs={"min_counts": 1})
        ext.basic_scanpy(expression_sdata, find_hvg={"n_top_genes": 10})
        ext.cluster_leiden(expression_sdata)
        self.sdata = expression_sdata

    def test_defaults_rank_hvg_and_build_dendrogram(self):
        """Bare defaults rank only highly variable genes and build the leiden dendrogram."""
        RankAndDendrogramScanpy(self.sdata).rank_genes_groups()

        for table in self.sdata.tables.values():
            assert {"rank_genes_groups", "dendrogram_leiden"} <= set(table.uns)
            ranked = {name for row in table.uns["rank_genes_groups"]["names"] for name in row}
            assert ranked == set(table.var_names[table.var["highly_variable"]])

    def test_step_skipped_when_false(self):
        """`False` skips a step while the other runs."""
        RankAndDendrogramScanpy(self.sdata).rank_genes_groups(
            rank_genes_groups=True, dendrogram=False
        )

        for table in self.sdata.tables.values():
            assert "rank_genes_groups" in table.uns
            assert "dendrogram_leiden" not in table.uns

    @pytest.mark.parametrize(
        ("on_project", "on_samples", "expected"),
        [(True, False, ["merged_rna"]), (False, True, ["dummy", "test_rna"])],
        ids=["project", "samples"],
    )
    def test_runs_on_selected_tables_when_scoped(self, on_project, on_samples, expected):
        """`on_project` selects the merged table and `on_samples` the sample tables."""
        RankAndDendrogramScanpy(self.sdata).rank_genes_groups(
            on_project=on_project,
            on_samples=on_samples,
            rank_genes_groups=True,
            dendrogram=False,
        )

        ranked = sorted(
            k for k, t in self.sdata.tables.items() if "rank_genes_groups" in t.uns
        )
        assert ranked == expected


@pytest.mark.parametrize("expression_sdata", [True], indirect=True, ids=["csr"])
def test_rank_groups_and_get_dendrogram_runs_both_steps(expression_sdata):
    """`rank_groups_and_get_dendrogram` runs both steps by default and forwards a mapping."""
    ext.preprocess(expression_sdata, filter_cells_kwargs={"min_counts": 1})
    ext.basic_scanpy(expression_sdata, find_hvg={"n_top_genes": 10})
    ext.cluster_leiden(expression_sdata)

    ext.rank_groups_and_get_dendrogram(expression_sdata, dendrogram={"use_rep": "X_pca"})

    for table in expression_sdata.tables.values():
        assert {"rank_genes_groups", "dendrogram_leiden"} <= set(table.uns)
