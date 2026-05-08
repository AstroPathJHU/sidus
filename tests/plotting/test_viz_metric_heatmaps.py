# pylint: disable=protected-access
"""
tests for plotting heatmaps in sidus
"""

import numpy as np
import pytest

from sidus import plotting as pl

from .._helpers_tests import preprocessed_sample


def check_indices_list(
    indices, n_vals, expected_length, expected_subset=None, expected_start=None
):
    """
    Check that the indices list has the expected properties.
    """
    assert isinstance(indices, list)
    assert len(indices) == expected_length
    assert n_vals == expected_length
    if expected_subset is not None:
        assert set(indices).issubset(set(expected_subset))
    if expected_start is not None:
        assert indices[: len(expected_start)] == expected_start


def check_indices_dict(indices, n_vals, expected_length, expected_categories):
    """
    Check that the indices dictionary has the expected properties.
    """
    assert isinstance(indices, dict)
    assert len(indices) == len(expected_categories)
    assert set(indices.keys()) == set(expected_categories)
    assert sum(len(v) for v in indices.values()) == expected_length
    assert n_vals == expected_length


class TestVizMetricHeatmaps:
    """Tests for `pl.viz_metric_heatmaps` heatmap helpers."""

    def test_heatmap_class_init_base(self, sampleid_pt15, datafiles):
        """HeatmapBase selects var/obs indices with default parameters."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        sample_name = f"{sampleid_pt15}_rna"
        #
        hpl = pl.viz_metric_heatmaps.HeatmapBase(sample)
        var_indices = hpl._select_var_indices()
        check_indices_list(
            var_indices,
            n_vals=hpl.n_var,
            expected_length=50,
            expected_subset=sample[sample_name].var.index,
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_list(
            obs_indices,
            n_vals=hpl.n_obs,
            expected_length=500,
            expected_subset=sample[sample_name].obs.index,
        )

    def test_heatmap_class_init_groupby(self, sampleid_pt15, datafiles):
        """CompositeHeatmap supports groupby selection."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        sample_name = f"{sampleid_pt15}_rna"
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(sample, groupby="cat_1")
        #
        cats = sample[sample_name].obs["cat_1"].unique()
        var_indices = hpl._select_var_indices()
        check_indices_dict(var_indices, hpl.n_var, 48, cats)
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(obs_indices, hpl.n_obs, 500, cats)

    def test_heatmap_class_init_groupby_groups(self, sampleid_pt15, datafiles):
        """CompositeHeatmap supports groupby_groups filtering."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample,
            groupby="cat_1",
            groupby_groups=["Cat", "Dog"],
        )
        var_indices = hpl._select_var_indices()
        check_indices_dict(var_indices, hpl.n_var, 50, ["Cat", "Dog"])
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(obs_indices, hpl.n_obs, 500, ["Cat", "Dog"])

    def test_heatmap_class_init_groupby_var_names(
        self, sampleid_pt15, datafiles
    ):
        """var_names list is preserved at the start of indices."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        sample_name = f"{sampleid_pt15}_rna"
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample,
            var_names=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            groupby="cat_1",
        )
        var_indices = hpl._select_var_indices()
        check_indices_list(
            var_indices,
            hpl.n_var,
            5,
            expected_start=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices,
            hpl.n_obs,
            500,
            sample[sample_name].obs["cat_1"].unique(),
        )

    def test_heatmap_class_init_groupby_var_names_group(
        self, sampleid_pt15, datafiles
    ):
        """var_names + groupby works with default groups."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        sample_name = f"{sampleid_pt15}_rna"
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample,
            var_names=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            groupby="cat_1",
        )
        var_indices = hpl._select_var_indices()
        check_indices_list(
            var_indices,
            hpl.n_var,
            5,
            expected_start=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices,
            hpl.n_obs,
            500,
            sample[sample_name].obs["cat_1"].unique(),
        )

    def test_heatmap_class_init_groupby_var_names_groups(
        self, sampleid_pt15, datafiles
    ):
        """var_names groups are supported with var_groups labels."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        sample_name = f"{sampleid_pt15}_rna"
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample,
            var_names=[
                ["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
                ["CD3E", "CD3D", "CD3G", "CD4", "CD8A"],
            ],
            var_groups=["B cells", "T cells"],
            groupby="cat_1",
        )
        var_indices = hpl._select_var_indices()
        check_indices_dict(var_indices, hpl.n_var, 10, ["B cells", "T cells"])
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices,
            hpl.n_obs,
            500,
            sample[sample_name].obs["cat_1"].unique(),
        )

    def test_heatmap_class_init_groupby_groups_var_groups(
        self, sampleid_pt15, datafiles
    ):
        """groupby_groups and var_groups can be combined."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample,
            groupby="cat_1",
            groupby_groups=["Cat", "Dog"],
            var_groups=["Cat", "Dog", "Hamster"],
        )
        var_indices = hpl._select_var_indices()
        check_indices_dict(
            var_indices,
            hpl.n_var,
            48,
            ["Cat", "Dog", "Hamster"],
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(obs_indices, hpl.n_obs, 500, ["Cat", "Dog"])

    def test_heatmap_class_init_groupby_var_names_var_group(
        self, sampleid_pt15, datafiles
    ):
        """Single var group label is supported for a flat var_names list."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        sample_name = f"{sampleid_pt15}_rna"
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample,
            var_names=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            var_groups=["B cells"],
            groupby="cat_1",
        )
        var_indices = hpl._select_var_indices()
        check_indices_dict(var_indices, hpl.n_var, 5, ["B cells"])
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices,
            hpl.n_obs,
            500,
            sample[sample_name].obs["cat_1"].unique(),
        )

    def test_heatmap_class_init_var_names_errors(
        self, sampleid_pt15, datafiles
    ):
        """Invalid var_names/var_groups combinations raise expected errors."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        with pytest.raises(ValueError, match=r"var_groups must be provided*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                var_names=[
                    ["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
                    ["CD3E", "CD3D", "CD3G", "CD4", "CD8A"],
                ],
                var_groups=["T cells"],
            )
        #
        with pytest.raises(ValueError, match=r"var_groups must be provided*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                var_names=[
                    ["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
                    ["CD3E", "CD3D", "CD3G", "CD4", "CD8A"],
                ],
            )
        #
        with pytest.raises(KeyError, match=r"Values*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                var_names=["a", "b"],
            ).render_graph()

    def test_heatmap_class_init_groupby_var_groups_errors(
        self, sampleid_pt15, datafiles
    ):
        """
        Test heatmap initialization errors for groupby_groups and var_groups.
        """
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        with pytest.raises(ValueError, match=r"groupby_groups*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample, groupby="cat_1", groupby_groups=["Tcells", "Bcells"]
            )
        with pytest.raises(ValueError, match=r"var_groups*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample, groupby="cat_1", var_groups=["Tcells", "Bcells"]
            )
        with pytest.raises(ValueError, match=r"var_groups provided*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample, var_groups=["IGKC", "IGHG4"]
            )


class TestVizMetricHeatmapsRanked:
    """Tests for `pl.viz_metric_heatmaps` heatmap helpers."""

    def test_heatmap_class_init_rank_var_by(self, sampleid_pt15, datafiles):
        """Test heatmap class initialization with rank_var_by parameter."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, rank_var_by="total_counts"
        )
        var_indices = hpl._select_var_indices()
        check_indices_list(
            var_indices,
            n_vals=hpl.n_var,
            expected_length=50,
            expected_start=["IGKC", "IGHG4", "IGHG3", "IGHG1", "FTL"],
        )

    def test_heatmap_class_init_rank_var_by_var_column(
        self, sampleid_pt15, datafiles
    ):
        """
        Test heatmap class initialization with rank_var_by and var_column.
        """
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, rank_var_by="total_counts", var_column="gene_ids"
        )
        var_indices = hpl._select_var_indices()
        check_indices_list(
            var_indices,
            n_vals=hpl.n_var,
            expected_length=50,
            expected_start=[
                "ENSG00000211592",
                "ENSG00000211892",
                "ENSG00000211897",
                "ENSG00000211896",
                "ENSG00000087086",
            ],
        )

    def test_heatmap_class_init_rank_var_by_groupby(
        self, sampleid_pt15, datafiles
    ):
        """Test heatmap class initialization with rank_var_by parameter."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        #
        sample_name = f"{sampleid_pt15}_rna"
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, rank_var_by="total_counts", groupby="cat_1"
        )
        var_indices = hpl._select_var_indices()
        check_indices_list(
            var_indices,
            n_vals=hpl.n_var,
            expected_length=50,
            expected_start=["IGKC", "IGHG4", "IGHG3", "IGHG1", "FTL"],
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices,
            hpl.n_obs,
            500,
            sample[sample_name].obs["cat_1"].unique(),
        )

    def test_heatmap_class_init_rank_var_by_errors(
        self, sampleid_pt15, datafiles
    ):
        """
        Test heatmap class initialization errors with rank_var_by parameter.
        """
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        with pytest.raises(ValueError, match=r"when rank_var_by is provided*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                rank_var_by="total_counts",
                var_names=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            )
        with pytest.raises(ValueError, match=r"when rank_var_by is provided*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                rank_var_by="total_counts",
                var_groups=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            )

    def test_heatmap_class_init_rank_key(self, sampleid_pt15, datafiles):
        """Test heatmap class initialization with rank_key parameter."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True, rank_groups=True
        )
        #
        sample_name = f"{sampleid_pt15}_rna"
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, rank_key="rank_genes_groups", groupby="cat_1"
        )
        var_indices = hpl._select_var_indices()
        cats = sample[sample_name].obs["leiden"].unique()
        check_indices_dict(
            var_indices, hpl.n_var, len(cats) * np.floor(50 / len(cats)), cats
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices,
            hpl.n_obs,
            500,
            sample[sample_name].obs["cat_1"].unique(),
        )
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, rank_key="rank_genes_groups", var_groups=["0", "1", "2"]
        )
        var_indices = hpl._select_var_indices()
        check_indices_dict(var_indices, hpl.n_var, 48, ["0", "1", "2"])
        #
        with pytest.raises(ValueError, match=r"var_groups *"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                rank_key="rank_genes_groups",
                var_groups=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            )
        with pytest.raises(ValueError, match=r"when rank_key is provided*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                rank_key="rank_genes_groups",
                var_names=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            )
        with pytest.raises(ValueError, match=r"when rank_key is provided*"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                rank_key="rank_genes_groups",
                rank_var_by="total_counts",
            )

    def test_heatmap_class_init_dendrogram_key(self, sampleid_pt15, datafiles):
        """Test heatmap class initialization with dendrogram_key parameter."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True, rank_groups=True
        )
        #
        sample_name = f"{sampleid_pt15}_rna"
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, dendrogram_key="dendrogram_leiden"
        )
        var_indices = hpl._select_var_indices()
        cats = sample[sample_name].obs["leiden"].unique()
        check_indices_dict(
            var_indices, hpl.n_var, len(cats) * np.floor(50 / len(cats)), cats
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices, hpl.n_obs, len(cats) * np.floor(500 / len(cats)), cats
        )
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample,
            dendrogram_key="dendrogram_leiden",
            rank_key="rank_genes_groups",
        )
        var_indices = hpl._select_var_indices()
        check_indices_dict(
            var_indices, hpl.n_var, len(cats) * np.floor(50 / len(cats)), cats
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices, hpl.n_obs, len(cats) * np.floor(500 / len(cats)), cats
        )
        #
        with pytest.raises(ValueError, match=r"dendrogram_key *"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                dendrogram_key="dendrogram_leiden",
                groupby="cat_1",
            )
        with pytest.raises(ValueError, match=r"dendrogram_key *"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                dendrogram_key="dendrogram_leiden",
                groupby_groups=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            )
        with pytest.raises(ValueError, match=r"dendrogram_key *"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                dendrogram_key="dendrogram_leiden",
                var_groups=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            )
        with pytest.raises(ValueError, match=r"dendrogram_key *"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                dendrogram_key="dendrogram_leiden",
                var_names=["IGKC", "IGHG4", "IGHG3", "FTL", "IGHG1"],
            )
        with pytest.raises(ValueError, match=r"dendrogram_key *"):
            pl.viz_metric_heatmaps.CompositeHeatmap(
                sample,
                dendrogram_key="dendrogram_leiden",
                rank_var_by="total_counts",
            )

    def test_heatmap_class_init_rank_obs_by(self, sampleid_pt15, datafiles):
        """Test heatmap class initialization with rank_obs_by parameter."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, rank_obs_by="total_counts"
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_list(
            obs_indices,
            n_vals=hpl.n_obs,
            expected_length=500,
            expected_start=[
                "TGCCTAAATTTAATAG-1",
                "CCACGAATTTAACCTC-1",
                "GATAGGTGTCCCGGGC-1",
                "TTGGTTCGCTCAAAGG-1",
                "ACCACCAATGTAACAA-1",
            ],
        )

    def test_heatmap_class_init_rank_obs_by_groupby(
        self, sampleid_pt15, datafiles
    ):
        """
        Test heatmap class initialization with rank_obs_by and groupby.
        """
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        sample_name = f"{sampleid_pt15}_rna"
        #
        hpl = pl.viz_metric_heatmaps.CompositeHeatmap(
            sample, groupby="cat_1", rank_obs_by="total_counts"
        )
        #
        obs_indices = hpl._select_obs_indices()
        check_indices_dict(
            obs_indices,
            hpl.n_obs,
            500,
            sample[sample_name].obs["cat_1"].unique(),
        )
