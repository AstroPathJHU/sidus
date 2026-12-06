"""Tests for the HoloViews heatmaps in `sidus.plotting._hvplots.viz_metric_heatmaps`."""

import holoviews as hv
import panel as pn
import pytest

from sidus.plotting import ensure_backend
from sidus.plotting._hvplots import CompositeHeatmap, HeatmapBase, PCAHeatmap


@pytest.fixture(autouse=True)
def setup():
    """Load the bokeh plotting backend."""
    ensure_backend()


class TestHeatmapBase:
    """Tests for `viz_metric_heatmaps.HeatmapBase`."""

    def test_defaults_take_top_vars_and_all_obs_when_table_is_small(self, sdata_heatmap):
        """Sizes clamp to the table; top vars come in ascending mean, obs in random order."""
        plot = HeatmapBase(sdata_heatmap)
        # pylint: disable=protected-access
        var_indices = plot._select_var_indices()
        obs_indices = plot._select_obs_indices()

        assert (plot.n_var, plot.n_obs) == (6, 12)
        assert var_indices == ["CD3E", "CD8A", "MS4A1", "CD19", "EPCAM", "KRT8"]
        assert sorted(obs_indices) == sorted(sdata_heatmap["test_rna"].obs_names)

    @pytest.mark.parametrize(
        ("var_column", "expected"),
        [
            (None, ["CD8A", "CD19", "KRT8", "MS4A1", "EPCAM", "CD3E"]),
            ("gene_ids", ["ENSG2", "ENSG4", "ENSG6", "ENSG3", "ENSG5", "ENSG1"]),
        ],
        ids=["var-names", "var-column"],
    )
    def test_rank_var_by_orders_vars_when_set(self, sdata_heatmap, var_column, expected):
        """``rank_var_by`` orders vars by the column, descending, named by ``var_column``."""
        plot = HeatmapBase(sdata_heatmap, rank_var_by="mean_counts", var_column=var_column)

        assert plot._select_var_indices() == expected  # pylint: disable=protected-access

    def test_rank_obs_by_orders_obs_when_set(self, sdata_heatmap):
        """``rank_obs_by`` keeps the ``n_obs`` highest observations, descending."""
        plot = HeatmapBase(sdata_heatmap, rank_obs_by="total_counts", n_obs=4)

        obs_indices = plot._select_obs_indices()  # pylint: disable=protected-access

        assert obs_indices == ["obs2", "obs6", "obs9", "obs11"]

    @pytest.mark.parametrize(
        ("uselog", "expected"), [(False, 15.0), (True, 2.772589)], ids=["linear", "log1p"]
    )
    def test_render_spans_shown_data_when_obs_are_few(self, sdata_heatmap, uselog, expected):
        """The color range runs from the 1st to the 99th percentile of every cell shown."""
        plot = HeatmapBase(
            sdata_heatmap, rank_obs_by="total_counts", n_obs=3, uselog=uselog, dynamic=False
        )

        hmap = plot.render_output()

        assert list(hmap.dimension_values(0, expanded=False)) == ["obs2", "obs6", "obs9"]
        assert hmap.vdims[0].range == pytest.approx((0.0, expected))

    def test_render_swaps_axes_when_inverted(self, sdata_heatmap):
        """``invert_axes`` puts vars on x and obs on y, and moves the axes with them."""
        plot = HeatmapBase(
            sdata_heatmap, rank_obs_by="total_counts", n_obs=2, invert_axes=True
        )

        hmap = plot.render_graph()

        assert list(hmap.dimension_values(1, expanded=False)) == ["obs2", "obs6"]
        assert (plot.plot_options["xaxis"], plot.plot_options["yaxis"]) == ("bottom", "bare")

    def test_render_output_lays_out_tables_when_several_named(self, sdata_heatmap):
        """Several tables render one heatmap each in a layout."""
        plot = HeatmapBase(sdata_heatmap, table_name=["test_rna", "dummy"])

        assert len(plot.render_output()) == 2


class TestCompositeHeatmap:
    """Tests for `viz_metric_heatmaps.CompositeHeatmap`."""

    @pytest.mark.parametrize(
        ("groupby_groups", "var_groups", "expected_var"),
        [
            (
                None,
                None,
                {"A": ["CD3E", "CD8A"], "B": ["MS4A1", "CD19"], "C": ["EPCAM", "KRT8"]},
            ),
            (
                ["A", "C"],
                None,
                {"A": ["KRT8", "CD3E", "CD8A"], "C": ["CD19", "EPCAM", "KRT8"]},
            ),
            (["A", "C"], ["B"], {"B": ["CD3E", "CD8A", "EPCAM", "KRT8", "MS4A1", "CD19"]}),
        ],
        ids=["all-groups", "group-subset", "var-group-subset"],
    )
    def test_groupby_takes_top_vars_per_group_when_set(
        self, sdata_heatmap, groupby_groups, var_groups, expected_var
    ):
        """Each var group takes its top vars; obs are sampled from the selected groups."""
        plot = CompositeHeatmap(
            sdata_heatmap,
            groupby="group",
            groupby_groups=groupby_groups,
            var_groups=var_groups,
        )
        # pylint: disable=protected-access
        obs_indices = plot._select_obs_indices()

        assert plot._select_var_indices() == expected_var
        assert list(obs_indices) == (groupby_groups or ["A", "B", "C"])
        assert all(len(names) == 4 for names in obs_indices.values())

    def test_rank_obs_by_takes_top_obs_per_group_when_grouped(self, sdata_heatmap):
        """``rank_obs_by`` keeps each group's highest observations, descending."""
        plot = CompositeHeatmap(
            sdata_heatmap, groupby="group", rank_obs_by="total_counts", n_obs=6
        )

        obs_indices = plot._select_obs_indices()  # pylint: disable=protected-access

        expected = {"A": ["obs4", "obs7"], "B": ["obs2", "obs11"], "C": ["obs6", "obs9"]}
        assert {group: list(names) for group, names in obs_indices.items()} == expected

    @pytest.mark.parametrize(
        ("var_names", "var_groups", "expected"),
        [
            (["CD3E", "CD19"], None, ["CD3E", "CD19"]),
            (["CD3E", "CD19"], ["T"], {"T": ["CD3E", "CD19"]}),
            (
                [["CD3E"], ["CD19", "MS4A1"]],
                ["T", "B"],
                {"T": ["CD3E"], "B": ["CD19", "MS4A1"]},
            ),
        ],
        ids=["flat", "flat-one-group", "nested"],
    )
    def test_var_names_are_kept_when_given(
        self, sdata_heatmap, var_names, var_groups, expected
    ):
        """``var_names`` are shown as given, keyed by ``var_groups``, and set ``n_var``."""
        plot = CompositeHeatmap(
            sdata_heatmap, groupby="group", var_names=var_names, var_groups=var_groups
        )

        assert plot._select_var_indices() == expected  # pylint: disable=protected-access
        assert plot.n_var == 2 + (var_groups == ["T", "B"])

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"groupby": "group"}, {"A": ["CD3E", "CD8A"], "C": ["EPCAM", "KRT8"]}),
            (
                {"var_groups": ["A", "C"]},
                {"A": ["CD3E", "CD8A", "MS4A1"], "C": ["EPCAM", "KRT8", "CD3E"]},
            ),
        ],
        ids=["grouped", "var-groups"],
    )
    def test_rank_key_takes_ranked_names_when_set(self, sdata_heatmap, kwargs, expected):
        """``rank_key`` takes each group's leading ranked names, an even share of ``n_var``."""
        plot = CompositeHeatmap(sdata_heatmap, rank_key="rank_genes_groups", **kwargs)

        var_indices = plot._select_var_indices()  # pylint: disable=protected-access

        assert {group: list(var_indices[group]) for group in expected} == expected

    def test_dendrogram_key_sets_groups_when_given(self, sdata_heatmap):
        """``dendrogram_key`` sets ``groupby`` and orders obs and var groups by the tree."""
        plot = CompositeHeatmap(sdata_heatmap, dendrogram_key="dendrogram_group")

        assert plot.groupby == "group"
        assert plot.groupby_groups == plot.var_groups == ["B", "A", "C"]

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"var_names": [["CD3E"], ["CD19"]], "var_groups": ["T"]}, "var_groups must be"),
            ({"var_names": [["CD3E"], ["CD19"]]}, "var_groups must be"),
            ({"groupby": "group", "groupby_groups": ["X"]}, "groupby_groups"),
            ({"groupby": "group", "var_groups": ["X"]}, "var_groups"),
            ({"var_groups": ["X"]}, "var_groups provided"),
            ({"rank_var_by": "mean_counts", "var_names": ["CD3E"]}, "rank_var_by cannot"),
            ({"rank_key": "rank_genes_groups", "var_groups": ["X"]}, "var_groups"),
            ({"rank_key": "rank_genes_groups", "var_names": ["CD3E"]}, "rank_key cannot"),
            ({"dendrogram_key": "missing"}, "not found in adata.uns"),
            ({"dendrogram_key": "dendrogram_group", "groupby": "cluster"}, "does not match"),
            ({"dendrogram_key": "dendrogram_group", "var_names": ["CD3E"]}, "dendrogram_key"),
            (
                {"dendrogram_key": "dendrogram_group", "groupby_groups": ["A"]},
                "dendrogram_key",
            ),
        ],
        ids=[
            "nested-names-short-groups",
            "nested-names-no-groups",
            "unknown-groupby-group",
            "unknown-var-group",
            "var-groups-alone",
            "rank-var-by-with-names",
            "rank-key-unknown-group",
            "rank-key-with-names",
            "dendrogram-missing",
            "dendrogram-other-groupby",
            "dendrogram-with-names",
            "dendrogram-with-groups",
        ],
    )
    def test_init_raises_when_options_conflict(self, sdata_heatmap, kwargs, match):
        """Conflicting or unknown grouping options raise on construction."""
        with pytest.raises(ValueError, match=match):
            CompositeHeatmap(sdata_heatmap, **kwargs)

    def test_render_raises_when_var_names_unknown(self, sdata_heatmap):
        """Var names absent from the table raise when the heatmap renders."""
        with pytest.raises(KeyError, match="Values"):
            CompositeHeatmap(sdata_heatmap, var_names=["a", "b"]).render_graph()

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, hv.HeatMap),
            ({"groupby": "group", "invert_axes": True}, hv.Overlay),
            ({"groupby": "group", "var_column": "gene_ids"}, hv.Overlay),
            ({"var_names": [["CD3E"], ["CD19"]], "var_groups": ["T", "B"]}, hv.Overlay),
            ({"rank_key": "rank_genes_groups"}, hv.Overlay),
            ({"dendrogram_key": "dendrogram_group"}, pn.GridSpec),
            ({"dendrogram_key": "dendrogram_group", "invert_axes": True}, pn.GridSpec),
        ],
        ids=[
            "plain",
            "grouped-inverted",
            "grouped-var-column",
            "var-groups-only",
            "rank-key-only",
            "dendrogram",
            "dendrogram-inverted",
        ],
    )
    def test_render_output_follows_grouping_when_static(self, sdata_heatmap, kwargs, expected):
        """Groups add segments and labels to the heatmap, and a dendrogram adds a grid."""
        plot = CompositeHeatmap(sdata_heatmap, dynamic=False, **kwargs)

        assert isinstance(plot.render_output(), expected)

    def test_render_keeps_obs_column_when_groupby_is_numeric(self, sdata_heatmap):
        """Rendering leaves a numeric ``groupby`` column as it was and renders again."""
        plot = CompositeHeatmap(sdata_heatmap, groupby="cluster", dynamic=False)
        plot.render_output()

        assert isinstance(plot.render_output(), hv.Overlay)
        assert sdata_heatmap["test_rna"].obs["cluster"].dtype == "int64"

    def test_group_changes_resize_selection_when_rendered_dynamic(self, sdata_heatmap):
        """After a dynamic render, group changes resample obs and redistribute ``n_var``."""
        plot = CompositeHeatmap(sdata_heatmap, groupby="group", n_obs=6)
        plot.render_output()
        plot.groupby_groups = ["A", "C"]
        plot.var_groups = ["A", "B", "C", "B"]
        # pylint: disable=protected-access
        obs_indices = plot._select_obs_indices()

        assert (plot.param.n_obs.step, plot.param.n_var.step) == (2, 4)
        assert (plot.n_obs, plot.n_var) == (6, 4)
        assert {group: len(names) for group, names in obs_indices.items()} == {"A": 3, "C": 3}
        assert plot._nrenders == 2

    @pytest.mark.xfail(
        strict=True, reason="a groupby change keeps the old groupby_groups and var_groups"
    )
    def test_groupby_change_selects_new_groups_when_rendered_dynamic(self, sdata_heatmap):
        """After a dynamic render, choosing a ``groupby`` selects all of its groups."""
        plot = CompositeHeatmap(sdata_heatmap)
        plot.render_output()
        plot.groupby = "group"

        assert plot.groupby_groups == plot.var_groups == ["A", "B", "C"]
        assert isinstance(plot.render_graph(), hv.Overlay)

    def test_var_column_change_keeps_group_labels_when_rendered_dynamic(self, sdata_heatmap):
        """After a dynamic render, a ``var_column`` change keeps var segments labelled by group."""
        plot = CompositeHeatmap(sdata_heatmap, groupby="group")
        plot.render_output()
        plot.var_column = "gene_ids"
        # pylint: disable=protected-access
        expected = {"A": ["ENSG1", "ENSG2"], "B": ["ENSG3", "ENSG4"], "C": ["ENSG5", "ENSG6"]}

        assert plot._groupby_label("var") == "group"
        assert plot._select_var_indices() == expected


class TestPCAHeatmap:
    """Tests for `viz_metric_heatmaps.PCAHeatmap`."""

    def test_dimension_defaults_to_first_when_not_given(self, sdata_heatmap):
        """Without ``dimension`` the first component is shown, bounded by the loadings."""
        plot = PCAHeatmap(sdata_heatmap)

        assert (plot.dimension, plot.param.dimension.bounds) == (0, (0, 1))

    @pytest.mark.parametrize(
        ("dimension", "expected_var", "expected_obs"),
        [
            (0, ["EPCAM", "MS4A1", "CD19", "CD8A"], ["obs12", "obs11", "obs2", "obs1"]),
            (1, ["CD19", "CD3E", "KRT8", "MS4A1"], ["obs12", "obs11", "obs2", "obs1"]),
        ],
        ids=["first", "second"],
    )
    def test_render_shows_extreme_loadings_when_dimension_set(
        self, sdata_heatmap, dimension, expected_var, expected_obs
    ):
        """Vars and obs show the lowest then highest ``n_var`` and ``n_obs`` of the component."""
        plot = PCAHeatmap(sdata_heatmap, dimension=dimension, n_var=2, n_obs=2, dynamic=False)

        hmap = plot.render_output()

        assert list(hmap.dimension_values(1, expanded=False)) == expected_var
        assert list(hmap.dimension_values(0, expanded=False)) == expected_obs

    def test_dimension_change_rerenders_when_rendered_dynamic(self, sdata_heatmap):
        """After a dynamic render, a ``dimension`` change renders that component."""
        plot = PCAHeatmap(sdata_heatmap, n_var=2, n_obs=2)
        plot.render_output()
        plot.dimension = 1

        hmap = plot.render_graph()

        assert list(hmap.dimension_values(1, expanded=False)) == [
            "CD19",
            "CD3E",
            "KRT8",
            "MS4A1",
        ]
        assert plot._nrenders == 1  # pylint: disable=protected-access

    def test_render_output_lays_out_dimensions_when_several_given(self, sdata_heatmap):
        """Several dimensions render one heatmap each in a layout."""
        plot = PCAHeatmap(sdata_heatmap, dimension=[0, 1], n_var=2, n_obs=2)

        assert len(plot.render_output()) == 2

    def test_init_raises_when_table_has_no_loadings(self, sdata_heatmap):
        """A table without ``varm["PCs"]`` cannot be shown."""
        del sdata_heatmap["test_rna"].varm["PCs"]

        with pytest.raises(ValueError, match="does not have 'PCs'"):
            PCAHeatmap(sdata_heatmap)
