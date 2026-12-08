"""Tests for the HoloViews heatmaps in `sidus.plotting._hvplots.viz_metric_heatmaps`."""

import holoviews as hv
import panel as pn
import pytest
from bokeh.models import Plot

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

        hmap = plot.render_graph()

        top_vars = ["CD3E", "CD8A", "MS4A1", "CD19", "EPCAM", "KRT8"]
        assert (plot.n_var, plot.n_obs) == (6, 12)
        assert list(hmap.dimension_values(1, expanded=False)) == top_vars
        obs = hmap.dimension_values(0, expanded=False)
        assert sorted(obs) == sorted(sdata_heatmap["test_rna"].obs_names)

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

        assert list(plot.render_graph().dimension_values(1, expanded=False)) == expected

    @pytest.mark.parametrize(
        ("uselog", "top"), [(False, 15.0), (True, 2.772589)], ids=["linear", "log1p"]
    )
    def test_range_is_log_when_uselog_and_linear_otherwise(self, sdata_heatmap, uselog, top):
        """The ``n_obs`` top-ranked obs show, colored over their 1st-99th percentile."""
        plot = HeatmapBase(
            sdata_heatmap, rank_obs_by="total_counts", n_obs=3, uselog=uselog, dynamic=False
        )

        hmap = plot.render_output()

        assert list(hmap.dimension_values(0, expanded=False)) == ["obs2", "obs6", "obs9"]
        assert hmap.vdims[0].range == pytest.approx((0.0, top))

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

        assert [type(hmap) for hmap in plot.render_output()] == [hv.HeatMap, hv.HeatMap]


class TestCompositeHeatmap:
    """Tests for `viz_metric_heatmaps.CompositeHeatmap`."""

    @pytest.mark.parametrize(
        ("kwargs", "var_top", "obs_groups"),
        [
            (
                {},
                {"A": ["CD3E", "CD8A"], "B": ["MS4A1", "CD19"], "C": ["EPCAM", "KRT8"]},
                ["A", "B", "C"],
            ),
            (
                {"groupby_groups": ["A", "C"], "var_groups": ["B"]},
                {"B": ["CD3E", "CD8A", "EPCAM", "KRT8", "MS4A1", "CD19"]},
                ["A", "C"],
            ),
        ],
        ids=["all-groups", "var-group-subset"],
    )
    def test_groupby_takes_top_vars_when_set(self, sdata_heatmap, kwargs, var_top, obs_groups):
        """Each var group takes its top vars; obs are sampled 4 per selected group."""
        plot = CompositeHeatmap(sdata_heatmap, groupby="group", **kwargs)

        obs_indices = plot._select_obs_indices()  # pylint: disable=protected-access

        assert plot._select_var_indices() == var_top  # pylint: disable=protected-access
        assert list(obs_indices) == obs_groups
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
        ("names", "groups", "expected", "n_var"),
        [
            (["CD3E", "CD19"], None, ["CD3E", "CD19"], 2),
            (["CD3E", "CD19"], ["T"], {"T": ["CD3E", "CD19"]}, 2),
            (
                [["CD3E"], ["CD19", "MS4A1"]],
                ["T", "B"],
                {"T": ["CD3E"], "B": ["CD19", "MS4A1"]},
                3,
            ),
        ],
        ids=["flat", "flat-one-group", "nested"],
    )
    def test_var_names_kept_when_given(self, sdata_heatmap, names, groups, expected, n_var):
        """``var_names`` are shown as given, keyed by ``var_groups``, and set ``n_var``."""
        plot = CompositeHeatmap(
            sdata_heatmap, groupby="group", var_names=names, var_groups=groups
        )

        assert plot._select_var_indices() == expected  # pylint: disable=protected-access
        assert plot.n_var == n_var

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"groupby": "group"},
                {"A": ["CD3E", "CD8A"], "B": ["MS4A1", "CD19"], "C": ["EPCAM", "KRT8"]},
            ),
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

        assert {group: list(names) for group, names in var_indices.items()} == expected

    def test_dendrogram_key_sets_groups_when_given(self, sdata_heatmap):
        """``dendrogram_key`` sets ``groupby``, orders groups by the tree, and adds a grid."""
        plot = CompositeHeatmap(
            sdata_heatmap, dendrogram_key="dendrogram_group", dynamic=False
        )

        assert plot.groupby == "group"
        assert plot.groupby_groups == plot.var_groups == ["B", "A", "C"]
        assert isinstance(plot.render_output(), pn.GridSpec)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"var_names": [["CD3E"], ["CD19"]], "var_groups": ["T"]}, "var_groups must be"),
            ({"groupby": "group", "groupby_groups": ["X"]}, "groupby_groups '"),
            ({"groupby": "group", "var_groups": ["X"]}, "var_groups .* unique values"),
            ({"var_groups": ["X"]}, "var_groups provided"),
            ({"rank_var_by": "mean_counts", "var_names": ["CD3E"]}, "rank_var_by cannot"),
            ({"rank_key": "rank_genes_groups", "var_groups": ["X"]}, "keys in rank_key"),
            ({"rank_key": "rank_genes_groups", "var_names": ["CD3E"]}, "rank_key cannot"),
            ({"dendrogram_key": "missing"}, "not found in adata.uns"),
            ({"dendrogram_key": "dendrogram_group", "groupby": "cluster"}, "does not match"),
            (
                {"dendrogram_key": "dendrogram_group", "var_names": ["CD3E"]},
                "dendrogram_key cannot",
            ),
        ],
        ids=[
            "nested-names-short-groups",
            "unknown-groupby-group",
            "unknown-var-group",
            "var-groups-alone",
            "rank-var-by-with-names",
            "rank-key-unknown-group",
            "rank-key-with-names",
            "dendrogram-missing",
            "dendrogram-other-groupby",
            "dendrogram-with-names",
        ],
    )
    def test_init_raises_when_options_conflict(self, sdata_heatmap, kwargs, match):
        """Conflicting or unknown grouping options raise on construction."""
        with pytest.raises(ValueError, match=match):
            CompositeHeatmap(sdata_heatmap, **kwargs)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, hv.HeatMap),
            ({"groupby": "group", "invert_axes": True}, hv.Overlay),
            ({"var_names": [["CD3E"], ["CD19"]], "var_groups": ["T", "B"]}, hv.Overlay),
            ({"rank_key": "rank_genes_groups"}, hv.Overlay),
            ({"dendrogram_key": "dendrogram_group", "invert_axes": True}, pn.GridSpec),
        ],
        ids=["plain", "grouped-inverted", "var-groups", "rank-key", "dendrogram-inverted"],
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
        obs_indices = plot._select_obs_indices()  # pylint: disable=protected-access

        assert (plot.param.n_obs.step, plot.param.n_var.step) == (2, 4)
        assert (plot.n_obs, plot.n_var) == (6, 4)
        assert {group: len(names) for group, names in obs_indices.items()} == {"A": 3, "C": 3}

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
        """A dynamic ``var_column`` change keeps var segments labelled by the groupby."""
        plot = CompositeHeatmap(sdata_heatmap, groupby="group")
        plot.render_output()
        plot.var_column = "gene_ids"
        expected = {"A": ["ENSG1", "ENSG2"], "B": ["ENSG3", "ENSG4"], "C": ["ENSG5", "ENSG6"]}

        assert plot._groupby_label("var") == "group"  # pylint: disable=protected-access
        assert plot._select_var_indices() == expected  # pylint: disable=protected-access


class TestPCAHeatmap:
    """Tests for `viz_metric_heatmaps.PCAHeatmap`."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, ["EPCAM", "MS4A1", "CD19", "CD8A"]),
            ({"dimension": 1}, ["CD19", "CD3E", "KRT8", "MS4A1"]),
        ],
        ids=["default-first", "second"],
    )
    def test_shows_extremes_of_dimension_when_rendered(self, sdata_heatmap, kwargs, expected):
        """The chosen component, first by default, shows its lowest then highest loadings."""
        plot = PCAHeatmap(sdata_heatmap, n_var=2, n_obs=2, dynamic=False, **kwargs)

        hmap = plot.render_output()

        extreme_obs = ["obs12", "obs11", "obs2", "obs1"]
        assert plot.param.dimension.bounds == (0, 1)
        assert list(hmap.dimension_values(1, expanded=False)) == expected
        assert list(hmap.dimension_values(0, expanded=False)) == extreme_obs

    def test_dimension_change_redraws_figure_when_rendered_dynamic(self, sdata_heatmap):
        """After a dynamic render, a ``dimension`` change redraws the figure's component."""
        plot = PCAHeatmap(sdata_heatmap, n_var=2, n_obs=2)
        root = plot.render_output().get_root()
        plot.dimension = 1
        (figure,) = root.select({"type": Plot})

        assert list(figure.y_range.factors) == ["CD19", "CD3E", "KRT8", "MS4A1"]

    def test_render_output_lays_out_dimensions_when_several_given(self, sdata_heatmap):
        """Several dimensions render one heatmap each, each showing its own component."""
        layout = PCAHeatmap(sdata_heatmap, dimension=[0, 1], n_var=2, n_obs=2).render_output()
        shown = [list(hmap.dimension_values(1, expanded=False)) for hmap in layout]

        assert shown == [["EPCAM", "MS4A1", "CD19", "CD8A"], ["CD19", "CD3E", "KRT8", "MS4A1"]]

    def test_init_raises_when_table_has_no_loadings(self, sdata_heatmap):
        """A table without ``varm["PCs"]`` cannot be shown."""
        del sdata_heatmap["test_rna"].varm["PCs"]

        with pytest.raises(ValueError, match="does not have 'PCs'"):
            PCAHeatmap(sdata_heatmap)
