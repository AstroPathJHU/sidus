"""Tests for the HoloViews plotting base classes."""

import holoviews as hv
import numpy as np
import panel as pn
import param
import pytest
from bokeh.models import Plot
from spatialdata import SpatialData

from sidus.logging.exceptions import PlotTableNameError
from sidus.plotting import ensure_backend
from sidus.plotting._hvplots import MetricsPlot
from sidus.plotting._hvplots.hv_base import HVSDataPlotBase, ParamPlotBase, ParamUtils
from sidus.shared._constants.plotconst import PlotOptions


class _ParamsHost(ParamUtils):
    """A parameterized host for the `ParamUtils` mixin."""

    pick = param.Selector(default="a", objects=["a", "b"])
    picks = param.ListSelector(default=["a", "b"], objects=["a", "b"])
    count = param.Integer(default=5, bounds=(0, 10))
    values = param.List(default=[])


class TestHVRenderBase:
    """Tests for `hv_base.HVRenderBase`, through its concrete subclass `MetricsPlot`."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the bokeh plotting backend."""
        ensure_backend()

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"dynamic": True}, pn.GridSpec),
            ({"dynamic": False}, hv.Overlay),
            ({"table_name": ["test_rna", "dummy"]}, hv.Layout),
        ],
        ids=["dynamic", "static", "layout"],
    )
    def test_render_output_follows_mode_when_rendered(self, sdata_metrics, kwargs, expected):
        """Dynamic plots render a panel grid, static ones the graph, many tables a layout."""
        plot = MetricsPlot(sdata_metrics, column="total_counts", **kwargs)

        assert isinstance(plot.render_output(), expected)

    @pytest.mark.parametrize("dynamic", [True, False], ids=["dynamic", "static"])
    @pytest.mark.parametrize(
        ("options", "expected"),
        [(None, [(700, 350)]), ({"width": 500, "height": 250}, [(500, 250)])],
        ids=["params", "plot-options"],
    )
    def test_figure_takes_params_size_when_options_have_none(
        self, sdata_metrics, options, expected, dynamic
    ):
        """The ``width`` and ``height`` params size the figure unless the plot options do."""
        plot = MetricsPlot(
            sdata_metrics, width=700, height=350, plot_options=options, dynamic=dynamic
        )
        root = pn.panel(plot.render_output()).get_root()

        assert [(fig.width, fig.height) for fig in root.select({"type": Plot})] == expected

    @pytest.mark.parametrize(
        ("plot_options", "width"),
        [(None, 800), ({"width": 900, "height": 300}, 900)],
        ids=["params", "plot-options"],
    )
    def test_graph_centres_in_track_wider_than_figure_when_dynamic(
        self, sdata_metrics, plot_options, width
    ):
        """The grid cannot shrink the graph's track below its figure, centred in the track."""
        grid = MetricsPlot(
            sdata_metrics, column="total_counts", plot_options=plot_options
        ).render_output()
        (_, start, _, stop), graph = list(grid.objects.items())[-1]

        assert grid.min_width * ((stop or grid.ncols) - start) / grid.ncols > width
        assert graph.align == "center"

    def test_widget_change_runs_its_hook_when_rendered_dynamic(self, sdata_metrics):
        """After a dynamic render, a widget change runs its ``_on_<name>_change`` hook."""
        plot = MetricsPlot(sdata_metrics, column="total_counts")
        plot.render_output()
        plot.basis = "var"

        assert plot.column.value == ["CD3E"]
        assert plot._nrenders == 1  # pylint: disable=protected-access


class TestParamUtils:
    """Tests for `hv_base.ParamUtils`."""

    def test_iterable_param_stores_list_when_initialized(self):
        """List, range, and scalar inputs are stored as lists; the first entry is returned."""
        host = _ParamsHost()
        # pylint: disable=protected-access
        assert host._init_iterable_param("values", ["a", "b"]) == "a"
        assert host.values == ["a", "b"]
        assert host._init_iterable_param("values", range(2)) == 0
        assert host.values == [0, 1]
        assert host._init_iterable_param("values", "a") == "a"
        assert host.values == ["a"]

    @pytest.mark.parametrize(
        ("options", "expected"),
        [(["a", "c"], "a"), (["c", "d"], "c")],
        ids=["valid", "invalid"],
    )
    def test_selector_keeps_value_when_valid_and_resets_otherwise(self, options, expected):
        """A Selector keeps a value still among its options and otherwise takes the first."""
        host = _ParamsHost()
        host._update_param("pick", options)  # pylint: disable=protected-access

        assert host.pick == expected
        assert host.param.pick.objects == options

    @pytest.mark.parametrize(
        ("bounds", "expected"), [((0, 3), 3), ((0, 8), 5)], ids=["above", "inside"]
    )
    def test_integer_clamps_when_above_bound_and_keeps_value_otherwise(self, bounds, expected):
        """An Integer above its new upper bound takes that bound; a value inside stays."""
        host = _ParamsHost()
        host._update_param("count", bounds)  # pylint: disable=protected-access

        assert host.count == expected
        assert host.param.count.bounds == bounds

    def test_list_selector_notifies_watchers_when_entries_replaced(self):
        """Invalid entries are replaced in a new list, so watchers see the change."""
        host = _ParamsHost()
        before, events = host.picks, []
        host.param.watch(lambda event: events.append(event.new), "picks")
        host._update_param("picks", ["x", "b", "z"])  # pylint: disable=protected-access

        assert host.picks == ["x", "b"]
        assert events == [["x", "b"]]
        assert before == ["a", "b"]

    def test_list_selector_checks_held_entries_when_shorter_than_ndims(self):
        """A list shorter than ``ndims`` has only the entries it holds checked."""
        host = _ParamsHost(picks=["a"])
        host._update_param("picks", ["x", "y"])  # pylint: disable=protected-access

        assert host.picks == ["x"]

    @pytest.mark.parametrize(
        ("options", "expected"),
        [(["x"], ["x", "x"]), (["a"], ["a", "a"])],
        ids=["none-valid", "first-valid"],
    )
    def test_list_selector_takes_last_option_when_fewer_than_ndims(self, options, expected):
        """With fewer options than ``ndims``, each invalid entry takes the last option."""
        host = _ParamsHost()
        host._update_param("picks", options)  # pylint: disable=protected-access

        assert host.picks == expected

    def test_list_selector_takes_all_options_when_reset(self):
        """``ndims="reset"`` replaces the value with every new option."""
        host = _ParamsHost()
        # pylint: disable-next=protected-access
        host._update_param("picks", ["x", "y", "z"], ndims="reset")

        assert host.picks == ["x", "y", "z"]


class TestParamPlotBase:
    """Tests for `hv_base.ParamPlotBase`."""

    def test_plot_options_hold_base_defaults_when_kind_is_base(self):
        """The base kind carries the base plot options and no legend options."""
        plot = ParamPlotBase()

        assert plot.plot_options == {"framewise": True}
        assert plot.legend_options is None

    def test_legend_options_split_out_when_kind_is_histogram(self):
        """A histogram moves its legend options out of the plot options."""
        plot = ParamPlotBase(kind="histogram")
        legend_opts = PlotOptions.CATEGORICAL_LEGEND["legend_opts"]

        assert plot.plot_options == {"framewise": True, "alpha": 0.45}
        assert plot.legend_options == {
            "legend_opts": legend_opts,
            "legend_position": "top_right",
            "legend_offset": (0, 0),
            "legend_cols": 1,
        }

    def test_cmap_option_becomes_initial_cmap_when_passed(self):
        """A ``cmap`` plot option is held as the initial colormap until it is bypassed."""
        plot = ParamPlotBase(plot_options={"cmap": "viridis"})
        # pylint: disable=protected-access
        assert "cmap" not in plot.plot_options
        assert plot._get_cmap("score") == "viridis"
        assert plot._get_cmap("score", use_init=False) == "magma"

    def test_log_keeps_last_twenty_lines_when_messages_accumulate(self):
        """The debug pane rolls to the last 20 lines; a longer single message shows whole."""
        plot = ParamPlotBase()
        long_message = "\n".join(map(str, range(22)))
        # pylint: disable=protected-access
        for line in range(25):
            plot._log(line)
        assert plot._debug_pane.object == "\n".join(map(str, range(5, 25)))
        plot._log(long_message)
        assert plot._debug_pane.object == long_message

    @pytest.mark.parametrize(
        ("x", "y", "expected"),
        [
            ([10.0, 20.0], [1.0, 2.0], [[9.5, 21.0], [0.95, 2.1]]),
            ([-10.0, 10.0], [-5.0, -1.0], [[-10.5, 10.5], [-5.25, -0.95]]),
        ],
        ids=["positive", "negative"],
    )
    def test_lims_pad_outward_when_data_has_any_sign(self, x, y, expected):
        """Limits extend 5 % past the data on both ends, whatever the sign of the data."""
        # pylint: disable-next=protected-access
        lims = ParamPlotBase()._get_lims(np.array(x), np.array(y))

        np.testing.assert_allclose(lims, expected)

    @pytest.mark.parametrize(
        ("uselog", "expected_x", "expected_y"),
        [
            (False, [1.0, 10.0], [10.0, 100.0]),
            ("log", [0.0, 1.0], [1.0, 2.0]),
            ("logx", [0.0, 1.0], [10.0, 100.0]),
            ("logy", [1.0, 10.0], [1.0, 2.0]),
            ("log1p", [0.6931, 2.3979], [2.3979, 4.6151]),
            ("log1px", [0.6931, 2.3979], [10.0, 100.0]),
            ("log1py", [1.0, 10.0], [2.3979, 4.6151]),
        ],
        ids=["off", "log", "logx", "logy", "log1p", "log1px", "log1py"],
    )
    def test_uselog_transforms_its_axes_when_set(self, uselog, expected_x, expected_y):
        """Each ``uselog`` mode transforms its own axes and clears the axis log options."""
        plot = ParamPlotBase(uselog=uselog)
        # pylint: disable-next=protected-access
        x, y = plot._check_uselog(np.array([1.0, 10.0]), np.array([10.0, 100.0]))

        np.testing.assert_allclose(x, expected_x, rtol=1e-4)
        np.testing.assert_allclose(y, expected_y, rtol=1e-4)
        assert plot.plot_options["logx"] is False
        assert plot.plot_options["logy"] is False

    @pytest.mark.parametrize(
        "stored",
        [{"a": "#111111", "b": "#222222", "c": "#333333"}, ["#111111", "#222222", "#333333"]],
        ids=["dict", "list"],
    )
    def test_discrete_cmap_reuses_palette_when_stored(self, stored):
        """A palette stored under ``<colorby>_colors`` is reused and left as stored."""
        uns = {"grp_colors": stored}
        # pylint: disable-next=protected-access
        cmap = ParamPlotBase()._get_discrete_cmap(uns, "grp", ["a", "b", "c"])

        assert cmap == {"a": "#111111", "b": "#222222", "c": "#333333"}
        assert uns["grp_colors"] == stored

    def test_discrete_cmap_stores_tab20_colors_when_no_palette(self):
        """Without a stored palette, tab20 colors are generated and stored."""
        uns = {"other": 1}
        # pylint: disable-next=protected-access
        cmap = ParamPlotBase()._get_discrete_cmap(uns, "grp", ["a", "b", "c"])

        assert cmap == {"a": "#1f77b4", "b": "#8c564b", "c": "#9edae5"}
        assert uns["grp_colors"] == ["#1f77b4", "#8c564b", "#9edae5"]

    def test_discrete_cmap_keeps_stored_palette_when_it_does_not_fit(self):
        """A stored palette too short for the categories is bypassed, not overwritten."""
        uns = {"grp_colors": ["#111111"]}
        # pylint: disable-next=protected-access
        cmap = ParamPlotBase()._get_discrete_cmap(uns, "grp", ["a", "b", "c"])

        assert cmap == {"a": "#1f77b4", "b": "#8c564b", "c": "#9edae5"}
        assert uns["grp_colors"] == ["#111111"]

    @pytest.mark.parametrize(
        ("column", "option_type", "categories", "expected"),
        [
            (None, "categorical", None, "Set1"),
            (None, "continuous", None, "magma"),
            ("score", "categorical", ["a", "b"], "RdBu"),
            ("score", "categorical", None, "magma"),
        ],
        ids=["no-column-categorical", "no-column-continuous", "two-categories", "continuous"],
    )
    def test_cmap_follows_column_kind_when_no_initial_cmap(
        self, column, option_type, categories, expected
    ):
        """The colormap name follows the column's presence, option type, and categories."""
        # pylint: disable-next=protected-access
        cmap = ParamPlotBase()._get_cmap(column, option_type, categories=categories)

        assert cmap == expected

    def test_empty_plot_df_holds_one_placeholder_row_when_built(self):
        """The empty plot frame holds one zero value in the ``All`` color and group."""
        df = ParamPlotBase()._empty_plot_df()  # pylint: disable=protected-access

        assert df.to_dict("list") == {"values": [0], "color": ["All"], "group": ["All"]}

    @pytest.mark.parametrize(
        ("cmap", "groups", "expected"),
        [
            (
                {"b": "#222222", "a": "#111111"},
                ["b", "a", "c"],
                ["#111111", "#222222", "#000000"],
            ),
            ("tab10", ["a", "b"], ["#1f77b4", "#17becf"]),
            ("RdBu", ["a", "b"], ["#67001f", "#053061"]),
        ],
        ids=["dict", "listed", "linear"],
    )
    def test_colors_span_cmap_when_drawn_for_groups(self, cmap, groups, expected):
        """A dict maps sorted groups with a black fallback; a named cmap spans its range."""
        # pylint: disable-next=protected-access
        colors = ParamPlotBase()._get_colors_from_cmap(cmap, groups)

        assert colors == expected


class TestHVSDataPlotBase:
    """Tests for `hv_base.HVSDataPlotBase`."""

    def test_defaults_select_first_table_when_built_without_options(self, sdata_metrics):
        """With no options the first table is selected and the plot defaults are set."""
        plot = HVSDataPlotBase(sdata_metrics)

        assert plot.table_name == "test_rna"
        assert plot.table_names == ["test_rna"]
        assert plot.param.table_name.objects == ["test_rna", "dummy"]
        assert plot.kind == "base"
        assert plot.plot_options == {"framewise": True}
        assert plot.column.value == [None]
        assert plot.column_id is None

    def test_table_names_store_list_when_table_name_is_list(self, sdata_metrics):
        """A list of table names is stored and its first entry selected."""
        plot = HVSDataPlotBase(sdata_metrics, table_name=["dummy", "test_rna"])

        assert plot.table_name == "dummy"
        assert plot.table_names == ["dummy", "test_rna"]

    @pytest.mark.parametrize(
        ("groups", "expected"),
        [(None, ["All"]), ("All", ["All"]), (["All", "T"], ["All", "T"])],
        ids=["none", "string", "list"],
    )
    def test_groups_are_lists_when_passed(self, sdata_metrics, groups, expected):
        """``colorby_groups`` and ``groupby_groups`` are stored as lists, ``All`` if unset."""
        plot = HVSDataPlotBase(sdata_metrics, colorby_groups=groups, groupby_groups=groups)

        assert plot.colorby_groups == expected
        assert plot.groupby_groups == expected

    @pytest.mark.parametrize(
        ("basis", "element"),
        [("obs", "obs"), ("var_columns", "var")],
        ids=["obs", "var-columns"],
    )
    def test_adata_element_follows_basis_when_basis_set(self, sdata_metrics, basis, element):
        """``var_columns`` reads from ``var``; every other basis reads from ``obs``."""
        plot = HVSDataPlotBase(sdata_metrics, basis=basis)

        assert plot.adata_element_id == element
        assert plot.adata_element() is getattr(plot.adata, element)

    def test_table_change_refreshes_options_when_table_selected(self, sdata_metrics):
        """Selecting a table caches nunique counts and sets layer and var_column options."""
        plot = HVSDataPlotBase(sdata_metrics)
        plot._on_table_name_change()  # pylint: disable=protected-access

        assert set(plot.adata.uns["data_nunique"]) == {"obs", "var"}
        assert plot.param.layer.objects == ["normalized", None]
        assert plot.layer is None
        assert plot.param.var_column.objects == ["None", "gene_ids", "mean_counts"]
        assert plot.var_column == "None"

    def test_anndata_input_becomes_table_when_passed(self, sdata_metrics):
        """An AnnData input is plotted as the single table ``table``."""
        adata = sdata_metrics["test_rna"]
        del adata.uns["spatialdata_attrs"]
        plot = HVSDataPlotBase(adata)

        assert plot.table_name == "table"
        assert plot.adata is adata

    @pytest.mark.parametrize(
        "table_name", ["missing", ["test_rna", "missing"]], ids=["name", "list"]
    )
    def test_init_raises_when_table_name_unknown(self, sdata_metrics, table_name):
        """Every requested table must be in the SpatialData object."""
        with pytest.raises(PlotTableNameError, match="is not in the SpatialData"):
            HVSDataPlotBase(sdata_metrics, table_name=table_name)

    def test_init_raises_when_input_has_no_table_or_wrong_type(self):
        """An input without tables, or of an unsupported type, is rejected."""
        with pytest.raises(ValueError, match="must contain at least one table"):
            HVSDataPlotBase(SpatialData())
        with pytest.raises(TypeError, match="Expected input of type SpatialData"):
            HVSDataPlotBase({"table": None})

    @pytest.mark.parametrize(
        ("column", "colorby", "expected", "column_id"),
        [
            ("CD3E", None, ["CD3E"], None),
            (["total_counts", "CD3E"], "columns", ["total_counts", "CD3E"], None),
            (["total_counts", "CD3E"], None, ["total_counts"], None),
            ({"qc": ["total_counts", "CD3E"]}, "columns", ["total_counts", "CD3E"], "qc"),
            ({"qc": "CD3E"}, None, ["CD3E"], "qc"),
            ([], None, [], None),
        ],
        ids=["string", "list-columns", "list-first", "dict", "dict-string", "empty-list"],
    )
    def test_column_input_normalizes_to_list_when_passed(
        self, sdata_metrics, column, colorby, expected, column_id
    ):
        """Accepted ``column`` forms become a list; one entry unless colorby is columns."""
        plot = HVSDataPlotBase(sdata_metrics, column=column, colorby=colorby)

        assert plot.column.value == expected
        assert plot.column_id == column_id

    @pytest.mark.parametrize(
        "column",
        [["total_counts", "CD3E"], {"qc": ["total_counts", "CD3E"]}],
        ids=["list", "dict"],
    )
    def test_columns_keep_full_input_when_list_or_dict(self, sdata_metrics, column):
        """``columns`` holds the full list or dict input for layouts over every column."""
        plot = HVSDataPlotBase(sdata_metrics, column=column, colorby="columns")

        assert plot.columns == column

    @pytest.mark.parametrize(
        ("column", "error", "match"),
        [
            ({"qc": ["total_counts", "CD3E"]}, ValueError, "When passing a dictionary"),
            (123, TypeError, "Expected `column` to be a string"),
            (0, TypeError, "Expected `column` to be a string"),
        ],
        ids=["dict-without-columns-colorby", "number", "zero"],
    )
    def test_column_input_raises_when_invalid(self, sdata_metrics, column, error, match):
        """A multi-column dict needs ``colorby="columns"``; a non-column type is rejected."""
        with pytest.raises(error, match=match):
            HVSDataPlotBase(sdata_metrics, column=column)

    def test_column_limit_follows_colorby_when_colorby_changes(self, sdata_metrics):
        """``colorby="columns"`` allows ten columns; any other colorby allows one."""
        plot = HVSDataPlotBase(sdata_metrics)
        assert plot.column.max_items == 1
        plot.colorby = "columns"
        assert plot.column.max_items == 10
        plot.colorby = "phenotype"
        assert plot.column.max_items == 1

    def test_column_value_syncs_when_widget_value_changes(self, sdata_metrics):
        """A change to the column widget is mirrored in ``column_value``."""
        plot = HVSDataPlotBase(sdata_metrics)
        plot.column.value = ["n_genes_by_counts", "CD3E"]

        assert plot.column_value == ["n_genes_by_counts", "CD3E"]

    @pytest.mark.parametrize(
        ("colorby", "current", "expected"),
        [
            (None, [None], ["a"]),
            (None, ["b"], ["b"]),
            (None, ["b", "c"], ["b"]),
            ("columns", ["b", "c"], ["b", "c"]),
        ],
        ids=["none-valid", "one-valid", "many-valid", "many-valid-columns"],
    )
    def test_column_value_keeps_valid_columns_when_options_change(
        self, sdata_metrics, colorby, current, expected
    ):
        """New options keep the valid selection, one entry unless colored by columns."""
        plot = HVSDataPlotBase(sdata_metrics, colorby=colorby)
        plot.column.value = current
        plot._update_column_options(["a", "b", "c"])  # pylint: disable=protected-access

        assert plot.column.options == ["a", "b", "c"]
        assert plot.column.value == expected

    def test_column_options_follow_basis_when_not_given(self, sdata_metrics):
        """Without explicit options, the column options come from the current basis."""
        plot = HVSDataPlotBase(sdata_metrics, basis="var")
        plot._update_column_options()  # pylint: disable=protected-access

        assert plot.column.options == ["CD3E", "CD8A", "MS4A1"]
        assert plot.column.value == ["CD3E"]

    def test_obs_column_options_keep_obs_order_when_listed(self, sdata_metrics):
        """Numeric obs columns with more than five values are listed in obs order."""
        plot = HVSDataPlotBase(sdata_metrics)
        options = plot._update_obs_column_options()  # pylint: disable=protected-access

        assert options == ["n_genes_by_counts", "total_counts"]

    def test_var_column_options_follow_var_column_when_set(self, sdata_metrics):
        """Var options are the var names, or a ``var_column``'s values when one is set."""
        plot = HVSDataPlotBase(sdata_metrics)
        # pylint: disable=protected-access
        assert plot._update_var_column_options() == ["CD3E", "CD8A", "MS4A1"]
        assert plot._update_var_columns_column_options() == ["mean_counts"]
        plot.var_column = "gene_ids"
        assert plot._update_var_column_options() == ["ENSG1", "ENSG2", "ENSG3"]

    def test_filter_selects_groups_on_element_when_groups_given(self, sdata_metrics):
        """Groups filter obs rows or var columns; no groups returns the table itself."""
        plot = HVSDataPlotBase(sdata_metrics)
        # pylint: disable=protected-access
        on_obs = plot._filter_adata_on_groups(("obs", "phenotype", ["Tumor"]))
        on_var = plot._filter_adata_on_groups(("var_columns", "gene_ids", ["ENSG2"]))

        assert plot._filter_adata_on_groups() is plot.adata
        assert list(on_obs.obs_names) == ["obs4", "obs7"]
        assert list(on_var.var_names) == ["CD8A"]

    @pytest.mark.xfail(
        strict=True, reason="filters compare raw values with the stringified group options"
    )
    def test_filter_keeps_rows_when_groups_come_from_grouping_options(self, sdata_metrics):
        """Group options offered for a numeric column select its rows when filtered."""
        plot = HVSDataPlotBase(sdata_metrics)
        # pylint: disable=protected-access
        groups = plot._get_grouping_options("array_row")[:1]

        assert plot._filter_adata_on_groups(("obs", "array_row", groups)).n_obs == 2

    @pytest.mark.parametrize(
        "sdata_metrics", [False, True], indirect=True, ids=["dense", "csr"]
    )
    def test_layer_reads_x_as_dense_array_when_no_layer_set(self, sdata_metrics):
        """``X`` is read as a dense array whose rows are one-dimensional, sparse or not."""
        out = HVSDataPlotBase(sdata_metrics)._layer()  # pylint: disable=protected-access

        np.testing.assert_array_equal(out[1], [3, 4, 5])
        np.testing.assert_array_equal(out, np.arange(24).reshape(8, 3))

    def test_layer_ravels_single_var_when_named_layer_set(self, sdata_metrics):
        """A named layer is read, and a single var comes back one-dimensional."""
        plot = HVSDataPlotBase(sdata_metrics)
        plot.layer = "normalized"
        out = plot._layer(plot.adata[:, ["CD8A"]])  # pylint: disable=protected-access

        np.testing.assert_array_equal(out, [101, 104, 107, 110, 113, 116, 119, 122])

    def test_var_column_read_keeps_requested_order_when_reversed(self, sdata_metrics):
        """Values named through ``var_column`` come back in the order requested."""
        plot = HVSDataPlotBase(sdata_metrics)
        plot.var_column = "gene_ids"
        expected = [[1, 0], [4, 3], [7, 6], [10, 9], [13, 12], [16, 15], [19, 18], [22, 21]]
        out = plot._get_data(column=["ENSG2", "ENSG1"])  # pylint: disable=protected-access

        np.testing.assert_array_equal(out, expected)

    def test_obsm_read_selects_dimension_when_field_given(self, sdata_metrics):
        """An ``obsm`` read takes the requested dimension of the field."""
        plot = HVSDataPlotBase(sdata_metrics)
        # pylint: disable-next=protected-access
        out = plot._get_data(element="obsm", column=1, field="embedding")

        np.testing.assert_array_equal(out, [1, 3, 5, 7, 9, 11, 13, 15])

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            ("CD8A", [1, 4, 7, 10, 13, 16, 19, 22]),
            ("total_counts", [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]),
            ("mean_counts", [0.5, 1.0, 2.0]),
        ],
        ids=["var", "obs", "var-columns"],
    )
    def test_data_read_infers_element_when_element_not_given(
        self, sdata_metrics, column, expected
    ):
        """A column is read from var names, then obs columns, then var columns."""
        # pylint: disable-next=protected-access
        out = HVSDataPlotBase(sdata_metrics)._get_data(column=column)

        np.testing.assert_array_equal(np.ravel(out), expected)

    def test_data_read_raises_when_column_unknown(self, sdata_metrics):
        """A column found in neither obs, var, nor var columns is rejected."""
        plot = HVSDataPlotBase(sdata_metrics)
        with pytest.raises(ValueError, match="not found in obs, var, or var_columns"):
            plot._get_data(column="missing")  # pylint: disable=protected-access

    @pytest.mark.parametrize(
        ("basis", "grouping", "expected"),
        [
            ("obs", "phenotype", ["T", "B", "Tumor"]),
            ("obs", "array_row", ["0", "1", "2", "3"]),
            ("obs", "missing", []),
            ("var_columns", "gene_ids", ["ENSG1", "ENSG2", "ENSG3"]),
            ("var_columns", "missing", []),
            ("var_columns", None, []),
        ],
        ids=["obs", "obs-numeric", "obs-missing", "var", "var-missing", "var-none"],
    )
    def test_grouping_options_are_strings_when_column_found(
        self, sdata_metrics, basis, grouping, expected
    ):
        """A grouping column's values are offered as strings; a missing column offers none."""
        plot = HVSDataPlotBase(sdata_metrics, basis=basis)

        # pylint: disable-next=protected-access
        assert plot._get_grouping_options(grouping) == expected

    @pytest.mark.parametrize(
        ("grouping", "current", "expected"),
        [
            ("phenotype", ["All"], ["T", "B", "Tumor"]),
            ("phenotype", ["B"], ["B"]),
            ("missing", ["B"], []),
        ],
        ids=["reset", "kept", "no-options"],
    )
    def test_group_selection_kept_when_still_offered(
        self, sdata_metrics, grouping, current, expected
    ):
        """A selection still among the new options is kept; otherwise all options are taken."""
        plot = HVSDataPlotBase(sdata_metrics, groupby=grouping, groupby_groups=current)
        plot._sync_group_options("groupby")  # pylint: disable=protected-access

        assert plot.groupby_groups == expected

    def test_discrete_cmap_pairs_list_palette_with_categories_when_stored(self, sdata_metrics):
        """A stored list palette pairs with the column's category order, as scanpy keeps it."""
        plot = HVSDataPlotBase(sdata_metrics)
        plot.adata.uns["phenotype_colors"] = ["#ff0000", "#00ff00", "#0000ff"]
        cmap = plot._get_cmap(  # pylint: disable=protected-access
            plot.adata.obs["phenotype"],
            uns=plot.adata.uns,
            colorby="phenotype",
            categories=["T", "Tumor", "B"],
        )

        assert cmap == {"B": "#ff0000", "T": "#00ff00", "Tumor": "#0000ff"}
        assert plot.adata.uns["phenotype_colors"] == ["#ff0000", "#00ff00", "#0000ff"]
