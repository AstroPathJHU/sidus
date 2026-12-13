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
    def test_output_type_follows_mode_when_mode_set(self, sdata_metrics, kwargs, expected):
        """Dynamic plots render a panel grid, static ones the graph, many tables a layout."""
        plot = MetricsPlot(sdata_metrics, column="total_counts", **kwargs)

        assert isinstance(plot.render_output(), expected)

    @pytest.mark.parametrize(
        ("options", "size"),
        [(None, (700, 350)), ({"width": 500, "height": 250}, (500, 250))],
        ids=["params", "plot-options"],
    )
    def test_figure_sized_and_centred_when_dynamic(self, sdata_metrics, options, size):
        """The plot options, else the params, size the figure, centred in a wider track."""
        plot = MetricsPlot(sdata_metrics, width=700, height=350, plot_options=options)
        grid = plot.render_output()
        root = pn.panel(grid).get_root()
        (_, start, _, stop), graph = list(grid.objects.items())[-1]

        assert [(fig.width, fig.height) for fig in root.select({"type": Plot})] == [size]
        assert grid.min_width * ((stop or grid.ncols) - start) / grid.ncols > size[0]
        assert graph.align == "center"

    def test_figure_takes_params_size_when_static(self, sdata_metrics):
        """A static render also sizes its figure from the ``width`` and ``height`` params."""
        plot = MetricsPlot(sdata_metrics, width=700, height=350, dynamic=False)
        root = pn.panel(plot.render_output()).get_root()

        assert [(fig.width, fig.height) for fig in root.select({"type": Plot})] == [(700, 350)]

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
        ("name", "options", "expected", "attr"),
        [
            ("pick", ["a", "c"], "a", "objects"),
            ("pick", ["c", "d"], "c", "objects"),
            ("count", (0, 8), 5, "bounds"),
            ("count", (0, 3), 3, "bounds"),
        ],
        ids=["selector-valid", "selector-invalid", "integer-inside", "integer-above"],
    )
    def test_value_kept_when_valid_and_repaired_otherwise(self, name, options, expected, attr):
        """A Selector resets to its first option and an Integer clamps; a valid value stays."""
        host = _ParamsHost()
        host._update_param(name, options)  # pylint: disable=protected-access

        assert getattr(host, name) == expected
        assert getattr(host.param[name], attr) == options

    @pytest.mark.parametrize(
        ("held", "options", "ndims", "expected"),
        [
            (["a", "b"], ["x", "b", "z"], 2, ["x", "b"]),
            (["a"], ["x", "y"], 2, ["x"]),
            (["a", "b"], ["x"], 2, ["x", "x"]),
            (["a", "b"], ["x", "y", "z"], "reset", ["x", "y", "z"]),
        ],
        ids=["replaced", "shorter", "fewer", "reset"],
    )
    def test_list_selector_repaired_when_options_change(self, held, options, ndims, expected):
        """Invalid entries up to ``ndims`` are replaced in a new list; ``reset`` takes all."""
        host, events = _ParamsHost(picks=held), []
        host.param.watch(lambda event: events.append(event.new), "picks")
        host._update_param("picks", options, ndims=ndims)  # pylint: disable=protected-access

        assert host.picks == expected
        assert events == [expected]


class TestParamPlotBase:
    """Tests for `hv_base.ParamPlotBase`."""

    def test_legend_options_split_out_when_kind_is_histogram(self):
        """A histogram moves its legend options out of the plot options."""
        plot = ParamPlotBase(kind="histogram")
        keys = ["label_text_font_size", "label_standoff", "spacing", "margin", "padding"]
        legend_opts = dict(zip(keys, ["11px", 3, 1, 1, 0], strict=True))
        expected = {"legend_position": "top_right", "legend_offset": (0, 0), "legend_cols": 1}

        assert plot.plot_options == {"framewise": True, "alpha": 0.45}
        assert plot.legend_options == {"legend_opts": legend_opts, **expected}

    def test_cmap_option_held_apart_when_kind_is_base(self):
        """The base kind keeps base options and no legend; a ``cmap`` option is held apart."""
        plot = ParamPlotBase(plot_options={"cmap": "viridis"})
        # pylint: disable=protected-access
        assert plot.plot_options == {"framewise": True}
        assert plot.legend_options is None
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

    def test_lims_pad_outward_when_data_has_any_sign(self):
        """Limits extend 5 % past the data on both ends, whatever the sign of the data."""
        # pylint: disable-next=protected-access
        lims = ParamPlotBase()._get_lims(np.array([-10.0, -1.0]), np.array([1.0, 2.0]))

        np.testing.assert_allclose(lims, [[-10.5, -0.95], [0.95, 2.1]])

    @pytest.mark.parametrize(
        ("uselog", "expected_x", "expected_y"),
        [
            (False, [1.0, 10.0], [10.0, 100.0]),
            ("log", [0.0, 1.0], [1.0, 2.0]),
            ("log1p", [0.6931, 2.3979], [2.3979, 4.6151]),
        ],
        ids=["off", "log", "log1p"],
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
        ("uns", "expected", "stored"),
        [
            ({"grp_colors": {"a": "r", "b": "g"}}, {"a": "r", "b": "g"}, {"a": "r", "b": "g"}),
            ({"grp_colors": ["r", "g"]}, {"a": "r", "b": "g"}, ["r", "g"]),
            ({"other": 1}, {"a": "#1f77b4", "b": "#9edae5"}, ["#1f77b4", "#9edae5"]),
            ({"grp_colors": ["r"]}, {"a": "#1f77b4", "b": "#9edae5"}, ["r"]),
        ],
        ids=["dict", "list", "none", "short"],
    )
    def test_palette_reused_when_it_fits_and_tab20_otherwise(self, uns, expected, stored):
        """A fitting stored palette is reused; else tab20 is used, stored only if none was."""
        # pylint: disable-next=protected-access
        cmap = ParamPlotBase()._get_discrete_cmap(uns, "grp", ["a", "b"])

        assert cmap == expected
        assert uns["grp_colors"] == stored

    @pytest.mark.parametrize(
        ("column", "option_type", "categories", "expected"),
        [
            (None, "categorical", None, "Set1"),
            (None, "continuous", None, "magma"),
            ("score", "categorical", ["a", "b"], "RdBu"),
            ("score", "categorical", None, "magma"),
        ],
        ids=["none-categorical", "none-continuous", "two-categories", "no-categories"],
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
            ({"b": "B", "a": "A"}, ["b", "a", "c"], ["A", "B", "#000000"]),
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
        assert plot.column.value == [None]
        assert plot.column_id is None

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

    def test_init_raises_when_table_name_unknown(self, sdata_metrics):
        """Every requested table must be in the SpatialData object."""
        with pytest.raises(PlotTableNameError, match="is not in the SpatialData"):
            HVSDataPlotBase(sdata_metrics, table_name=["test_rna", "missing"])

    def test_init_raises_when_input_has_no_table_or_wrong_type(self):
        """An input without tables, or of an unsupported type, is rejected."""
        with pytest.raises(ValueError, match="must contain at least one table"):
            HVSDataPlotBase(SpatialData())
        with pytest.raises(TypeError, match="Expected input of type SpatialData"):
            HVSDataPlotBase({"table": None})

    @pytest.mark.parametrize(
        ("column", "colorby", "expected", "column_id", "columns"),
        [
            ("a", None, ["a"], None, ["a"]),
            (["a", "b"], "columns", ["a", "b"], None, ["a", "b"]),
            (["a", "b"], None, ["a"], None, ["a", "b"]),
            ({"qc": ["a", "b"]}, "columns", ["a", "b"], "qc", {"qc": ["a", "b"]}),
            ({"qc": "a"}, None, ["a"], "qc", {"qc": "a"}),
        ],
        ids=["string", "list-columns", "list-first", "dict", "dict-string"],
    )
    def test_column_input_normalizes_to_list_when_passed(
        self, sdata_metrics, column, colorby, expected, column_id, columns
    ):
        """Accepted ``column`` forms become a list, one entry unless colorby is ``columns``."""
        plot = HVSDataPlotBase(sdata_metrics, column=column, colorby=colorby)

        assert plot.column.value == expected
        assert plot.column_id == column_id
        assert plot.columns == columns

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

    @pytest.mark.parametrize(
        ("colorby", "current", "expected"),
        [
            (None, [None], ["a"]),
            (None, ["b", "c"], ["b"]),
            ("columns", ["b", "c"], ["b", "c"]),
        ],
        ids=["none-valid", "many-valid", "many-valid-columns"],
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
        assert plot.column_value == expected

    @pytest.mark.parametrize(
        ("basis", "var_column", "expected"),
        [
            ("obs", "None", ["n_genes_by_counts", "total_counts"]),
            ("var", "None", ["CD3E", "CD8A", "MS4A1"]),
            ("var", "gene_ids", ["ENSG1", "ENSG2", "ENSG3"]),
            ("var_columns", "None", ["mean_counts"]),
        ],
        ids=["obs", "var", "var-gene-ids", "var-columns"],
    )
    def test_column_options_follow_basis_when_not_given(
        self, sdata_metrics, basis, var_column, expected
    ):
        """Without explicit options, the basis and ``var_column`` give the column options."""
        plot = HVSDataPlotBase(sdata_metrics, basis=basis)
        plot.var_column = var_column
        plot._update_column_options()  # pylint: disable=protected-access

        assert plot.column.options == expected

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
        ],
        ids=["obs", "obs-numeric", "obs-missing", "var"],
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
        [("phenotype", ["All"], ["T", "B", "Tumor"]), ("phenotype", ["B"], ["B"])],
        ids=["reset", "kept"],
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
