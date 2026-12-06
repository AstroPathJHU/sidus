"""Tests for the HoloViews metrics plots."""

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest

from sidus import plotting as pl
from sidus.plotting._hvplots import MetricsPlot
from sidus.utils._math import get_histogram


class TestMetricsPlot:
    """Tests for `viz_metrics.MetricsPlot`."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the bokeh plotting backend."""
        pl.ensure_backend()

    def test_defaults_select_first_numeric_obs_column_when_built_without_options(
        self, sdata_metrics
    ):
        """A bare plot reads the first table's first numeric obs column as a histogram."""
        plot = MetricsPlot(sdata_metrics)

        assert (plot.table_name, plot.kind, plot.layer, plot.basis) == (
            "test_rna",
            "histogram",
            None,
            "obs",
        )
        assert plot.column.options == ["n_genes_by_counts", "total_counts"]
        assert plot.column_value == ["n_genes_by_counts"]

    @pytest.mark.parametrize(
        ("basis", "groupings"),
        [
            (
                "obs",
                ["n_genes_by_counts", "total_counts", "array_row", "phenotype", "cell_id"],
            ),
            ("var_columns", ["gene_ids", "mean_counts"]),
        ],
    )
    def test_grouping_options_follow_basis_when_built(self, sdata_metrics, basis, groupings):
        """Colorby and groupby offer the basis element's columns; colorby adds ``columns``."""
        plot = MetricsPlot(sdata_metrics, basis=basis)

        assert plot.param.colorby.objects == ["None", "columns", *groupings]
        assert plot.param.groupby.objects == ["None", *groupings]

    @pytest.mark.parametrize(
        ("kwargs", "change", "expected"),
        [
            (
                {"colorby": "phenotype", "groupby": "array_row", "kind": "violin"},
                {"basis": "var_columns"},
                {"column_value": ["mean_counts"], "colorby": "None", "groupby": "None"},
            ),
            (
                {"column": "CD8A", "basis": "var", "var_column": "gene_ids"},
                {"var_column": "None"},
                {"column_value": ["CD3E"], "colorby": "None", "groupby": "None"},
            ),
            (
                {},
                {"var_column": "gene_ids"},
                {"column_value": ["total_counts"], "colorby": "None", "groupby": "None"},
            ),
            (
                {},
                {"colorby": "array_row"},
                {"colorby_groups": ["0", "1", "2", "3"], "groupby_groups": []},
            ),
            (
                {},
                {"groupby": "array_row"},
                {"groupby_groups": ["0", "1", "2", "3"], "colorby_groups": []},
            ),
            (
                {"column": ["total_counts", "n_genes_by_counts"], "colorby": "columns"},
                {"colorby": "None"},
                {"column_value": ["total_counts"], "colorby": "None"},
            ),
            (
                {"colorby": "array_row"},
                {"table_name": "dummy"},
                {"column_value": ["total_counts"], "colorby": "None", "colorby_groups": []},
            ),
        ],
        ids=[
            "basis",
            "var-column-on-var",
            "var-column-on-obs",
            "colorby",
            "groupby",
            "colorby-columns-off",
            "table",
        ],
    )
    def test_widget_change_refreshes_options_when_rendered_dynamic(
        self, sdata_metrics, kwargs, change, expected
    ):
        """A widget change re-derives columns, groupings, and groups for the new state."""
        plot = MetricsPlot(sdata_metrics, **{"column": "total_counts", **kwargs})
        plot.render_output()
        plot.param.update(**change)

        assert {name: getattr(plot, name) for name in expected} == expected
        assert plot.column.max_items == (10 if plot.colorby == "columns" else 1)

    def test_var_column_change_resets_selected_var_when_rendered_dynamic(self, sdata_metrics):
        """Switching ``var_column`` resets the selection to the first var in the new labels."""
        plot = MetricsPlot(sdata_metrics, column="CD8A", basis="var")
        plot.render_output()
        plot.var_column = "gene_ids"

        assert plot.column_value == ["ENSG1"]

    def test_groups_change_filters_rendered_data_when_rendered_dynamic(self, sdata_metrics):
        """Narrowing ``groupby_groups`` keeps only the selected group's rows in the graph."""
        plot = MetricsPlot(
            sdata_metrics, column="total_counts", groupby="phenotype", kind="violin"
        )
        plot.render_output()
        plot.groupby_groups = ["B"]
        data = plot.render_graph().data

        assert data[["group", "values"]].to_dict("list") == {
            "group": ["B", "B"],
            "values": [20.0, 50.0],
        }

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"colorby": "phenotype"}, {"color": ["B", "T", "Tumor"], "values": [35, 45, 55]}),
            (
                {"groupby": "phenotype", "agg_func": "sum"},
                {"group": ["B", "T", "Tumor"], "values": [70, 180, 110]},
            ),
            (
                {"colorby": "phenotype", "colorby_groups": ["B", "T"], "agg_func": "median"},
                {"color": ["B", "T"], "values": [35, 45]},
            ),
            (
                {
                    "column": "CD8A",
                    "basis": "var",
                    "layer": "normalized",
                    "colorby": "phenotype",
                },
                {"color": ["B", "T", "Tumor"], "values": [108.5, 111.5, 114.5]},
            ),
            (
                {
                    "column": ["ENSG2", "ENSG1"],
                    "basis": "var",
                    "var_column": "gene_ids",
                    "colorby": "columns",
                },
                {"color": ["ENSG1", "ENSG2"], "values": [10.5, 11.5]},
            ),
        ],
        ids=["colorby", "groupby-sum", "colorby-groups", "var-layer", "var-column-columns"],
    )
    def test_bars_aggregate_values_per_group_when_kind_is_bar(
        self, sdata_metrics, kwargs, expected
    ):
        """Bars hold the aggregate of each selected group's values on the chosen basis."""
        kwargs = {"column": "total_counts", **kwargs}
        bars = MetricsPlot(sdata_metrics, kind="bar", dynamic=False, **kwargs).render_output()

        assert bars.data.to_dict("list") == expected

    @pytest.mark.parametrize("agg_func", ["mean", "median"])
    def test_bars_aggregate_only_observed_rows_when_group_has_one_row(
        self, sdata_metrics, agg_func
    ):
        """A group with a single observation aggregates to that observation's value."""
        bars = MetricsPlot(
            sdata_metrics,
            "test_rna",
            "total_counts",
            groupby="n_genes_by_counts",
            kind="bar",
            agg_func=agg_func,
            dynamic=False,
        ).render_output()

        assert bars.data.to_dict("list") == {
            "group": ["1", "2", "3", "4", "5", "6", "9"],
            "values": [30, 70, 10, 30, 50, 80, 60],
        }

    def test_bars_omit_absent_combinations_when_grouped_and_colored(self, sdata_metrics):
        """Group and color pairs with no observations draw no bar; the plot still renders."""
        bars = MetricsPlot(
            sdata_metrics,
            column="total_counts",
            groupby="phenotype",
            colorby="array_row",
            kind="bar",
            dynamic=False,
        ).render_output()

        assert bars.data.to_dict("list") == {
            "group": ["B", "B", "T", "T", "T", "T", "Tumor", "Tumor"],
            "color": ["0", "2", "0", "1", "2", "3", "1", "3"],
            "values": [20, 50, 10, 30, 60, 80, 40, 70],
        }
        assert hv.renderer("bokeh").get_plot(bars) is not None

    def test_histogram_counts_each_color_when_colors_have_one_row(self, sdata_metrics):
        """Histogram frequencies count only observed rows, one area per color."""
        overlay = MetricsPlot(
            sdata_metrics,
            column="total_counts",
            colorby="n_genes_by_counts",
            kde=False,
            dynamic=False,
        ).render_output()
        counts = {area.label: area.dimension_values("Frequency").sum() for area in overlay}

        assert counts == {"1": 2, "2": 1, "3": 1, "4": 1, "5": 1, "6": 1, "9": 1}

    @pytest.mark.parametrize(
        ("groupby", "groups"),
        [
            ("phenotype", ["B", "T", "Tumor"]),
            ("n_genes_by_counts", ["1", "2", "3", "4", "5", "6", "9"]),
        ],
    )
    def test_histogram_lays_out_one_overlay_per_group_when_grouped(
        self, sdata_metrics, groupby, groups
    ):
        """A grouped histogram renders one labelled overlay per group, singleton groups too."""
        layout = MetricsPlot(
            sdata_metrics, column="total_counts", groupby=groupby, dynamic=False
        ).render_output()
        labels = [overlay.label for overlay in layout]

        assert labels == [f"{groupby}: {group} - " for group in groups]

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"column": {"tc": "total_counts"}, "table_name": ["test_rna", "dummy"]},
                [("Total Counts ", " Test Rna\n"), ("Total Counts ", " Dummy\n")],
            ),
            (
                {"column": ["total_counts", "n_genes_by_counts"]},
                [("Total Counts ", "All"), ("N Genes By Counts ", "All")],
            ),
        ],
        ids=["tables", "columns"],
    )
    def test_layout_holds_one_plot_per_table_or_column_when_several(
        self, sdata_metrics, kwargs, expected
    ):
        """Several tables or columns render as a layout titled by column, labelled by table."""
        layout = MetricsPlot(sdata_metrics, **kwargs).render_output()

        assert [(plot.group, plot.label) for plot in layout] == expected

    def test_title_names_column_id_when_columns_colored_by_column(self, sdata_metrics):
        """Columns given under an id and colored by column are titled by that id."""
        overlay = MetricsPlot(
            sdata_metrics,
            column={"qc": ["total_counts", "n_genes_by_counts"]},
            colorby="columns",
            dynamic=False,
        ).render_output()

        assert overlay.group == "Qc "
        assert [area.label for area in overlay] == ["N Genes By Counts", "Total Counts"]

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [("histogram", hv.Overlay), ("violin", hv.Violin), ("bar", hv.Bars)],
    )
    def test_graph_renders_placeholder_when_no_column_selected(
        self, sdata_metrics, kind, expected
    ):
        """With no column selected, each kind renders its placeholder graph."""
        plot = MetricsPlot(sdata_metrics, kind=kind, dynamic=False)
        plot.column.value = []

        assert isinstance(plot.render_graph(), expected)


class TestHistogramRendering:
    """Tests for `MetricsPlotBase._histogram_from_df` and `_render_histogram_overlay`."""

    def test_render_histogram_overlay_skips_a_color_with_no_rows(self, sdata_metrics):
        """A colour absent from `df` (e.g. after sampling) is skipped, not a `ValueError`."""
        pl.ensure_backend()
        plot_base = MetricsPlot(sdata_metrics)
        df = pd.DataFrame({"values": [1.0, 2.0, 3.0, 4.0], "color": ["a", "a", "b", "b"]})

        overlay = plot_base._render_histogram_overlay(  # pylint: disable=protected-access
            df, unique_colors=["a", "b", "empty"], colorby_id="color", cmap="Set1"
        )

        overlay_keys = overlay.keys()
        assert sorted(label for _, label in overlay_keys) == ["A", "B"]

    def test_histogram_from_df_epsilon_applies_only_to_integer_dtype(self, sdata_metrics):
        """`epsilon=1` (inclusive last bin) is used only for integer data, not float data."""
        plot_base = MetricsPlot(sdata_metrics)
        int_values = np.array([1, 2, 3, 4, 5, 6])
        float_values = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
        int_df = pd.DataFrame({"values": int_values, "color": ["a"] * 6})
        float_df = pd.DataFrame({"values": float_values, "color": ["a"] * 6})

        # pylint: disable-next=protected-access
        int_area = plot_base._histogram_from_df(int_df, "a", 1.0, (1, 6))
        # pylint: disable-next=protected-access
        float_area = plot_base._histogram_from_df(float_df, "a", 1.0, (1.5, 6.5))

        expected_int = get_histogram(int_values, 1.0, (1, 6), epsilon=1)
        expected_float = get_histogram(float_values, 1.0, (1.5, 6.5), epsilon=None)
        np.testing.assert_array_equal(int_area.dimension_values("values"), expected_int[0])
        np.testing.assert_array_equal(float_area.dimension_values("values"), expected_float[0])


class TestMetricsPlotWrapper:
    """Tests for `pl.metrics_plot`."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, pn.GridSpec),
            (
                {
                    "column": ["CD3E", "CD8A"],
                    "basis": "var",
                    "kind": "bar",
                    "colorby": "columns",
                    "dynamic": False,
                },
                hv.Bars,
            ),
            ({"column": ["total_counts", "n_genes_by_counts"], "kind": "violin"}, hv.Layout),
        ],
        ids=["dynamic", "static", "layout"],
    )
    def test_wrapper_returns_rendered_output_when_called(
        self, sdata_metrics, kwargs, expected
    ):
        """The wrapper returns the plot's rendered output, drawable by bokeh."""
        out = pl.metrics_plot(sdata_metrics, "test_rna", **kwargs)

        assert isinstance(out, expected)
        if isinstance(out, hv.core.Dimensioned):
            assert hv.renderer("bokeh").get_plot(out) is not None
