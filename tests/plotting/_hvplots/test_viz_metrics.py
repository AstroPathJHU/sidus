"""Tests for the HoloViews metrics plots."""

import holoviews as hv
import pandas as pd
import pytest

from sidus import plotting as pl
from sidus.plotting._hvplots import MetricsPlot


@pytest.fixture(autouse=True)
def setup():
    """Load the bokeh plotting backend."""
    pl.ensure_backend()


class TestMetricsPlotBase:
    """Tests for `viz_metrics.MetricsPlotBase`, through `MetricsPlot`."""

    def test_histogram_overlay_skips_color_when_it_has_no_rows(self, sdata_metrics):
        """A color with no rows in the frame draws no area."""
        plot = MetricsPlot(sdata_metrics)
        df = pd.DataFrame({"values": [1.0, 2.0, 3.0, 4.0], "color": ["a", "a", "b", "b"]})

        overlay = plot._render_histogram_overlay(  # pylint: disable=protected-access
            df, unique_colors=["a", "b", "empty"], colorby_id="color", cmap="Set1"
        )

        assert sorted(area.label for area in overlay) == ["A", "B"]

    def test_histogram_adds_last_bin_when_data_are_integer(self, sdata_metrics):
        """Integer data take an inclusive last bin; float data bin by ``step_size`` exactly."""
        columns = ["n_genes_by_counts", "total_counts"]
        layout = MetricsPlot(
            sdata_metrics, column=columns, kde=False, step_size=1, dynamic=False
        ).render_output()
        (int_area,), (float_area,) = layout

        assert list(int_area.dimension_values("Frequency")) == [2, 1, 1, 1, 1, 1, 0, 0, 1]
        assert len(float_area.dimension_values("Frequency")) == 70


class TestMetricsPlot:
    """Tests for `viz_metrics.MetricsPlot`."""

    @pytest.mark.parametrize(
        ("kwargs", "columns", "groupings"),
        [
            (
                {},
                ["n_genes_by_counts", "total_counts"],
                ["n_genes_by_counts", "total_counts", "array_row", "phenotype", "cell_id"],
            ),
            ({"basis": "var_columns"}, ["mean_counts"], ["gene_ids", "mean_counts"]),
        ],
        ids=["default-obs", "var-columns"],
    )
    def test_options_follow_basis_when_built(self, sdata_metrics, kwargs, columns, groupings):
        """The basis, obs by default, offers numeric columns (first selected) and groupings."""
        plot = MetricsPlot(sdata_metrics, **kwargs)

        assert plot.column.options == columns
        assert plot.column_value == columns[:1]
        assert plot.param.colorby.objects == ["None", "columns", *groupings]
        assert plot.param.groupby.objects == ["None", *groupings]

    @pytest.mark.parametrize(
        ("kwargs", "change", "expected"),
        [
            ({"column": "CD8A", "basis": "var"}, {"var_column": "gene_ids"}, ["ENSG1"]),
            (
                {"column": ["total_counts", "n_genes_by_counts"], "colorby": "columns"},
                {"colorby": "None"},
                ["total_counts"],
            ),
        ],
        ids=["var-column", "colorby-columns-off"],
    )
    def test_change_resets_column_when_dynamic(self, sdata_metrics, kwargs, change, expected):
        """A dynamic ``var_column`` or ``colorby`` change resets the selected column."""
        plot = MetricsPlot(sdata_metrics, **kwargs)
        plot.render_output()
        plot.param.update(**change)

        assert plot.column_value == expected

    def test_groups_filter_rendered_data_when_selected(self, sdata_metrics):
        """``groupby_groups`` keeps only the selected groups' rows in the graph."""
        groups = {"groupby": "phenotype", "groupby_groups": ["B"]}
        plot = MetricsPlot(sdata_metrics, column="total_counts", kind="violin", **groups)
        data = plot.render_graph().data

        expected = {"group": ["B", "B"], "values": [20.0, 50.0]}
        assert data[["group", "values"]].to_dict("list") == expected

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"colorby": "phenotype"}, {"color": ["B", "T", "Tumor"], "values": [35, 45, 55]}),
            (
                {"groupby": "phenotype", "agg_func": "sum"},
                {"group": ["B", "T", "Tumor"], "values": [70, 180, 110]},
            ),
            (
                {"colorby": "phenotype", "colorby_groups": ["B", "T"]},
                {"color": ["B", "T"], "values": [35, 45]},
            ),
            (
                {"column": ["CD8A", "CD3E"], "basis": "var", "colorby": "columns"},
                {"color": ["CD3E", "CD8A"], "values": [10.5, 11.5]},
            ),
            (
                {"groupby": "n_genes_by_counts"},
                {
                    "group": ["1", "2", "3", "4", "5", "6", "9"],
                    "values": [30, 70, 10, 30, 50, 80, 60],
                },
            ),
            (
                {"groupby": "phenotype", "colorby": "array_row"},
                {
                    "group": ["B", "B", "T", "T", "T", "T", "Tumor", "Tumor"],
                    "color": ["0", "2", "0", "1", "2", "3", "1", "3"],
                    "values": [20, 50, 10, 30, 60, 80, 40, 70],
                },
            ),
        ],
        ids=["colorby", "groupby-sum", "subset", "columns", "singletons", "grouped-colored"],
    )
    def test_bars_aggregate_per_group_when_kind_is_bar(self, sdata_metrics, kwargs, expected):
        """Bars hold the aggregate of each observed, selected group, and draw in bokeh."""
        kwargs = {"column": "total_counts", **kwargs}
        bars = MetricsPlot(sdata_metrics, kind="bar", dynamic=False, **kwargs).render_output()

        assert bars.data.to_dict("list") == expected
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

    def test_histogram_lays_out_overlay_per_group_when_grouped(self, sdata_metrics):
        """A grouped histogram renders one labelled overlay per group."""
        layout = MetricsPlot(
            sdata_metrics, column="total_counts", groupby="phenotype", dynamic=False
        ).render_output()

        labels = ["phenotype: B - ", "phenotype: T - ", "phenotype: Tumor - "]
        assert [overlay.label for overlay in layout] == labels

    @pytest.mark.parametrize(
        ("kwargs", "titles"),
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
    def test_layout_splits_tables_or_columns_when_several(self, sdata_metrics, kwargs, titles):
        """Several tables or columns render as a layout titled by column, labelled by table."""
        layout = MetricsPlot(sdata_metrics, **kwargs).render_output()

        assert [(plot.group, plot.label) for plot in layout] == titles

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
        [("histogram", hv.Overlay), ("violin", hv.Violin)],
        ids=["histogram", "violin"],
    )
    def test_graph_renders_placeholder_when_no_column(self, sdata_metrics, kind, expected):
        """With no column selected, each kind renders its placeholder graph."""
        plot = MetricsPlot(sdata_metrics, kind=kind, dynamic=False)
        plot.column.value = []

        assert isinstance(plot.render_graph(), expected)


class TestMetricsPlotWrapper:
    """Tests for `pl.metrics_plot`."""

    def test_wrapper_forwards_options_when_called(self, sdata_metrics):
        """The wrapper forwards its options to the plot and returns the rendered output."""
        options = {"basis": "var", "kind": "bar", "colorby": "columns", "dynamic": False}
        bars = pl.metrics_plot(sdata_metrics, "test_rna", ["CD3E", "CD8A"], **options)

        assert bars.data.to_dict("list") == {"color": ["CD3E", "CD8A"], "values": [10.5, 11.5]}
