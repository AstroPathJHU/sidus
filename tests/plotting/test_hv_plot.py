"""Tests for the interactive HoloViews plotting wrappers."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest
from bokeh.models import Plot

from sidus.logging.exceptions import RatioPlotInputError
from sidus.plotting import metrics_plot, ratio_plot


class TestMetricsPlot:
    """Tests for `hv_plot.metrics_plot`."""

    @pytest.mark.parametrize(
        ("column", "size", "expected"),
        [
            ("total_counts", {}, [(800, 400)]),
            ("total_counts", {"width": 900, "height": 300}, [(900, 300)]),
            (["total_counts", "array_row"], {"width": 300, "height": 200}, [(300, 200)] * 2),
        ],
        ids=["panel-default", "panel", "layout"],
    )
    def test_figure_takes_size_when_requested(self, sdata_metrics, column, size, expected):
        """A requested size sizes each figure, in a layout too; no size gives 800x400."""
        plot = metrics_plot(sdata_metrics, kind="violin", column=column, **size)
        root = pn.panel(plot).get_root()

        assert [(fig.width, fig.height) for fig in root.select({"type": Plot})] == expected


class TestRatioPlot:
    """Tests for `hv_plot.ratio_plot`."""

    @pytest.mark.parametrize(
        ("size", "expected"),
        [({}, (700, 450)), ({"width": 500, "height": 300}, (500, 300))],
        ids=["default", "sized"],
    )
    def test_panel_figure_takes_size_when_requested(self, ratio_counts, size, expected):
        """A requested size sizes the figure; no size gives 700x450."""
        plot = ratio_plot(ratio_counts, **size)
        root = pn.panel(plot).get_root()

        assert [(fig.width, fig.height) for fig in root.select({"type": Plot})] == [expected]

    def test_static_plot_is_the_overlay(self, ratio_counts):
        """``dynamic=False`` returns the graph without widgets."""
        plot = ratio_plot(ratio_counts, ("MANA", "tumor"), ("CD8", "tumor"), dynamic=False)

        assert isinstance(plot, hv.Overlay)

    def test_static_plot_shows_odds_when_asked(self, ratio_counts):
        """``odds=True`` labels the axis with the odds of MANA against the other CD8 cells."""
        plot = ratio_plot(
            ratio_counts, ("MANA", "tumor"), ("CD8", "tumor"), odds=True, dynamic=False
        )

        ylabel = hv.Store.lookup_options("bokeh", plot, "plot").kwargs["ylabel"]
        assert ylabel.endswith(": rest of CD8 in tumor (odds)")

    def test_interactive_plot_refuses_terms(self, ratio_counts):
        """The interactive plot picks the ratio with its widgets, so terms raise."""
        with pytest.raises(RatioPlotInputError, match="choose the ratio of a static plot"):
            ratio_plot(ratio_counts, ("MANA", "tumor"))

    def test_clinical_data_adds_the_survival_graph_below(self, ratio_counts):
        """With clinical data and endpoints, the static plot is a layout of three graphs."""
        clinical = pd.DataFrame(
            {"months": [10, 20, 30, 40], "recurred": [1, 0, 1, 0]}, index=list("abcd")
        )

        plot = ratio_plot(
            ratio_counts,
            ("MANA", "tumor"),
            ("CD8", "tumor"),
            clinical=clinical,
            endpoints={"RFS": ("months", "recurred")},
            dynamic=False,
        )

        assert isinstance(plot, hv.Layout)
        assert len(plot) == 3
