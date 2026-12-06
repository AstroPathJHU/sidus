"""Tests for the interactive HoloViews plotting wrappers."""

import panel as pn
import pytest
from bokeh.models import Plot

from sidus.plotting import metrics_plot


class TestMetricsPlot:
    """Tests for `hv_plot.metrics_plot`."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, [(800, 400)]),
            ({"width": None, "height": None}, [(800, 400)]),
            ({"width": 900, "height": 300}, [(900, 300)]),
            ({"dynamic": False}, [(800, 400)]),
            ({"dynamic": False, "width": 900, "height": 300}, [(900, 300)]),
            (
                {"column": ["total_counts", "n_genes_by_counts"], "width": 300, "height": 200},
                [(300, 200), (300, 200)],
            ),
        ],
        ids=["panel-default", "panel-none", "panel", "static-default", "static", "layout"],
    )
    def test_figure_takes_requested_size_when_rendered(self, sdata_metrics, kwargs, expected):
        """A named size sizes each figure on every path; no size, or ``None``, gives 800x400."""
        kwargs = {"column": "total_counts", **kwargs}
        root = pn.panel(metrics_plot(sdata_metrics, kind="violin", **kwargs)).get_root()

        assert [(plot.width, plot.height) for plot in root.select({"type": Plot})] == expected
