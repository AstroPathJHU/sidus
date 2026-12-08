"""Tests for the interactive HoloViews plotting wrappers."""

import panel as pn
import pytest
from bokeh.models import Plot

from sidus.plotting import metrics_plot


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
