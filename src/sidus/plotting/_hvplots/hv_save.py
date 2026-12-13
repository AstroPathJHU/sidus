"""Save interactive HoloViews and Panel plots as PNG images."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import holoviews as hv
import panel as pn
from panel.viewable import Viewable

from sidus.logging.exceptions import PlotExportError, SidusTypeError
from sidus.shared._constants.plotconst import SavePlotTemplates


def _headless_chrome() -> Any:
    """Start a headless Chrome whose driver selenium resolves."""
    try:
        # pylint: disable=import-outside-toplevel
        from selenium import webdriver
        from selenium.common import WebDriverException
    except ImportError as error:
        raise PlotExportError(error) from error
    #
    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    try:
        return webdriver.Chrome(options=options)  # pylint: disable=not-callable
    except WebDriverException as error:
        raise PlotExportError(error) from error


@contextmanager
def _webdriver() -> Generator[None, None, None]:
    """Hold `pn.state.webdriver` for one export, starting and quitting Chrome if unset."""
    if pn.state.webdriver is not None:
        yield
        return
    #
    driver = _headless_chrome()
    pn.state.webdriver = driver
    try:
        yield
    finally:
        pn.state.webdriver = None
        driver.quit()


def save_plot(plot: Viewable | hv.core.Dimensioned, filename: str | os.PathLike) -> None:
    """Save an interactive plot as a PNG image on a white background.

    Accepts what :func:`~.metrics_plot`, :func:`~.scatter_plot`, :func:`~.ranked_heatmap`
    and :func:`~.pca_heatmap` return: a Panel layout with widgets, a single HoloViews plot,
    or a HoloViews layout of several plots. The image shows the whole plot at its rendered
    size, with widgets drawn in their current state.

    Saving draws the plot in Google Chrome or Chromium through the ``selenium`` package, so
    both must be installed. A driver already set on ``panel.state.webdriver`` is used and
    left open.

    Args:
        plot: The plot to save.
        filename: The path of the PNG file to write.

    Raises:
        SidusTypeError: If ``plot`` is neither a Panel object nor a HoloViews object.
        PlotExportError: If ``selenium`` is not installed or cannot start Chrome.

    Example:
        .. code-block:: python

            import sidus.plotting as pl

            plot = pl.metrics_plot(sdata, "table", column="total_counts")
            pl.save_plot(plot, "imgs/qc.png")
    """
    if not isinstance(plot, Viewable | hv.core.Dimensioned):
        expected = ("plot", "a Panel or HoloViews object")
        raise SidusTypeError(*expected, plot)
    #
    with _webdriver():
        pn.panel(plot).save(
            filename, as_png=True, resources="inline", template=SavePlotTemplates.PAGE_TEMPLATE
        )
