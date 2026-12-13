"""Tests for saving HoloViews and Panel plots as PNG images."""

import importlib.util
import shutil
import sys
from pathlib import Path
from types import ModuleType

import holoviews as hv
import numpy as np
import panel as pn
import pytest
from PIL import Image

from sidus.logging.exceptions import PlotExportError, SidusTypeError
from sidus.plotting import ensure_backend, metrics_plot, save_plot

_HAS_CHROME = Path("/Applications/Google Chrome.app").exists() or any(
    shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser")
)
_HAS_SELENIUM = importlib.util.find_spec("selenium") is not None


class TestSavePlot:
    """Tests for `hv_save.save_plot`."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the bokeh plotting backend."""
        ensure_backend()

    @pytest.fixture
    def screenshot(self, mocker):
        """Stand in the browser screenshot with a 40 x 20 red image; returns the double."""
        image = Image.new("RGBA", (40, 20), (255, 0, 0, 255))
        return mocker.patch("panel.io.save.get_screenshot_as_png", return_value=image)

    @pytest.fixture
    def chrome(self, mocker):
        """Stand in selenium's Chrome driver class; returns the double."""
        chrome = mocker.Mock()
        webdriver = ModuleType("selenium.webdriver")
        webdriver.ChromeOptions, webdriver.Chrome = mocker.Mock(), chrome
        common = ModuleType("selenium.common")
        common.WebDriverException = type("WebDriverException", (Exception,), {})
        selenium = ModuleType("selenium")
        selenium.webdriver, selenium.common = webdriver, common
        modules = {"selenium": selenium, "selenium.webdriver": webdriver}
        mocker.patch.dict(sys.modules, {**modules, "selenium.common": common})
        return chrome

    @pytest.fixture
    def caller_driver(self, mocker):
        """Set a driver double on `pn.state.webdriver` for the test, then unset it."""
        pn.state.webdriver = mocker.Mock()
        yield pn.state.webdriver
        pn.state.webdriver = None

    @pytest.mark.parametrize("dynamic", [True, False], ids=["panel", "static"])
    def test_writes_png_when_plot_is_wrapper_output(
        self, sdata_metrics, chrome, screenshot, tmp_path, dynamic
    ):
        """Each `metrics_plot` output is written as the PNG of a driver created and quit."""
        plot = metrics_plot(sdata_metrics, "test_rna", column="total_counts", dynamic=dynamic)
        path = tmp_path / "plot.png"

        save_plot(plot, path)

        expected = np.asarray(screenshot.return_value)
        with Image.open(path) as saved:
            np.testing.assert_array_equal(np.asarray(saved), expected)
        assert screenshot.call_args.kwargs["driver"] is chrome.return_value
        chrome.return_value.quit.assert_called_once_with()
        assert pn.state.webdriver is None

    @pytest.mark.usefixtures("chrome")
    def test_keeps_caller_driver_when_webdriver_set(self, caller_driver, screenshot, tmp_path):
        """A driver the caller set renders the plot and stays open and set."""
        save_plot(hv.Curve([1, 3, 2]), tmp_path / "plot.png")

        assert screenshot.call_args.kwargs["driver"] is caller_driver
        assert pn.state.webdriver is caller_driver
        caller_driver.quit.assert_not_called()

    def test_quits_created_driver_when_save_fails(self, chrome, screenshot, tmp_path):
        """A driver created for the save is quit and unset when the save fails."""
        screenshot.side_effect = RuntimeError("render failed")

        with pytest.raises(RuntimeError, match="render failed"):
            save_plot(hv.Curve([1, 3, 2]), tmp_path / "plot.png")

        chrome.return_value.quit.assert_called_once_with()
        assert pn.state.webdriver is None

    def test_raises_export_error_when_selenium_missing(self, mocker, tmp_path):
        """Without selenium installed the save names the package to install."""
        mocker.patch.dict(sys.modules, {"selenium": None})

        with pytest.raises(PlotExportError, match="requires the 'selenium' package"):
            save_plot(hv.Curve([1, 3, 2]), tmp_path / "plot.png")

    def test_raises_export_error_when_browser_fails_to_start(self, chrome, tmp_path):
        """A browser selenium cannot start fails the save, naming the browser to install."""
        chrome.side_effect = sys.modules["selenium.common"].WebDriverException("no chrome")

        with pytest.raises(PlotExportError, match="requires Google Chrome"):
            save_plot(hv.Curve([1, 3, 2]), tmp_path / "plot.png")

    def test_raises_type_error_when_plot_unsupported(self, sdata_metrics, tmp_path):
        """An object that is neither a Panel nor a HoloViews object is rejected."""
        with pytest.raises(SidusTypeError, match="Invalid input type for 'plot'"):
            save_plot(sdata_metrics, tmp_path / "plot.png")

    @pytest.mark.slow
    @pytest.mark.skipif(not (_HAS_SELENIUM and _HAS_CHROME), reason="needs selenium, Chrome")
    def test_png_spans_whole_panel_when_wider_than_window(self, sdata_metrics, tmp_path):
        """A widget panel wider than the browser window is saved whole, on white."""
        size = {"width": 900, "height": 300}
        plot = metrics_plot(sdata_metrics, "test_rna", column="total_counts", **size)
        path = tmp_path / "plot.png"

        save_plot(plot, path)

        with Image.open(path) as saved:
            assert saved.width > size["width"]
            assert saved.height >= size["height"]
            assert saved.convert("RGB").getpixel((saved.width - 1, 0)) == (255, 255, 255)
