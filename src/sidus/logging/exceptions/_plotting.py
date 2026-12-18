"""Exceptions for plotting in sidus."""

from typing import Any

from sidus.logging.exceptions._base_exceptions import SidusValueError
from sidus.shared._constants.plotconst import SpatialPlotDefaults


class AxesInputError(SidusValueError):
    """Raised when fig_kwargs and an existing ax are both passed to SpatialPlot."""

    AXES_KWARG = (
        "fig_kwargs cannot be applied when an existing ax is passed "
        "to SpatialPlot. Set figure properties on ax.figure before "
        "calling show(), or omit ax and let SpatialPlot create the figure. "
        "Got args %r."
    )

    def __init__(self, base: tuple) -> None:
        super().__init__(self.AXES_KWARG, *base)


class AlphaRangeError(SidusValueError):
    """Raised when a datashader opacity value falls outside the supported range."""

    ALPHA_RANGE = (
        "'%s' must be an opacity fraction up to 1.0, or a datashader "
        "value in (1, 255]. Got %r."
    )

    def __init__(self, name: str, value: float) -> None:
        super().__init__(self.ALPHA_RANGE, name, value)


class AlphaOrderError(SidusValueError):
    """Raised when a datashader minimum opacity exceeds the maximum opacity."""

    ALPHA_ORDER = (
        "'min_alpha' must not exceed 'alpha' on datashader's opacity scale, or denser "
        "pixels render more transparent. Got min_alpha=%r and alpha=%r; lower "
        "'min_alpha' or raise 'alpha'."
    )

    def __init__(self, min_alpha: int, alpha: int) -> None:
        super().__init__(self.ALPHA_ORDER, min_alpha, alpha)


class SchemeNonNumericColumnError(SidusValueError):
    """Raised when ``scheme`` classification is requested on a non-numeric column."""

    SCHEME_NON_NUMERIC_COLUMN = (
        "Cannot classify column %r with scheme=%r: mapclassify requires a numeric column."
    )

    def __init__(self, column: str, scheme: str) -> None:
        super().__init__(self.SCHEME_NON_NUMERIC_COLUMN, column, scheme)


class ImageCropTooSmallError(SidusValueError):
    """Raised when a bbox crops an image below the minimum pixel count along an axis."""

    IMAGE_CROP_TOO_SMALL = (
        "The bbox (xmin=%s, xmax=%s, ymin=%s, ymax=%s) crops the image to %d x %d "
        "pixels (x by y); it must keep at least %d pixels along both axes. Widen the "
        "bbox along the short axis."
    )

    def __init__(self, bbox: Any, x_len: int, y_len: int) -> None:
        super().__init__(
            self.IMAGE_CROP_TOO_SMALL,
            bbox.xmin,
            bbox.xmax,
            bbox.ymin,
            bbox.ymax,
            x_len,
            y_len,
            SpatialPlotDefaults.MIN_EXTENT_PIXELS,
        )


class PlotTableNameError(SidusValueError):
    """Raised when a requested plot table is not among the SpatialData tables."""

    PLOT_TABLE_NAME = "Table %r is not in the SpatialData object; available tables are %s."

    def __init__(self, table_name: str, tables: list[str]) -> None:
        super().__init__(self.PLOT_TABLE_NAME, table_name, tables)


class RatioPlotInputError(SidusValueError):
    """Raised when the ratio plot cannot use its terms, clinical table, or endpoints.

    Raised for terms given to the interactive plot, for a clinical table without
    endpoints or endpoints without one, for an endpoint that is not a (time column, event
    column) pair, and for a chosen endpoint that is not one of the endpoints.
    """

    STATIC_TERMS = (
        "'numerator' and 'denominator' choose the ratio of a static plot (dynamic=False); "
        "the interactive plot chooses both with its widgets. Got %s."
    )
    NO_ENDPOINTS = (
        "'clinical' needs 'endpoints', a mapping of at least one endpoint name to (time "
        "column, event column); got %r."
    )
    NO_CLINICAL = "'endpoints' needs 'clinical', the table holding their columns."
    BAD_ENDPOINT = "Endpoint '%s' must be (time column, event column); got %r."
    UNKNOWN_ENDPOINT = "'%s' is not an endpoint; the endpoints are %s."


class PlotExportError(SidusValueError):
    """Raised when no browser is available to save a plot as a PNG image.

    Raised when selenium is not installed, or when selenium cannot start Chrome.
    """

    SELENIUM_MISSING = (
        "Saving a plot as PNG requires the 'selenium' package; install it with "
        "'pip install selenium'. Got %r."
    )
    BROWSER_MISSING = (
        "Saving a plot as PNG requires Google Chrome or Chromium, which selenium could not "
        "start; install Chrome, or set 'panel.state.webdriver' to a running driver. Got %s."
    )

    def __init__(self, error: Exception) -> None:
        msg = self.SELENIUM_MISSING if isinstance(error, ImportError) else self.BROWSER_MISSING
        super().__init__(msg, error)
