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
    """Raised when an opacity is outside its valid range.

    Raised under the following conditions:
        - An opacity is outside ``[0, 1]``.
        - A datashader opacity is neither a fraction up to ``1`` nor a value in ``(1, 255]``.
    """

    UNIT_RANGE = "'%s' must be an opacity in [0, 1]. Got %r."
    DUAL_SCALE_RANGE = (
        "'%s' must be an opacity fraction up to 1.0, or a datashader "
        "value in (1, 255]. Got %r."
    )


class AlphaOrderError(SidusValueError):
    """Raised when a datashader minimum opacity exceeds the maximum opacity."""

    ALPHA_ORDER = (
        "'min_alpha' must not exceed 'alpha' on datashader's opacity scale, or denser "
        "pixels render more transparent. Got min_alpha=%r and alpha=%r; lower "
        "'min_alpha' or raise 'alpha'."
    )

    def __init__(self, min_alpha: int, alpha: int) -> None:
        super().__init__(self.ALPHA_ORDER, min_alpha, alpha)


class PlotBackendError(SidusValueError):
    """Raised when an element type cannot be drawn with the requested backend."""

    POINTS_GEOPANDAS = (
        "Points draw only with datashader; got backend=%r. To draw them with geopandas, "
        "pass them as a shapes element, such as circles, through 'shapes'."
    )


class ColorMapError(SidusValueError):
    """Raised when a colormap cannot be resolved or cannot color a label image.

    Raised under the following conditions:
        - A colormap name is in neither the matplotlib nor the colorcet registry.
        - A label image's ``cmap`` mapping names the unlabeled id ``0``.
        - A label image's ``cmap`` holds no colors.
        - A label image's ``cmap`` holds a missing color, ``None`` or NaN.
    """

    UNKNOWN_NAME = "Unknown colormap=%r"
    UNLABELED_KEY = "Id 0 is unlabeled and never drawn; a 'cmap' mapping cannot name it."
    EMPTY_CMAP = "'cmap' %r holds no colors, so no label id could be drawn."
    MISSING_COLOR = "'cmap' %r holds a missing color (None or NaN), which cannot be drawn."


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


class StyleHelpError(SidusValueError):
    """Raised when :func:`~.style_help` is asked for a name or key no keyword takes.

    Raised under the following conditions:
        - The name is neither a :class:`~.SpatialPlot` keyword nor its short word.
        - The key is not one the keyword's styles declare.
        - A key is given without a name.
    """

    UNKNOWN_NAME = "Unknown style name %r; valid names are %s."
    UNKNOWN_KEY = "%s takes no key %r; valid keys are %s."
    KEY_WITHOUT_NAME = (
        "Key %r needs the name of the keyword that takes it; valid names are %s."
    )


class PlotTableNameError(SidusValueError):
    """Raised when a requested plot table is not among the SpatialData tables."""

    PLOT_TABLE_NAME = "Table %r is not in the SpatialData object; available tables are %s."

    def __init__(self, table_name: str, tables: list[str]) -> None:
        super().__init__(self.PLOT_TABLE_NAME, table_name, tables)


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
