"""Exceptions for plotting in sidus."""

from sidus.logging.exceptions._base_exceptions import SidusValueError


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
    """Raised when an opacity falls outside ``[0, 1]``, or outside datashader's dual scale.

    ``dual_scale`` selects the dual scale, which reads a fraction up to ``1`` or a datashader
    value up to ``255``.
    """

    UNIT_RANGE = "'%s' must be an opacity in [0, 1]. Got %r."
    DUAL_SCALE_RANGE = (
        "'%s' must be an opacity fraction up to 1.0, or a datashader "
        "value in (1, 255]. Got %r."
    )

    def __init__(self, name: str, value: float, *, dual_scale: bool = False) -> None:
        msg = self.DUAL_SCALE_RANGE if dual_scale else self.UNIT_RANGE
        super().__init__(msg, name, value)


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
    """Raised when a bbox crops an image to fewer than 2 pixels along an axis."""

    IMAGE_CROP_TOO_SMALL = (
        "Cropped image was too small. The BBox must crop image "
        "to at least 2 pixels along both axes. Got: x:%r, y:%r."
    )

    def __init__(self, x_len: int, y_len: int) -> None:
        super().__init__(self.IMAGE_CROP_TOO_SMALL, x_len, y_len)
