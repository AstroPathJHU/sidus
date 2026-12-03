"""Label image style, renderer, and renderer factory for spatial plots."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import dask.array as da
from matplotlib.colors import Colormap
from matplotlib.typing import ColorType

from sidus.logging.exceptions import AlphaRangeError
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._rasters import RasterRenderer, RasterRendererFactory, RasterStyle
from sidus.shared._constants.plotconst import SpatialPlotDefaults
from sidus.tools._colors import LabelsColorTransform, validate_labels_cmap
from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._labels import LabelsHandler


@dataclass(repr=False)
class LabelsStyle(RasterStyle):
    """Style for label image display in spatial plots.

    A label image (segmentation mask) is an integer raster of instance ids. Each id draws in
    one colour, and pixels holding id ``0`` are unlabeled and never drawn, so the layers
    beneath show through. Label images draw with nearest-neighbour interpolation unless an
    ``interpolation`` keyword is given. A coarse scale of a multiscale label image can drop
    small objects.

    Raises:
        :class:`~.SidusTypeError`: If ``cmap`` is a DataFrame or another unsupported form, or
            a mapping key is not an integer id.
        :class:`~.SidusValueError`: If ``cmap`` is an unknown colormap name, holds no
            colours, or maps id ``0``, or if ``alpha`` lies outside ``[0, 1]``.
    """

    cmap: str | Colormap | Sequence[ColorType] | Mapping[int, ColorType] | None = None
    """
    Colours for the label ids: a matplotlib or colorcet colormap name, a
    :class:`~matplotlib.colors.Colormap`, a list of colours, or a mapping from integer id to
    colour. A name, colormap, or list of ``n`` colours cycles over the ids, so id ``k`` takes
    colour ``(k - 1) % n`` on every show, in every crop, and in every sample. A mapping
    draws only the ids it names and leaves every other id unlabeled, which highlights a
    chosen set of ids; it may not name ``0``. ``None`` uses the glasbey palette.
    """
    alpha: float = 0.5
    """
    Opacity of every labeled pixel, in ``[0, 1]``. Opacity carried by a colour in ``cmap``
    or ``color`` is ignored.
    """
    color: ColorType | None = None
    """
    One colour for every labeled pixel. Takes precedence over ``cmap``.
    """

    def __post_init__(self) -> None:
        """Validate ``cmap``, ``color``, and ``alpha`` before any label image is read."""
        validate_labels_cmap(self.cmap, color=self.color)
        if not 0 <= self.alpha <= 1:
            raise AlphaRangeError(
                name="alpha", value=self.alpha, msg=AlphaRangeError.UNIT_RANGE
            )

    def to_kwargs(self) -> dict[str, Any]:
        """Return the ``imshow`` keywords over a nearest-neighbour ``interpolation``."""
        return {"interpolation": SpatialPlotDefaults.LABELS_INTERPOLATION, **self.kwargs}


class LabelsRenderer(RasterRenderer):
    """Label image renderer for spatial plots; opacity lives in the display image."""

    style: LabelsStyle

    def _display_image(self) -> da.Array:
        """Return the label image as RGBA through the labels colour transform."""
        ctransform = LabelsColorTransform(
            self.data, cmap=self.style.cmap, color=self.style.color, alpha=self.style.alpha
        )
        return ctransform.get_display_image()


class LabelsRendererFactory(RasterRendererFactory):
    """Renderer factory for label images in spatial plots.

    Args:
        labels: Labels handler for the elements to render, or a request describing them.
        plot_context: Plot context holding the axes, viewport, and bbox.
        style: Labels style each element's style is built over.
    """

    ELEMENT_TYPE = DataElementType.LABELS
    STYLE = LabelsStyle
    RENDERER = LabelsRenderer

    style: LabelsStyle

    def __init__(
        self,
        labels: LabelsHandler | ElementRequest,
        plot_context: PlotContext,
        style: LabelsStyle,
    ) -> None:
        super().__init__(labels, plot_context, style)

    def _query_kwargs(self) -> dict[str, Any]:
        """Query the label image at the style's resolved scale."""
        return {"scale": self.style.scale}
