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

    A label image (segmentation mask) is an integer raster of instance ids; id ``0`` is
    unlabeled and stays transparent. Nearest-neighbour interpolation is the default. A coarse
    scale of a multiscale label image can drop small objects.

    Raises:
        :class:`~.SidusTypeError`: If ``cmap`` is a DataFrame or another unsupported form, or
            a mapping key is not an integer id.
        :class:`~.SidusValueError`: If ``cmap`` is an unknown colormap name, holds no
            colors, or maps id ``0``, or if ``alpha`` lies outside ``[0, 1]``.
    """

    cmap: str | Colormap | Sequence[ColorType] | Mapping[int, ColorType] | None = None
    """
    Colors for the label ids, given as a matplotlib or colorcet colormap name, a
    :class:`~matplotlib.colors.Colormap`, a list of colors, or a mapping from nonzero
    integer id to color. A name, colormap, or list of ``n`` colors cycles over the ids, so
    id ``k`` takes color ``(k - 1) % n`` on every show, in every crop, and in every sample.
    A mapping colors only the ids it names; every other id is transparent. ``None`` uses the
    glasbey palette.
    """
    alpha: float = 0.5
    """
    Opacity of every labeled pixel, in ``[0, 1]``. It replaces any opacity a color in
    ``cmap`` or ``color`` carries.
    """
    color: ColorType | None = None
    """
    One color for every labeled pixel. Takes precedence over ``cmap``.
    """

    def __post_init__(self) -> None:
        """Validate ``cmap``, ``color``, and ``alpha`` before any label image is read."""
        validate_labels_cmap(self.cmap, color=self.color)
        if not 0 <= self.alpha <= 1:
            raise AlphaRangeError(name="alpha", value=self.alpha)

    def to_kwargs(self) -> dict[str, Any]:
        """Return the :meth:`~matplotlib.axes.Axes.imshow` keywords.

        Interpolation is nearest-neighbour unless ``kwargs`` sets it.
        """
        return {"interpolation": SpatialPlotDefaults.LABELS_INTERPOLATION, **self.kwargs}


class LabelsRenderer(RasterRenderer):
    """Renderer that draws a label image in RGBA with the style's opacity."""

    style: LabelsStyle

    def _display_image(self) -> da.Array:
        """Return the label image as RGBA through the labels color transform."""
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
        """Return the ``scale`` keyword of the style."""
        return {"scale": self.style.scale}
