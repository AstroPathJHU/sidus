"""Image Style classes and related utilities for spatial plotting."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import dask.array as da
import numpy as np
from matplotlib.colors import Colormap

from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._rasters import RasterRenderer, RasterRendererFactory, RasterStyle
from sidus.tools._colors import ColorTransform
from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._images import ImageHandler


@dataclass(repr=False)
class ImageStyle(RasterStyle):
    """Style for image display in spatial plots.

    Previous defaults:

        - fig_kwargs = dict(kwargs["fig_kwargs"])
        - fig_kwargs.setdefault("facecolor", "black")
        - imshow_kwargs.setdefault("yincrease", None)
        - imshow_kwargs.setdefault("interpolation", "antialiased")
    """

    cmap: str | Colormap | None = None
    """
    Colormap for displaying images.
    """
    ctransform: str | Callable | None = "asinh"
    """
    Color transformation to apply to images.
    """
    ctransform_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for color transformation.
    """
    channels: str | int | Sequence[str | int] | None = None
    """
    Channel or channels to select from image elements before display.
    """
    gamma: float | Sequence = 1.0
    """
    Gamma correction factor applied to the image after scaling.
    """
    linear_width: float = 1.0
    """
    Effective width of the linear region around zero for asinh transformation.
    """
    clip: bool = True
    """
    Whether to clip the output of the color transformation to [0, 255].
    """


class ImageRenderer(RasterRenderer):
    """Image renderer for spatial plots."""

    style: ImageStyle

    def _display_image(self) -> np.ndarray | da.Array:
        """Return the image through the style's colour transform."""
        ctransform = ColorTransform(
            image=self.data,
            cmap=self.style.cmap,
            ctransform=self.style.ctransform,
            gamma=self.style.gamma,
            linear_width=self.style.linear_width,
            clip=self.style.clip,
            **self.style.ctransform_kwargs,
        )
        return ctransform.get_display_image()


class ImageRendererFactory(RasterRendererFactory):
    """Renderer factory for images in spatial plots.

    Gets the images at scales for the viewport and bounding box.

    Args:
        images: Image handler for the elements to render, or a request describing them.
        plot_context: Plot context holding the axes, viewport, and bbox.
        style: Image style each element's style is built over.
    """

    ELEMENT_TYPE = DataElementType.IMAGES
    STYLE = ImageStyle
    RENDERER = ImageRenderer

    style: ImageStyle

    def __init__(
        self,
        images: ImageHandler | ElementRequest,
        plot_context: PlotContext,
        style: ImageStyle,
    ) -> None:
        super().__init__(images, plot_context, style)

    def _query_kwargs(self) -> dict[str, Any]:
        """Query the style's channels at its resolved scale."""
        return {"channels": self.style.channels, "scale": self.style.scale}
