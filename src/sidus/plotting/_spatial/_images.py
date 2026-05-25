"""
Image Style classes and related utilities for spatial plotting.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from matplotlib.colors import Colormap

from sidus.plotting._spatial._base_styles import SpatialStyleBase, PlotContext
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.image_utils import ImageProperties
from sidus.tools.sdata_utils import BBox


@dataclass
class ImageStyle(SpatialStyleBase):
    """
    Style for image display in spatial plots.

    Previous defaults:

        - fig_kwargs = dict(kwargs["fig_kwargs"])
        - fig_kwargs.setdefault("facecolor", "black")
        - imshow_kwargs.setdefault("yincrease", None)
        - imshow_kwargs.setdefault("interpolation", "antialiased")
    """

    imvisible: bool = True
    """
    Whether to make images invisible (for use as spatial context).
    """
    cmap: str | Colormap | None = None
    """
    Colormap for displaying images.
    """
    ctransform: str | Callable | None = None
    """
    Color transformation to apply to images.
    """
    ctransform_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for color transformation.
    """
    scale: str | int | None = None
    """
    Scale level in image DataTree to plot.
    """
    axes_visible: bool = False
    """
    Whether to display axes when plotting images.
    """
    imshow_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments passed to :func:`matplotlib.axes.Axes.imshow`.
    """

    def scale_from_bbox_and_axes(
        self, scales: list[str], plot_context: PlotContext
    ) -> int:
        """
        Get the best resolution provided a bounding box and viewport size

        The viewport size, found by the hxw and dpi, best size around 1024x1024

        The bbox is transformed to the coordinate system. Then spacing is used
        to determine the best scale. note, could also transform the bbox to
        each scale and find the best fit. This is simpler, but assumes spacing
        is the only difference between scales.
        """
        #
        bbox: BBox = plot_context.context.bbox
        #
        viewport_size = plot_context.viewport_size
        scale = None
        #
        for scale in scales:
            if scale == "/":
                continue
            props = ImageProperties.from_spatial_image(self.data[scale].image)
            spacing = props.spacing
            #
            extents = (
                (bbox.ymax - bbox.ymin) / spacing[0],
                (bbox.xmax - bbox.xmin) / spacing[1],
            )
            #
            if extents[0] < viewport_size[0] or extents[1] < viewport_size[1]:
                return scale
        #
        return scale


class ImageRenderer:
    """
    Renderer for images in spatial plots.

    Gets the images at scales for the viewport and bounding box
    Color transform all images
    """

    def __init__(
        self,
        image_handler: ImageHandler,
        context: PlotContext,
        style: ImageStyle,
    ):
        self.ihandler = image_handler
        self.context = context
        self.style = style
