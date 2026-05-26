"""
Image Style classes and related utilities for spatial plotting.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from matplotlib.colors import Colormap
from xarray import DataTree

from sidus.plotting._spatial._base_styles import SpatialStyleBase, PlotContext
from sidus.tools._colors import ColorTransform
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.image_utils import ImageProperties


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
    ctransform: str | Callable | None = "asinh"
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
    channels: str | int | Sequence[str | int] | None = None
    """
    Channel or channels to select from image elements before display.
    """

    def scale_from_bbox_and_axes(
        self, scales: list[str], plot_context: PlotContext
    ) -> str:
        """
        Get the best resolution provided a bounding box and viewport size

        The viewport size, found by the hxw and dpi, best size around 1024x1024

        The bbox is transformed to the coordinate system. Then spacing is used
        to determine the best scale. note, could also transform the bbox to
        each scale and find the best fit. This is simpler, but assumes spacing
        is the only difference between scales.
        """
        #
        if self.scale is not None:
            return self.scale
        #
        bbox = plot_context.context.bbox
        if bbox is None:
            raise ValueError(
                "Bounding box should be resolved in plot context before "
                "rendering images. Internal error if bbox is None at this "
                "stage."
            )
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
        plot_context: PlotContext,
        style: ImageStyle,
    ):
        self.handler = image_handler
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    def update_style(self, element_id: str):
        """Update style and optionally re-resolve image properties."""
        image_element = self.handler.get_element(element_id, as_object=False)
        image_data = self.handler.get_element(element_id)
        #
        self.style = ImageStyle.from_element(
            image_data, image_element, self._init_style
        )

    def get_scale(self) -> str:
        """Get the appropriate scale for the image element."""
        if not isinstance(self.style.data, DataTree):
            return None
        scales = list(self.style.data.groups)
        return self.style.scale_from_bbox_and_axes(scales, self.plot_context)

    def render_image(self, element_id: str) -> None:
        """Render one image element onto the provided axis."""
        self.update_style(element_id)
        scale = self.get_scale()
        #
        image = self.handler.get_image(
            element_id=element_id,
            channels=self.style.channels,
            scale=scale,
            coordinate_system=self.plot_context.context.coordinate_system,
            bbox=self.plot_context.context.bbox,
        )
        #
        ctransform = ColorTransform(
            image=image,
            cmap=self.style.cmap,
            ctransform=self.style.ctransform,
            ctransform_kwargs=self.style.ctransform_kwargs,
        )
        rgb_image = ctransform.get_display_image()
        rgb_image = (
            rgb_image.compute() if hasattr(rgb_image, "compute") else rgb_image
        )
        #
        self.plot_context.ax.imshow(rgb_image, **self.style.kwargs)
        #
        bbox = self.plot_context.context.bbox
        if bbox.xmax > bbox.xmin:
            self.plot_context.ax.set_xlim((bbox.xmin, bbox.xmax))
        if bbox.ymax > bbox.ymin:
            self.plot_context.ax.set_ylim((bbox.ymax, bbox.ymin))
