"""Image Style classes and related utilities for spatial plotting."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from matplotlib.colors import Colormap
from spatialdata.transformations import get_transformation
from xarray import DataTree

from sidus.plotting._spatial._base_styles import PlotContext, SpatialStyleBase
from sidus.shared.utils.image_utils import ImageProperties
from sidus.tools._colors import ColorTransform
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    ImagesElement,
)
from sidus.tools.handlers._images import ImageHandler


@dataclass(repr=False)
class ImageStyle(SpatialStyleBase):
    """Style for image display in spatial plots.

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
        """Get the best resolution provided a bounding box and viewport size.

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
            bbox_internal_error_msg = (
                "Bounding box should be provided in plot context for scale "
                "determination, but it is None. This should have been "
                "resolved in plot context before rendering images. Internal "
                "error if bbox is None at this stage."
            )
            raise ValueError(bbox_internal_error_msg)
        tform = get_transformation(
            self.data,
            to_coordinate_system=plot_context.context.coordinate_system,
        )
        bbox = transform_bbox(bbox, tform, inverse=True)
        #
        viewport_size = plot_context.viewport_size
        scale = None
        #
        for scale in scales:
            if scale == "/":
                continue
            props = ImageProperties.from_spatial_image(self.data[scale].image)
            #
            extents = (
                (bbox.ymax - bbox.ymin) / props.spacing[0],
                (bbox.xmax - bbox.xmin) / props.spacing[1],
            )
            #
            if extents[0] < viewport_size[0] or extents[1] < viewport_size[1]:
                return scale
        #
        return scale


class ImageRenderer:
    """Renderer for images in spatial plots.

    Gets the images at scales for the viewport and bounding box
    Color transform all images
    """

    def __init__(
        self,
        images: ImageHandler | ElementRequest,
        plot_context: PlotContext,
        style: ImageStyle,
    ):
        self.images = images
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    def update_style(self, element_id: str, image_data: DataTree | None = None):
        """Update style and optionally re-resolve image properties."""
        if isinstance(self.images, ElementRequest):
            image_element = ImagesElement.from_request(
                element_id, DataElementType.IMAGES, self.images
            )
        else:
            image_element = self.images.get_element(element_id, as_object=False)
            image_data = self.images.get_element(element_id)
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

    @staticmethod
    def extent_from_center_coords(x, y, origin="upper"):
        """Calculate the extent for imshow from center coordinates."""
        x = np.asarray(x)
        y = np.asarray(y)

        dx = np.median(np.diff(x))
        dy = np.median(np.diff(y))

        left = x[0] - dx / 2
        right = x[-1] + dx / 2

        bottom = y[-1] + dy / 2
        top = y[0] - dy / 2

        if origin == "upper":
            return [left, right, bottom, top]
        if origin == "lower":
            return [left, right, top, bottom]
        origin_error_msg = (
            f"Invalid origin '{origin}'. Must be 'upper' or 'lower'."
        )
        raise ValueError(origin_error_msg)

    def render_image(
        self, element_id: str, image_data: DataTree | None = None
    ) -> None:
        """Render one image element onto the provided axis."""
        self.update_style(element_id, image_data)
        scale = self.get_scale()
        #
        image = self.images.get_image(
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
        #
        x = image.coords["x"].values
        y = image.coords["y"].values
        extent = self.extent_from_center_coords(x, y, origin="upper")
        #
        self.plot_context.ax.imshow(
            rgb_image, extent=extent, origin="upper", **self.style.kwargs
        )
        #
