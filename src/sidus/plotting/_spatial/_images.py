"""Image Style classes and related utilities for spatial plotting."""

from collections.abc import Callable, Sequence
from dataclasses import InitVar, dataclass, field
from typing import Any

import numpy as np
from matplotlib.colors import Colormap
from spatialdata.transformations import get_transformation
from xarray import DataTree

from sidus.plotting._spatial._base_styles import PlotContext, SpatialStyleBase
from sidus.tools._colors import ColorTransform
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._elements import ElementRequest, ImagesElement
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._images import ImageHandler
from sidus.utils.image_utils import ImageProperties


@dataclass(repr=False)
class ImageStyle(SpatialStyleBase):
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
    scale: str | int | None = None
    """
    Scale level in image DataTree to plot.
    """
    channels: str | int | Sequence[str | int] | None = None
    """
    Channel or channels to select from image elements before display.
    """
    origin: str = "upper"
    """
    Origin for image display, passed to imshow. 'upper' or 'lower'.
    """
    gamma: float | Sequence = 1.0
    """
    Gamma correction factor applied to the image after scaling.
    """
    linear_width: InitVar[float] = 255.0
    """
    Effective width of the linear region around zero for asinh transformation.
    """
    scaling: InitVar[float] = 1.0
    """
    Overall scaling factor applied to the image after asinh transformation.
    """
    clip: InitVar[bool] = True
    """
    Whether to clip the output of the color transformation to [0, 255].
    """

    def __post_init__(self, linear_width: float, scaling: float, clip: bool) -> None:
        self.ctransform_kwargs = {
            "linear_width": linear_width,
            "scaling": scaling,
            "clip": clip,
            **self.ctransform_kwargs,
        }

    def scale_from_bbox_and_axes(self, scales: list[str], plot_context: PlotContext) -> str:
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
    """Image renderer for spatial plots.

    Args:
        style: ImageStyle object containing display configurations.
        element_id: ID of the image element to render.
        plot_context: PlotContext providing axes and coordinate system info.
        scale: Optional scale level to use for rendering the image.
    """

    def __init__(
        self,
        style: ImageStyle,
        element_id: str,
        plot_context: PlotContext,
        scale: str | None = None,
    ) -> None:
        self.style = style
        self.plot_context = plot_context
        self.element_id = element_id
        self.scale = scale

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:  # noqa: FBT001
        """Return a detailed string representation of this element."""
        #
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        p.text(f"{self.__class__.__name__}:")
        #
        with p.indent(4):
            p.breakable()
            p.text("|- ")
            p.pretty(self.style)
            p.breakable()
            p.text("|- scale: ")
            p.pretty(self.scale)
            p.breakable()
            p.text(f"|- extent: {self.extent_from_center_coords()}")

    def extent_from_center_coords(self) -> list[float]:
        """Calculate the extent for imshow from center coordinates."""
        x = self.style.data.coords["x"].values
        y = self.style.data.coords["y"].values
        #
        x = np.asarray(x)
        y = np.asarray(y)

        dx = np.median(np.diff(x))
        dy = np.median(np.diff(y))

        left = x[0] - dx / 2
        right = x[-1] + dx / 2

        bottom = y[-1] + dy / 2
        top = y[0] - dy / 2

        if self.style.origin == "upper":
            return [left, right, bottom, top]
        if self.style.origin == "lower":
            return [left, right, top, bottom]
        origin_error_msg = f"Invalid origin '{self.style.origin}'. Must be 'upper' or 'lower'."
        raise ValueError(origin_error_msg)

    def render(self) -> None:
        """Render the image using the current style and plot context."""
        ctransform = ColorTransform(
            image=self.style.data,
            cmap=self.style.cmap,
            ctransform=self.style.ctransform,
            gamma=self.style.gamma,
            ctransform_kwargs=self.style.ctransform_kwargs,
        )
        rgb_image = ctransform.get_display_image()
        #
        extent = self.extent_from_center_coords()
        #
        self.plot_context.ax.imshow(
            rgb_image,
            extent=extent,
            origin=self.style.origin,
            **self.style.kwargs,
        )
        # this ensures that the axes don't change when shapes are added later.
        self.plot_context.ax.set_xlim(extent[0], extent[1])
        self.plot_context.ax.set_ylim(extent[2], extent[3])


class ImageRendererFactory:
    """Renderer factory for images in spatial plots.

    Gets the images at scales for the viewport and bounding box
    """

    def __init__(
        self,
        images: ImageHandler | ElementRequest,
        plot_context: PlotContext,
        style: ImageStyle,
    ) -> None:
        self.images = images
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    def update_style(self, element_id: str, image_data: DataTree | None = None) -> None:
        """Update style and optionally re-resolve image properties."""
        if isinstance(self.images, ElementRequest):
            image_element = ImagesElement.from_inputs(
                element_type=DataElementType.IMAGES,
                element_id=element_id,
                sampleid=self.images.sampleid,
                name=self.images.name,
                **self.images.kwargs,
            )
        else:
            image_element = self.images.get_element(element_id, as_object=False)
            image_data = self.images.get_element(element_id)
        #
        self.style = ImageStyle.from_element(image_data, image_element, self._init_style)

    def get_scale(self) -> str:
        """Get the appropriate scale for the image element."""
        if not isinstance(self.style.data, DataTree):
            return None
        scales = list(self.style.data.groups)
        return self.style.scale_from_bbox_and_axes(scales, self.plot_context)

    def resolve_renderer(self, element_id: str, image_data: DataTree | None = None) -> None:
        """Render one image element onto the provided axis."""
        self.update_style(element_id, image_data)
        scale = self.get_scale()
        #
        self.style.data = self.images.get_image(
            element_id=element_id,
            channels=self.style.channels,
            scale=scale,
            coordinate_system=self.plot_context.context.coordinate_system,
            bbox=self.plot_context.context.bbox,
        )
        return ImageRenderer(
            style=self.style,
            element_id=element_id,
            plot_context=self.plot_context,
            scale=scale,
        )
