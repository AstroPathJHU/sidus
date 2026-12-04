"""Image Style classes and related utilities for spatial plotting."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from matplotlib.colors import Colormap
from spatialdata.transformations import get_transformation
from xarray import DataArray, DataTree

from sidus.logging.exceptions import ImageCropTooSmallError
from sidus.plotting._spatial._base_render import SpatialPlotRenderer
from sidus.plotting._spatial._base_styles import PlotContext, SpatialStyleBase
from sidus.shared._constants.plotconst import SpatialPlotDefaults
from sidus.tools._colors import ColorTransform
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._elements import ElementRequest, ImagesElement
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._images import ImageHandler
from sidus.utils._images import ImageProperties
from sidus.utils._spatial import BBox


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

    def scale_from_extent_and_axes(self, data: DataTree, plot_context: PlotContext) -> str:
        """Get the best resolution provided a bounding box and viewport size.

        The viewport size, found by the hxw and dpi, best size around 1024x1024

        The extent is transformed to the coordinate system. Then spacing is used
        to determine the best scale. note, could also transform the extent to
        each scale and find the best fit. This is simpler, but assumes spacing
        is the only difference between scales.
        """
        #
        if self.scale is not None:
            return self.scale
        #
        bbox = plot_context.context.bounds
        if bbox is None:
            bbox_internal_error_msg = (
                "Bounding box should be provided in plot context for scale "
                "determination, but it is None. This should have been "
                "resolved in plot context before rendering images. Internal "
                "error if bbox is None at this stage."
            )
            raise ValueError(bbox_internal_error_msg)
        tform = get_transformation(
            data, to_coordinate_system=plot_context.context.coordinate_system
        )
        bbox = transform_bbox(bbox, tform, inverse=True)
        #
        viewport_size = plot_context.fig_style.viewport_size
        scale = None
        previous = None
        #
        for scale in list(data.groups):
            if scale == "/":
                continue
            props = ImageProperties.from_spatial_image(data[scale].image)
            #
            extents = (
                (bbox.ymax - bbox.ymin) / props.spacing[0],
                (bbox.xmax - bbox.xmin) / props.spacing[1],
            )
            #
            if extents[0] < viewport_size[0] or extents[1] < viewport_size[1]:
                return scale if previous is None else previous
            previous = scale
        #
        return scale if previous is None else previous


class ImageRenderer(SpatialPlotRenderer[DataArray, ImageStyle]):
    """Image renderer for spatial plots."""

    def _repr_details(self) -> Iterator[tuple[str, Any]]:
        yield "extent", self.extent_from_center_coords()

    def extent_from_center_coords(self) -> list[float]:
        """Calculate the extent for imshow from center coordinates.

        Image ``y`` coordinates ascend with row index, so row 0 sits at
        ``ymin``; the axes style maps that onto the configured origin.
        """
        x = np.asarray(self.data.coords["x"].values)
        y = np.asarray(self.data.coords["y"].values)
        if min(len(x), len(y)) < SpatialPlotDefaults.MIN_EXTENT_PIXELS:
            raise ImageCropTooSmallError(self.plot_context.context.bounds, len(x), len(y))

        dx = np.median(np.diff(x))
        dy = np.median(np.diff(y))

        xmin = x[0] - dx / 2
        xmax = x[-1] + dx / 2
        ymin = y[0] - dy / 2
        ymax = y[-1] + dy / 2
        bbox = BBox(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        return self.plot_context.axes_style.bounds_to_extent(bbox)

    def render(self) -> None:
        """Render the image using the current style and plot context."""
        extent = self.extent_from_center_coords()
        #
        ctransform = ColorTransform(
            image=self.data,
            cmap=self.style.cmap,
            ctransform=self.style.ctransform,
            gamma=self.style.gamma,
            linear_width=self.style.linear_width,
            clip=self.style.clip,
            **self.style.ctransform_kwargs,
        )
        rgb_image = ctransform.get_display_image()
        #
        self.plot_context.ax.imshow(
            rgb_image,
            extent=extent,
            origin=self.plot_context.axes_style.origin,
            **self.style.kwargs,
        )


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

    def update_style(self, element_id: str) -> None:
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
        #
        self.style = ImageStyle.from_element(image_element, self._init_style)

    def get_scale(self, data: DataTree | DataArray) -> None:
        """Get the appropriate scale for the image element."""
        if not isinstance(data, DataTree):
            return
        self.style.scale = self.style.scale_from_extent_and_axes(data, self.plot_context)

    def resolve_renderer(self, element_id: str, image_data: DataTree | None = None) -> None:
        """Render one image element onto the provided axis."""
        self.update_style(element_id)
        image_data = (
            image_data if image_data is not None else self.images.get_element(element_id)
        )
        self.get_scale(image_data)
        data = self.images.query(
            element_id=element_id, channels=self.style.channels, scale=self.style.scale
        )
        return ImageRenderer(data, self.style, self.plot_context)
