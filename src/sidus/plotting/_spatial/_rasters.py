"""Style, renderer, and factory bases shared by the raster element types of spatial plots."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import dask.array as da
import numpy as np
from spatialdata.transformations import get_transformation
from xarray import DataArray, DataTree

from sidus.logging.exceptions import ImageCropTooSmallError
from sidus.plotting._spatial._base_render import SpatialPlotRenderer
from sidus.plotting._spatial._base_styles import PlotContext, SpatialStyleBase
from sidus.shared._constants.plotconst import SpatialPlotDefaults
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._elements import BaseElement, ElementRequest
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.utils._images import ImageProperties
from sidus.utils._spatial import BBox


@dataclass(repr=False)
class RasterStyle(SpatialStyleBase):
    """Style shared by the raster element types of spatial plots.

    Owns ``scale``, the scale choice for the viewport, and ``kwargs``, which reach
    :meth:`~matplotlib.axes.Axes.imshow` through :meth:`~.SpatialStyleBase.to_kwargs`. A leaf
    adds the fields its display image is built from and may override
    :meth:`~.SpatialStyleBase.to_kwargs` to lay drawing defaults under ``kwargs``.
    """

    scale: str | int | None = None
    """
    Scale level of a multiscale raster to plot.
    """

    def scale_from_extent_and_axes(
        self, data: DataTree, plot_context: PlotContext
    ) -> str | int:
        """Return the coarsest scale of ``data`` covering the viewport, else the finest.

        An explicit ``scale`` wins. The plot bbox is mapped into the raster's intrinsic
        coordinates and each scale's pixel count over it is compared with the viewport.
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
                "resolved in plot context before rendering rasters. Internal "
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


class RasterRenderer(SpatialPlotRenderer[DataArray, RasterStyle]):
    """Renderer drawing one queried raster at its pixel-edge extent.

    Owns the extent and its crop guard, the repr detail, and :meth:`~.RasterRenderer.render`,
    which draws with :meth:`~matplotlib.axes.Axes.imshow` and
    :meth:`~.SpatialStyleBase.to_kwargs`. A leaf supplies
    :meth:`~.RasterRenderer._display_image`, the array drawn.
    """

    def _repr_details(self) -> Iterator[tuple[str, Any]]:
        """Yield the extent after the style."""
        yield "extent", self.extent_from_center_coords()

    @abstractmethod
    def _display_image(self) -> np.ndarray | da.Array:
        """Return the array :meth:`~matplotlib.axes.Axes.imshow` draws for ``data``."""

    def extent_from_center_coords(self) -> list[float]:
        """Return the raster's :meth:`~matplotlib.axes.Axes.imshow` extent from pixel centres.

        Raster ``y`` coordinates ascend with row index, so row 0 sits at ``ymin``; the axes
        style maps that onto the configured origin.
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
        """Draw the display image at the raster's extent with the style's keywords."""
        extent = self.extent_from_center_coords()
        #
        self.plot_context.ax.imshow(
            self._display_image(),
            extent=extent,
            origin=self.plot_context.axes_style.origin,
            **self.style.to_kwargs(),
        )


class RasterRendererFactory(ABC):
    """Factory resolving the style, scale, and queried raster of each element it renders.

    Owns the style update for an element, the scale choice, and the renderer it returns. A
    leaf pins ``ELEMENT_TYPE``, ``STYLE``, and ``RENDERER`` and supplies
    :meth:`~.RasterRendererFactory._query_kwargs`, the keywords its handler's ``query`` takes.

    Args:
        handler: Handler for the elements to render, or a request describing them.
        plot_context: Plot context holding the axes, viewport, and bbox.
        style: Style each element's style is built over.
    """

    ELEMENT_TYPE: DataElementType
    STYLE: type[RasterStyle]
    RENDERER: type[RasterRenderer]

    def __init__(
        self,
        handler: DataHandlerBase | ElementRequest,
        plot_context: PlotContext,
        style: RasterStyle,
    ) -> None:
        self.handler = handler
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    @abstractmethod
    def _query_kwargs(self) -> dict[str, Any]:
        """Return the keywords the handler's ``query`` takes from the resolved style."""

    def update_style(self, element_id: str) -> None:
        """Rebuild the style over the initial style from the element's config."""
        if isinstance(self.handler, ElementRequest):
            element = BaseElement.from_inputs(
                element_type=self.ELEMENT_TYPE,
                element_id=element_id,
                sampleid=self.handler.sampleid,
                name=self.handler.name,
                **self.handler.kwargs,
            )
        else:
            element = self.handler.get_element(element_id, as_object=False)
        #
        self.style = self.STYLE.from_element(element, self._init_style)

    def get_scale(self, data: DataTree | DataArray) -> None:
        """Set the style's scale for a multiscale raster; a single-scale one keeps it."""
        if not isinstance(data, DataTree):
            return
        self.style.scale = self.style.scale_from_extent_and_axes(data, self.plot_context)

    def resolve_renderer(
        self, element_id: str, data: DataTree | DataArray | None = None
    ) -> RasterRenderer:
        """Return the renderer for one element, queried with the resolved style.

        Args:
            element_id: The element to render.
            data: The element's raster, read from the handler when omitted.
        """
        self.update_style(element_id)
        data = data if data is not None else self.handler.get_element(element_id)
        self.get_scale(data)
        queried = self.handler.query(element_id=element_id, **self._query_kwargs())
        return self.RENDERER(queried, self.style, self.plot_context)
