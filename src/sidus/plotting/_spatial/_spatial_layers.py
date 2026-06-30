"""Methods and classes for visualizing images."""

from abc import abstractmethod
from collections.abc import MutableMapping
from types import MappingProxyType
from typing import Any

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._base_styles import PlotContext, SpatialStyleBase
from sidus.plotting._spatial._images import ImageRendererFactory, ImageStyle
from sidus.plotting._spatial._shapes_render import (
    PointsRendererFactory,
    ShapesRendererFactory,
)
from sidus.plotting._spatial._shapes_styles import PointsStyle, ShapeStyle
from sidus.tools.elements._elements import DataElementType
from sidus.tools.handlers._handler import ElementHandler


class SpatialLayer:
    """Base class for spatial plotting layers."""

    ELEMENT_TYPE: DataElementType
    RENDERER_FACTORY: (
        type[ImageRendererFactory]
        | type[PointsRendererFactory]
        | type[ShapesRendererFactory]
    )

    def __init__(self):
        self.renderers: dict[str, Any] = {}
        self.style: SpatialStyleBase = SpatialStyleBase()

    @abstractmethod
    def _get_renderers(
        self, ehandler: ElementHandler, plot_context: PlotContext
    ) -> None:
        """Helper method to resolve renderers for elements in the handler."""
        raise NotImplementedError

    @abstractmethod
    def _show(self) -> None:
        """Display the layer on the plot axes."""
        raise NotImplementedError

    def update_style(self, **kwargs) -> None:
        """Update the style of the layer."""
        if not kwargs:
            return
        self.style = self.style.from_style(self.style, **kwargs)
        self.clear_renderers()

    def get_renderer(
        self, ehandler: ElementHandler, plot_context: PlotContext
    ) -> ImageRendererFactory | PointsRendererFactory | ShapesRendererFactory:
        """Helper method to resolve an image by ID."""
        #
        element_handler = ehandler.handler_for_element_type(self.ELEMENT_TYPE)
        #
        if not element_handler.elements:
            raise ElementLookupError(
                element_type=self.ELEMENT_TYPE.value,
                requested_ids=ehandler.element_ids,
                sampleid=ehandler.samples,
                coordinate_system=ehandler.coordinate_system,
            )
        #
        return self.RENDERER_FACTORY(
            element_handler, plot_context=plot_context, style=self.style
        )

    def clear_renderers(self) -> None:
        """Clear cached renderers, e.g. when style or data changes."""
        if self.renderers:
            self.renderers.clear()

    def get_renderers(
        self, ehandler: ElementHandler, plot_context: PlotContext
    ) -> None:
        """Helper method to resolve renderers for elements in the handler."""
        if not self.renderers:
            self._get_renderers(ehandler, plot_context)

    def show(self, ehandler: ElementHandler, plot_context: PlotContext) -> None:
        """Render selected elements to the plot axes."""
        self.get_renderers(ehandler, plot_context)
        self._show()


class ImageLayer(SpatialLayer):
    """Composition-based image plotting API."""

    ELEMENT_TYPE = DataElementType.IMAGES
    RENDERER_FACTORY = ImageRendererFactory

    def __init__(
        self, imshow_kwargs: MutableMapping[str, Any] = MappingProxyType({})
    ):
        super().__init__()
        self.style = ImageStyle.from_inputs(**imshow_kwargs)

    def _get_renderers(
        self, ehandler: ElementHandler, plot_context: PlotContext
    ) -> None:
        """Helper method to resolve renderers for all images in the handler."""
        #
        _renderer = self.get_renderer(ehandler, plot_context)
        #
        for element_id in ehandler.images.element_ids():
            self.renderers[element_id] = _renderer.resolve_renderer(element_id)

    def _show(self) -> None:
        """Display the layer on the plot axes."""
        for render_cls in self.renderers.values():
            render_cls.render()


class ShapesLayer(SpatialLayer):
    """Composition-based shape plotting API."""

    ELEMENT_TYPE = DataElementType.SHAPES
    RENDERER_FACTORY = ShapesRendererFactory

    def __init__(
        self,
        legend_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
    ):
        super().__init__()
        self.style = ShapeStyle.from_inputs(**legend_kwargs, **shapes_kwargs)

    def _get_renderers(
        self, ehandler: ElementHandler, plot_context: PlotContext
    ) -> None:
        """Helper method to resolve renderers for all images in the handler."""
        #
        _renderer = self.get_renderer(ehandler, plot_context)
        shapes_data = ehandler.shapes.get_shapes()
        #
        for element_id, ganno in shapes_data.items():
            if ganno.empty:
                continue
            render_cls = _renderer.resolve_renderer(element_id, ganno)
            if render_cls is not None:
                self.renderers[element_id] = render_cls

    def _show(self) -> None:
        """Display the shapes over the image.

        Plots shapes, cells, and annotations using the specified configurations.
        """
        for render_cls in self.renderers.values():
            render_cls.render()


class PointsLayer(SpatialLayer):
    """Composition-based points plotting API."""

    ELEMENT_TYPE = DataElementType.POINTS
    RENDERER_FACTORY = PointsRendererFactory

    def __init__(
        self, points_kwargs: MutableMapping[str, Any] = MappingProxyType({})
    ):
        super().__init__()
        self.style = PointsStyle.from_inputs(**points_kwargs)

    def _get_renderers(
        self, ehandler: ElementHandler, plot_context: PlotContext
    ) -> None:
        """Helper method to resolve renderers for all images in the handler."""
        #
        _renderer = self.get_renderer(ehandler, plot_context)
        points_data = ehandler.points.get_points_tables()
        #
        for element_id, panno in points_data.items():
            if panno.head(n=1).empty:
                continue
            render_cls = _renderer.resolve_renderer(element_id, panno)
            if render_cls is not None:
                self.renderers[element_id] = render_cls

    def _show(self) -> None:
        """Display the shapes over the image.

        Plots Points Dask DataFrames using the specified configurations.
        """
        for render_cls in self.renderers.values():
            render_cls.render()
