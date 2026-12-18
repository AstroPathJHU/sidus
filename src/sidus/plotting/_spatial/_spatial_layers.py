"""Spatial plot layers, one per element type, that resolve and draw their renderers."""

from abc import abstractmethod
from collections.abc import Mapping, MutableMapping
from types import MappingProxyType
from typing import Any

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._base_styles import PlotContext, SpatialStyleBase
from sidus.plotting._spatial._images import ImageRendererFactory, ImageStyle
from sidus.plotting._spatial._labels import LabelsRendererFactory, LabelsStyle
from sidus.plotting._spatial._rasters import RasterRenderer, RasterRendererFactory, RasterStyle
from sidus.plotting._spatial._shapes_render import (
    DatashaderRenderer,
    GeometryRenderer,
    PointsRendererFactory,
    ShapesRendererFactory,
)
from sidus.plotting._spatial._shapes_styles import (
    AnnoGeomsStyle,
    CellsPointsGeomStyle,
    CellsPolygonGeomStyle,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    PointsGeomStyle,
    PointsStyle,
    ShapeStyle,
    SpotsGeomStyle,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler import ElementHandler


class SpatialLayer:
    """Base class for spatial plotting layers.

    A leaf names ``KEYWORD``, the :class:`~.SpatialPlot` keyword whose mapping styles it, and
    ``STYLES``, the styles that mapping's keys reach.
    """

    ELEMENT_TYPE: DataElementType
    KEYWORD: str
    STYLES: tuple[type[SpatialStyleBase], ...]
    RENDERER_FACTORY: (
        type[RasterRendererFactory] | type[PointsRendererFactory] | type[ShapesRendererFactory]
    )

    def __init__(self) -> None:
        self.renderers: dict[str, GeometryRenderer | DatashaderRenderer | RasterRenderer] = {}
        self.style: SpatialStyleBase = SpatialStyleBase()

    @abstractmethod
    def _get_renderers(self, ehandler: ElementHandler, plot_context: PlotContext) -> None:
        """Helper method to resolve renderers for elements in the handler."""

    @abstractmethod
    def _show(self) -> None:
        """Display the layer on the plot axes."""

    def update_style(self, **kwargs) -> None:
        """Update the style of the layer."""
        if not kwargs:
            return
        self.style = self.style.from_style(self.style, **kwargs)
        self.clear_renderers()

    def get_renderer(
        self, ehandler: ElementHandler, plot_context: PlotContext
    ) -> RasterRendererFactory | PointsRendererFactory | ShapesRendererFactory:
        """Return the factory over the layer type's handler, which must hold elements."""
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

    def get_renderers(self, ehandler: ElementHandler, plot_context: PlotContext) -> None:
        """Helper method to resolve renderers for elements in the handler."""
        if not self.renderers:
            self._get_renderers(ehandler, plot_context)

    def show(self, ehandler: ElementHandler, plot_context: PlotContext) -> None:
        """Render selected elements to the plot axes."""
        self.get_renderers(ehandler, plot_context)
        self._show()


class RasterLayer(SpatialLayer):
    """Layer drawing every selected element of one raster element type.

    Owns the renderer loop, one renderer per element of its type in resolution order, and the
    show step. A leaf pins ``ELEMENT_TYPE``, ``KEYWORD``, ``RENDERER_FACTORY``, and ``STYLE``,
    which is its one entry in ``STYLES``.
    """

    RENDERER_FACTORY: type[RasterRendererFactory]
    STYLE: type[RasterStyle]

    def __init__(self, style_kwargs: Mapping[str, Any]) -> None:
        super().__init__()
        self.style = self.STYLE.from_inputs(**style_kwargs)

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls.STYLES = (cls.STYLE,)

    def _get_renderers(self, ehandler: ElementHandler, plot_context: PlotContext) -> None:
        """Resolve one renderer per element of the layer's type, in resolution order."""
        factory = self.get_renderer(ehandler, plot_context)
        #
        for element_id in factory.handler.element_ids():
            self.renderers[element_id] = factory.resolve_renderer(element_id)

    def _show(self) -> None:
        """Display the layer on the plot axes."""
        for render_cls in self.renderers.values():
            render_cls.render()


class ImageLayer(RasterLayer):
    """Layer drawing every selected image."""

    ELEMENT_TYPE = DataElementType.IMAGES
    KEYWORD = "imshow_kwargs"
    RENDERER_FACTORY = ImageRendererFactory
    STYLE = ImageStyle

    def __init__(self, imshow_kwargs: MutableMapping[str, Any] = MappingProxyType({})) -> None:
        super().__init__(style_kwargs=imshow_kwargs)


class LabelsLayer(RasterLayer):
    """Layer drawing every selected label image."""

    ELEMENT_TYPE = DataElementType.LABELS
    KEYWORD = "labels_kwargs"
    RENDERER_FACTORY = LabelsRendererFactory
    STYLE = LabelsStyle

    def __init__(self, labels_kwargs: Mapping[str, Any] = MappingProxyType({})) -> None:
        super().__init__(style_kwargs=labels_kwargs)


class ShapesLayer(SpatialLayer):
    """Composition-based shape plotting API."""

    ELEMENT_TYPE = DataElementType.SHAPES
    KEYWORD = "shapes_kwargs"
    RENDERER_FACTORY = ShapesRendererFactory
    STYLES = (
        GeomStyle,
        AnnoGeomsStyle,
        CellsPolygonGeomStyle,
        PointsGeomStyle,
        CellsPointsGeomStyle,
        SpotsGeomStyle,
        DatashaderStyle,
        DiscreteDatashaderStyle,
    )

    def __init__(
        self,
        legend_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
    ) -> None:
        super().__init__()
        self.style = ShapeStyle.from_inputs(**{**legend_kwargs, **shapes_kwargs})

    def _get_renderers(self, ehandler: ElementHandler, plot_context: PlotContext) -> None:
        """Resolve renderers for every non-empty shapes element in the handler."""
        factory = self.get_renderer(ehandler, plot_context)
        shapes_data = factory.handler.query()
        #
        for element_id, ganno in shapes_data.items():
            if ganno.empty:
                continue
            render_cls = factory.resolve_renderer(element_id, ganno)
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
    KEYWORD = "points_kwargs"
    RENDERER_FACTORY = PointsRendererFactory
    STYLES = (PointsStyle, DatashaderStyle, DiscreteDatashaderStyle)

    def __init__(self, points_kwargs: MutableMapping[str, Any] = MappingProxyType({})) -> None:
        super().__init__()
        self.style = PointsStyle.from_inputs(**points_kwargs)

    def _get_renderers(self, ehandler: ElementHandler, plot_context: PlotContext) -> None:
        """Resolve renderers for every points element in the handler."""
        factory = self.get_renderer(ehandler, plot_context)
        points_data = factory.handler.query()
        #
        for element_id, panno in points_data.items():
            render_cls = factory.resolve_renderer(element_id, panno)
            if render_cls is not None:
                self.renderers[element_id] = render_cls

    def _show(self) -> None:
        """Display the shapes over the image.

        Plots Points Dask DataFrames using the specified configurations.
        """
        for render_cls in self.renderers.values():
            render_cls.render()
