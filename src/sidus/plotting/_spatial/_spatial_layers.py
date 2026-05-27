"""Methods and classes for visualizing images."""

from abc import abstractmethod
from collections.abc import MutableMapping
from types import MappingProxyType
from typing import Any

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._base_styles import (
    PlotContext,
    PointStyle,
    ShapeStyle,
)
from sidus.plotting._spatial._images import ImageRenderer, ImageStyle
from sidus.plotting._spatial._shapes_render import ShapesRendererFactory
from sidus.tools.elements._elements import DataElementType, ElementRequest
from sidus.tools.handlers._handler import ElementHandler


class SpatialLayer:
    """Base class for spatial plotting layers."""

    @abstractmethod
    def get_renderer(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Helper method to resolve a renderer by ID."""
        raise NotImplementedError

    @abstractmethod
    def show(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Display the layer on the plot axes."""
        raise NotImplementedError


class ImageLayer:
    """Composition-based image plotting API."""

    def __init__(
        self, imshow_kwargs: MutableMapping[str, Any] = MappingProxyType({})
    ):
        self._style = ImageStyle.from_inputs(**imshow_kwargs)

    def get_renderer(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Helper method to resolve an image by ID."""
        #
        return ImageRenderer(
            image_handler=ehandler.images,
            plot_context=plot_context,
            style=self._style,
        )

    def show(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Render selected images to the plot axes."""
        if not self._style.imvisible:
            return
        #
        if not ehandler.images:
            raise ElementLookupError(
                element_type="images",
                requested_ids=ehandler.element_ids,
                sampleid=ehandler.samples,
                coordinate_system=ehandler.coordinate_system,
            )
        #
        image_renderer = self.get_renderer(ehandler, plot_context)
        #
        for element_id in ehandler.images.element_ids():
            image_renderer.render_image(element_id)


class ShapesLayer:
    """Composition-based shape plotting API."""

    def __init__(
        self,
        legend_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
    ):
        self._style = ShapeStyle.from_inputs(**legend_kwargs, **shapes_kwargs)

    def get_renderer(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Helper method to resolve a shapes renderer by ID."""
        #
        return ShapesRendererFactory(
            shapes_handler=ehandler.shapes,
            plot_context=plot_context,
            style=self._style,
        )

    def show(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Display the shapes over the image.

        Plots shapes, cells, and annotations using the specified configurations.
        """
        #
        if not ehandler.shapes:
            raise ElementLookupError(
                element_type="shapes",
                requested_ids=ehandler.element_ids,
                sampleid=ehandler.samples,
                coordinate_system=ehandler.coordinate_system,
            )
        #
        _renderer = self.get_renderer(ehandler, plot_context)
        shapes_data = ehandler.shapes.get_shapes()
        #
        for element_id, ganno in shapes_data.items():
            if ganno.empty:
                continue
            render_cls = _renderer.resolve_shape_renderer(element_id, ganno)
            if render_cls is not None:
                render_cls.render()


class PointsLayer:
    """Composition-based points plotting API."""

    def __init__(
        self,
        legend_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        points_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
    ):
        self._style = PointStyle.from_inputs(**legend_kwargs, **points_kwargs)

    # pylint: disable=unused-argument
    def get_renderer(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Helper method to resolve a points renderer by ID."""

    # pylint: disable=unused-argument
    def show(self, ehandler: ElementHandler, plot_context: PlotContext):
        """Display the points over the image.

        Plots points using the specified configurations.
        """


def layer(
    element_type: DataElementType | str,
    element_id: str | None = None,
    sampleid: str | None = None,
    name: str | None = None,
    **kwargs,
) -> ElementRequest:
    """Helper function to create an ElementRequest for a spatial layer.

    This function simplifies the creation of ElementRequest objects for spatial
    layers by allowing users to specify the element type, ID, sample ID, and
    name directly, along with any additional keyword arguments for the layer.

    Args:
        element_type: The type of data element (e.g., 'image', 'shapes').
        element_id: The specific ID of the element to plot.
        sampleid: The sample ID associated with the element.
        name: An optional name for the layer.
        **kwargs: Additional keyword arguments to include in the ElementRequest.
    """
    return ElementRequest.from_inputs(
        element_type=element_type,
        element_id=element_id,
        sampleid=sampleid,
        name=name,
        kwargs=kwargs,
    )


def images(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for image layers."""
    return layer(DataElementType.IMAGES, *args, **kwargs)


def shapes(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for shapes layers."""
    return layer(DataElementType.SHAPES, *args, **kwargs)


def points(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for points layers."""
    return layer(DataElementType.POINTS, *args, **kwargs)


def labels(*args, **kwargs) -> ElementRequest:
    """Helper function to create an ElementRequest for labels layers."""
    return layer(DataElementType.LABELS, *args, **kwargs)
