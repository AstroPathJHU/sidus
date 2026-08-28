"""basic class for graphing and visualizing things."""

from collections.abc import Mapping
from math import ceil
from types import MappingProxyType
from typing import Any, Self

import dask.dataframe as dd
import matplotlib.pyplot as plt
from geopandas import GeoDataFrame
from IPython.lib.pretty import pretty
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from xarray import DataArray, DataTree

from sidus.logging.exceptions import AxesInputError
from sidus.logging.warnings import deprecated_arg_name
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._spatial_layers import ImageLayer, PointsLayer, ShapesLayer
from sidus.plotting._spatial._utils import _check_imvisible_deprecation, _SpatialPlotPrettify
from sidus.shared._docs import _docstring
from sidus.shared._types import ElementType
from sidus.tools.elements._input_parsers import ElementInputTypes
from sidus.tools.elements._resolver import ElementResolver
from sidus.tools.elements._types import DataElementType
from sidus.tools.elements.dsl import element_request
from sidus.tools.handlers._handler import ElementHandler
from sidus.utils._utils import _is_seq


@_docstring.interpd
class SpatialPlot:
    """class to hold visualization methods.

    Args:
        %{data}s
        %{sampleid}s
        %{images}s
        %{labels}s
        %{shapes}s
        %{points}s
        %{coordinate_system}s
        %{bbox}s
        %{column}s
        %{where}s
        ax: the axis to display on
        fig_kwargs: A mapping of keyword arguments passed to ``plt.figure``
        legend_kwargs: A mapping of keyword arguments passed to the legend.
            Note, will currently only be applied if the figure already has
            a legend definition.
        axes_visible: whether or not to turn of the axis (Default: True)
        fontsize: A fontsize, all fonts in the figure will be relative to this
            fontsize. Set to ``None`` to turn off font handling.
        **kwargs: A mapping of keyword arguments passed to ``Axes``
    """

    @deprecated_arg_name(
        {
            "sdata": "data",
            "images_element_id": "images",
            "labels_element_id": "labels",
            "shapes_element_id": "shapes",
            "points_element_id": "points",
            "bb": "bbox",
            "cmap": "imshow_kwargs",
            "ctransform": "imshow_kwargs",
            "ctransform_kwargs": "imshow_kwargs",
        }
    )
    # pylint: disable=too-many-arguments, too-many-locals
    def __init__(
        self,
        data: ElementType | None = None,
        sampleid: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
        *,
        images: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
        labels: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
        shapes: str | list | Mapping[str, Any] | GeoDataFrame | None = None,
        points: str | list | Mapping[str, Any] | dd.DataFrame | None = None,
        column: str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None = None,
        where: str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None = None,
        coordinate_system: str | None = None,
        bbox: tuple | None = None,
        scale: str | int | None = None,
        ax: Axes | None = None,
        imshow_kwargs: Mapping[str, Any] = MappingProxyType({}),
        labels_kwargs: Mapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        points_kwargs: Mapping[str, Any] = MappingProxyType({}),
        fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),
        elements_to_plot: str | list[str] | None = None,
        **axes_kwargs,
    ) -> None:
        #
        if ax is not None and fig_kwargs:
            raise AxesInputError(tuple(fig_kwargs))
        #
        imvisible: bool | None = axes_kwargs.pop("imvisible", None)
        #
        elements_types_to_plot = self._resolve_elements_to_plot(
            sampleid, images, labels, shapes, points, elements_to_plot
        )
        self._element_types_to_plot = _check_imvisible_deprecation(
            imvisible=imvisible, elements_to_plot=elements_types_to_plot
        )
        #
        self._resolver = ElementResolver.from_inputs(
            data=data,
            sampleid=sampleid,
            images=images,
            labels=labels,
            shapes=shapes,
            points=points,
            column=column,
            where=where,
            coordinate_system=coordinate_system,
            bbox=bbox,
            scale=scale,
            element_type=self._element_types_to_plot,
            strict=False,
            allow_extras=True,
        )
        #
        self.sdata = self._resolver.sdata
        """
        The :class:`~spatialdata.SpatialData` containing elements to plot.
        """
        self._ehandler: ElementHandler | None = None
        """
        The :class:`~.ElementHandler` containing resolved elements.

        Will be ``None`` until elements are resolved for plotting.
        """
        self.plot_context = PlotContext(
            context=self._resolver.context,
            ax=ax,
            fig_kwargs=fig_kwargs,
            legend_kwargs=legend_kwargs,
            axes_kwargs=axes_kwargs,
        )
        #
        self._images = ImageLayer(imshow_kwargs=imshow_kwargs)
        self._labels = ImageLayer(imshow_kwargs=labels_kwargs)
        self._shapes = ShapesLayer(
            legend_kwargs=self.plot_context.legend_style.to_kwargs(),
            shapes_kwargs=shapes_kwargs,
        )
        self._points = PointsLayer(points_kwargs=points_kwargs)
        self._axes_rendered = False
        """This is the axes rendered state, which gates axes resets and style updates."""

    def __str__(self) -> str:
        """Return a concise string representation of this element."""
        return pretty(self)

    def _repr_pretty_(self: type, p: Any, cycle: bool) -> None:
        """Pretty print the plot object."""
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        self._resolve()
        p.text(f"{self.__class__.__name__}(")
        _SpatialPlotPrettify.repr_with_ref(p, ref="Elements", breakable=False)
        for element_type in self._element_types_to_plot:
            _SpatialPlotPrettify.repr_for_element_types(
                p, self._ehandler, element_type, self._layer_for_element_type(element_type)
            )
        _SpatialPlotPrettify.repr_plot_settings(p, self.coordinate_system, self.plot_context)

    @property
    def coordinate_system(self) -> str | None:
        """Return resolved coordinate system for the active plotting context."""
        if self._ehandler is None:
            resolution_error_msg = (
                "Elements are not resolved. Resolve elements "
                "first to access coordinate system."
            )
            raise ValueError(resolution_error_msg)
        return self._ehandler.coordinate_system

    def _resolve_elements_to_plot(
        self,
        sampleid: str | None,
        image: ElementInputTypes | None,
        labels: ElementInputTypes | None,
        shapes: ElementInputTypes | None,
        points: ElementInputTypes | None,
        elements_to_plot: str | list[str] | None,
    ) -> list[DataElementType]:
        """Determine which element types to plot based on inputs.

        If ``elements_to_plot`` is provided, it takes precedence. Otherwise element types
        will be inferred from which of the spatial element inputs provided. If a sampleid
        was passed and images was not in the request it will be added to the list of
        elements to plot. If no spatial element inputs are provided, all spatial element
        types will be plotted by default.
        """
        if elements_to_plot is not None:
            elements_to_plot = (
                elements_to_plot if _is_seq(elements_to_plot) else [elements_to_plot]
            )
            return [DataElementType(et) for et in elements_to_plot]
        #
        elements_to_plot = []
        for element_type, model in zip(
            DataElementType.spatial(), [image, labels, shapes, points], strict=True
        ):
            if model is not None:
                elements_to_plot.append(element_type)
        #
        if not elements_to_plot:
            return list(DataElementType.spatial())
        #
        if sampleid is not None and DataElementType.IMAGES not in elements_to_plot:
            elements_to_plot.append(DataElementType.IMAGES)
        #
        return elements_to_plot

    def _layer_for_element_type(
        self, element_type: DataElementType
    ) -> ImageLayer | ShapesLayer | PointsLayer:
        """Return the typed layer for an element type."""
        if element_type == DataElementType.IMAGES:
            return self._images
        if element_type == DataElementType.LABELS:
            return self._labels
        if element_type == DataElementType.SHAPES:
            return self._shapes
        if element_type == DataElementType.POINTS:
            return self._points
        msg = f"Unsupported element type for rendering: {element_type}"
        raise ValueError(msg)

    def _clear_renderers(self, *, viewport_only: bool = False) -> None:
        """Clear renderers for all elements in the handler."""
        element_types = (
            (DataElementType.IMAGES, DataElementType.LABELS)
            if viewport_only
            else self._element_types_to_plot
        )
        for element_type in element_types:
            layer = self._layer_for_element_type(element_type)
            layer.clear_renderers()

    def _resolve(self) -> None:
        """Resolve requests to elements and return idempotent handler.

        Sets the :attr:`~._ehandler` to a an :class:`~.ElementHandler` with the resolved
        requests. It will return if already set and not consumed by a :meth:`~.show` call.
        The handler is rebuilt when a layer is added (new requests). A key part of this
        method is to ensure that cohesion of the spatial context remains across multiple
        resolves. The three spatial contexts (plot, resolved, and handler) are aliases for
        each other, updating one of them updates the rest. This allows the user to filter
        candidate elements for plotting

        The coordinate system is updated to the resolved context after a resolve, which is the
        only thing a resolved context can change on its own. Setting the coordinate system to
        `False` with `update_spatial_context` is what would let the resolver do that, otherwise
        the resolved context and any updates are pinned to it from changes to the plot context.
        The best way to update that is through the spatial context update method. The bbox and
        bounds are cleared if the coordinate system changes, the renderers are also cleared
        so that any resolved bounds information can be rebuilt. The source for the bounds is
        set in `show` by `initialize_extent`.
        """
        if self._ehandler is not None:
            return
        #
        elements, resolved_context = self._resolver.resolve()
        # if the plot context hasn't been set (the first run), then carry the resolved.
        if self.plot_context.context.coordinate_system != resolved_context.coordinate_system:
            self._clear_renderers()
        if self.plot_context.context.coordinate_system is None:
            self.plot_context.context = resolved_context
        else:
            self.plot_context.context.coordinate_system = resolved_context.coordinate_system
        #
        self._ehandler = ElementHandler(self.sdata, elements, self.plot_context.context)

    def _update_styles(
        self,
        *,
        ax: Axes | None = None,
        coordinate_system: str | None = None,
        bbox: tuple | None = None,
        imshow_kwargs: Mapping[str, Any] = MappingProxyType({}),
        labels_kwargs: Mapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        points_kwargs: Mapping[str, Any] = MappingProxyType({}),
        fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),
        reset_context: bool = False,
        **axes_kwargs,
    ) -> None:
        """Update the base styles for the plot context and layers.

        Args:
            ax: The axis to display on. If ``None``, the current axis will
                be used.
            coordinate_system: A coordinate system to update to.
            bbox: A bbox to update to.
            imshow_kwargs: Keyword arguments for the image layer style.
            labels_kwargs: Keyword arguments for the labels layer style.
            shapes_kwargs: Keyword arguments for the shapes layer style.
            points_kwargs: Keyword arguments for the points layer style.
            fig_kwargs: Keyword arguments for the figure style.
            legend_kwargs: Keyword arguments for the legend style.
            reset_context: Whether to reset the plot context.
            axes_kwargs: Keyword arguments for the axes style.
        """
        if ax is not None and fig_kwargs:
            raise AxesInputError(tuple(fig_kwargs))
        #
        self.update_spatial_context(bbox, coordinate_system, reset_context=reset_context)
        #
        if self._axes_rendered or ax is not None:
            self.plot_context.set_axes(ax=ax)
            self._axes_rendered = False
        #
        self.plot_context.update_styles(
            fig_kwargs=fig_kwargs,
            legend_kwargs=legend_kwargs,
            **axes_kwargs,
        )
        # scale choice is based on the viewport size.
        if self.plot_context.viewport_differs(ax, fig_kwargs):
            self._clear_renderers(viewport_only=True)
        #
        if legend_kwargs:
            self._shapes.update_style(**self.plot_context.legend_style.to_kwargs())
        #
        self._images.update_style(**imshow_kwargs)
        self._labels.update_style(**labels_kwargs)
        self._shapes.update_style(**shapes_kwargs)
        self._points.update_style(**points_kwargs)

    def _add_layer(self, element_type: DataElementType, *args, **kwargs) -> Self:
        """Add one request and reset resolved plotting state."""
        request = element_request(element_type, *args, **kwargs)
        self._resolver.add_request(request)
        if self._ehandler is not None:
            self._ehandler = None
        self.plot_context.context.bounds = None
        #
        layer = self._layer_for_element_type(element_type)
        layer.clear_renderers()
        #
        if element_type not in self._element_types_to_plot:
            self._element_types_to_plot.append(element_type)
        if element_type not in self._resolver.element_type:
            self._resolver.element_type.append(element_type)
        return self

    def update_spatial_context(
        self,
        bbox: tuple | None = None,
        coordinate_system: str | None = None,
        *,
        reset_context: bool = False,
    ) -> None:
        """Update the spatial context for the plot.

        Args:
            coordinate_system: A coordinate system to update to.
            bbox: A bbox to update to.
            reset_context: Whether to reset the plot context.
        """
        if reset_context:
            self.plot_context.context.bbox = None
            self.plot_context.context.bounds = None
        if coordinate_system is not None:
            if self._ehandler is not None:
                self._ehandler.coordinate_system = coordinate_system
            else:
                self.plot_context.context.coordinate_system = coordinate_system
        if bbox is not None:
            self.plot_context.context.bbox = bbox
        if reset_context or bbox is not None or coordinate_system is not None:
            self._clear_renderers()

    def update_images_style(self, **images_kwargs) -> Self:
        """Update images style settings by overriding or adding to pre-existing settings."""
        self._images.update_style(**images_kwargs)
        return self

    def update_labels_style(self, **labels_kwargs) -> Self:
        """Update labels style settings by overriding or adding to pre-existing settings."""
        self._labels.update_style(**labels_kwargs)
        return self

    def update_shapes_style(self, **shapes_kwargs) -> Self:
        """Update shapes style settings by overriding or adding to pre-existing settings."""
        self._shapes.update_style(**shapes_kwargs)
        return self

    def update_points_style(self, **points_kwargs) -> Self:
        """Update points style settings by overriding or adding to pre-existing settings."""
        self._points.update_style(**points_kwargs)
        return self

    def add_image(self, *args, **kwargs) -> Self:
        """Add an additional image element to plot."""
        return self._add_layer(DataElementType.IMAGES, *args, **kwargs)

    def add_shapes(self, *args, **kwargs) -> Self:
        """Add an additional shapes element to plot."""
        return self._add_layer(DataElementType.SHAPES, *args, **kwargs)

    def add_points(self, *args, **kwargs) -> Self:
        """Add an additional points element to plot."""
        return self._add_layer(DataElementType.POINTS, *args, **kwargs)

    def add_labels(self, *args, **kwargs) -> Self:
        """Add an additional labels element to plot."""
        return self._add_layer(DataElementType.LABELS, *args, **kwargs)

    def show(
        self,
        ax: Axes | None = None,
        *,
        coordinate_system: str | None = None,
        bbox: tuple | None = None,
        imshow_kwargs: Mapping[str, Any] = MappingProxyType({}),
        labels_kwargs: Mapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        points_kwargs: Mapping[str, Any] = MappingProxyType({}),
        fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),
        reset_context: bool = False,
        **axes_kwargs,
    ) -> tuple[Figure, Axes]:
        """Show the figure.

        Can be called multiple times to update the figure with new styles
        or elements. Layers are rendered in order by their element type:
        images, labels, shapes, points. The images are always the bottom
        canvas that other layers are drawn on top of.

        Args:
            ax: The axis to display on. If ``None``, the current axis will
                be used.
            coordinate_system: A coordinate system to update to.
            bbox: A bbox to update to.
            imshow_kwargs: Keyword arguments for the image layer style.
            labels_kwargs: Keyword arguments for the labels layer style.
            shapes_kwargs: Keyword arguments for the shapes layer style.
            points_kwargs: Keyword arguments for the points layer style.
            fig_kwargs: Keyword arguments for the figure style.
            legend_kwargs: Keyword arguments for the legend style.
            reset_context: Whether to reset the plot context.
            **axes_kwargs: Keyword arguments for the axes style.
        """
        self._update_styles(
            ax=ax,
            coordinate_system=coordinate_system,
            bbox=bbox,
            imshow_kwargs=imshow_kwargs,
            labels_kwargs=labels_kwargs,
            shapes_kwargs=shapes_kwargs,
            points_kwargs=points_kwargs,
            fig_kwargs=fig_kwargs,
            legend_kwargs=legend_kwargs,
            reset_context=reset_context,
            **axes_kwargs,
        )
        #
        self._resolve()
        self.plot_context.create_axes()
        self._axes_rendered = True
        #
        self._ehandler.initialize_extent()
        #
        for element_type in self._element_types_to_plot:
            if not self._ehandler.has_elements(element_type):
                continue
            layer = self._layer_for_element_type(element_type)
            layer.show(self._ehandler, self.plot_context)
        #
        self.plot_context.ax.set(**self.plot_context.axes_style.kwargs)
        self.plot_context.set_axes_extent()
        self.plot_context.handle_fontsizes()
        self.plot_context.toggle_axes_visibility()
        #
        return self.plot_context.figure, self.plot_context.ax


class SubPlots:
    """Class to create subplots and apply formatting.

    Args:
        *args: A variable number of plot objects to display as subplots. Each
            plot object should have a ``show`` method that displays the plot
            on its axis.
        columns: The number of columns to use for the subplots (Default: 2).
        set_aspect: Whether to set the aspect ratio of the subplots to "equal"
            (Default: True).
        **kwargs: A mapping of keyword arguments passed to ``plt.figure`` for
            figure creation.
    """

    def __init__(
        self, *args: SpatialPlot, columns: int = 2, set_aspect: bool = True, **kwargs
    ) -> None:
        #
        if columns < 1:
            msg = f"columns must be a positive integer, got {columns}."
            raise ValueError(msg)
        #
        rows = ceil(len(args) / columns)
        self.fig = plt.figure(**self._fig_defaults(kwargs))
        self.axs = []
        #
        for i, pl in enumerate(args):
            pl.show(ax=self.fig.add_subplot(rows, columns, i + 1, autoscale_on=True))
            self.axs.append(pl.plot_context.ax)
        #
        if set_aspect:
            for ax in self.axs:
                ax.set_aspect("equal", adjustable="box")

    def _fig_defaults(self, fig_kwargs: dict[str, object]) -> dict[str, object]:
        #
        fig_kwargs = dict(fig_kwargs)
        fig_kwargs.setdefault("layout", "constrained")
        fig_kwargs.setdefault("figsize", (4, 4))
        fig_kwargs.setdefault("dpi", 200)
        #
        return fig_kwargs
