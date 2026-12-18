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
from sidus.plotting._spatial._spatial_layers import (
    ImageLayer,
    LabelsLayer,
    PointsLayer,
    ShapesLayer,
)
from sidus.plotting._spatial._utils import _check_imvisible_deprecation, _SpatialPlotPrettify
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType, ElementType
from sidus.tools.elements._input_parsers import ElementInputTypes
from sidus.tools.elements._resolver import ElementResolver
from sidus.tools.elements._types import DataElementType
from sidus.tools.elements.dsl import element_request
from sidus.tools.handlers._handler import ElementHandler
from sidus.utils._utils import _is_seq


def _bb_to_bbox(bb: Any) -> Any:
    """Reorder a ``bb`` sequence ``(xmin, ymin, xmax, ymax)`` to ``bbox`` order.

    Other values are returned as given.
    """
    match bb:
        case [xmin, ymin, xmax, ymax]:
            return (ymin, ymax, xmin, xmax)
        case _:
            return bb


@_docstring.interpd
class SpatialPlot:
    """Plot images, label images, shapes, and points of a :class:`~spatialdata.SpatialData`.

    Call :meth:`~.SpatialPlot.show` to render, and the ``update_*_style`` and ``add_*``
    methods to adjust the plot between calls.

    Each keyword goes to one place. ``coordinate_system``, ``bbox``, ``column``, ``where``,
    and ``scale`` apply to every selected element that owns them. Each layer mapping sets the
    style of its layer, ``fig_kwargs`` sets the figure, ``legend_kwargs`` sets the legend, and
    any other keyword goes to the axes. A key set on one element request, such as
    ``shapes={"cells": {"alpha": 0.5}}``, overrides the layer's key for that element.
    :func:`~.style_help` prints the keys each mapping takes, with their defaults and
    descriptions.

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
        scale: Scale level of a multiscale image or label image to plot. ``None`` chooses the
            coarsest scale that covers the viewport.
        ax: The axis to display on. If ``None``, a new figure is created.
        elements_to_plot: Element types to plot, from ``"images"``, ``"labels"``,
            ``"shapes"``, and ``"points"``. If ``None``, the types are inferred from the
            element arguments.
        imshow_kwargs: The image layer style, which takes ``channels``, ``cmap``,
            ``ctransform``, ``ctransform_kwargs``, ``gamma``, ``linear_width``, ``clip``,
            ``scale``, and ``zorder``; any other key goes to
            :meth:`~matplotlib.axes.Axes.imshow`.
        labels_kwargs: The label image style, which takes ``cmap``, ``alpha``, ``color``,
            ``scale``, and ``zorder``; any other key goes to
            :meth:`~matplotlib.axes.Axes.imshow`. The plot draws each label image as its own
            layer, in the order the label images are selected; a sample-only selection draws
            them in the order the :class:`~spatialdata.SpatialData` holds them.
        shapes_kwargs: The shapes layer style. :func:`~.style_help` with ``"shapes"`` lists
            its keys.
        points_kwargs: The points layer style. :func:`~.style_help` with ``"points"`` lists
            its keys.
        fig_kwargs: The figure style, which takes ``figsize``, ``dpi``, ``facecolor``, and
            ``layout``; any other key goes to :func:`~matplotlib.pyplot.figure`.
        legend_kwargs: The legend style, which takes ``legend``, then ``ncols``, ``loc``,
            ``bbox_to_anchor``, ``framealpha``, ``fancybox``, ``markerscale``, and ``fontsize``
            for the legend of a categorical column, or ``fraction`` and ``shrink`` for the
            colorbar of a continuous column; any other key goes to that legend or colorbar.
            ``legend=True`` draws one for shapes colored by a ``column``.
        **axes_kwargs: The axes style, which takes ``axes_visible``, ``fontsize``, ``origin``,
            ``facecolor``, and ``label_color``; any other keyword, such as ``aspect`` or
            ``title``, goes to :meth:`~matplotlib.axes.Axes.set`.

    Raises:
        AxesInputError: If ``ax`` and ``fig_kwargs`` are both given.
        BBoxInputError: If a ``bbox`` axis has its minimum above its maximum.
        SidusTypeError: If the label image ``cmap`` is a DataFrame or another unsupported
            form, a ``cmap`` mapping key is not an integer id, or ``alpha`` is not a number.
        ColorMapError: If the label image ``cmap`` is an unknown colormap name, holds no
            colors, holds a missing color (``None`` or NaN), or maps id ``0``.
        AlphaRangeError: If ``alpha`` lies outside ``[0, 1]``.
        ValueError: If the label image ``color`` or a color in its ``cmap`` is not a valid
            color. With ``color`` given, the plot ignores ``cmap``.

    %{sample_elements_support}s

    Examples:
        .. code-block:: python

            from sidus.plotting import SpatialPlot

            fig, ax = SpatialPlot(sdata, "pt15", labels="labels").show()
    """

    @deprecated_arg_name(
        {
            "sdata": "data",
            "images_element_id": "images",
            "labels_element_id": "labels",
            "shapes_element_id": "shapes",
            "points_element_id": "points",
            "image_element_id": "images",
            "bb": ("bbox", _bb_to_bbox),
            "groups": "where",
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
        bbox: BBoxInputType | None = None,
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
            raise AxesInputError((tuple(fig_kwargs),))
        #
        imvisible: bool | None = axes_kwargs.pop("imvisible", None)
        #
        elements_types_to_plot = self._resolve_elements_to_plot(
            sampleid, images, labels, shapes, points, elements_to_plot
        )
        element_types_to_plot = _check_imvisible_deprecation(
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
            element_type=element_types_to_plot,
            strict=False,
            allow_extras=True,
        )
        #
        self.sdata = self._resolver.sdata
        """
        The :class:`~spatialdata.SpatialData` containing elements to plot.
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
        self._labels = LabelsLayer(labels_kwargs=labels_kwargs)
        self._shapes = ShapesLayer(
            legend_kwargs=self.plot_context.legend_style.to_kwargs(),
            shapes_kwargs=shapes_kwargs,
        )
        self._points = PointsLayer(points_kwargs=points_kwargs)
        self._axes_rendered = False
        """This is the axes rendered state, which gates axes resets and style updates."""
        self._resolve()

    def __str__(self) -> str:
        """Return a concise string representation of this element."""
        return pretty(self)

    def _repr_pretty_(self: type, p: Any, cycle: bool) -> None:
        """Pretty print the plot object."""
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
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
        return self._ehandler.coordinate_system

    @property
    def _element_types_to_plot(self) -> list[DataElementType]:
        """Return the requested element types in draw order, from images to points."""
        requested = self._resolver.element_type
        return [
            element_type
            for element_type in DataElementType.spatial()
            if element_type in requested
        ]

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
    ) -> ImageLayer | LabelsLayer | ShapesLayer | PointsLayer:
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

        Sets the ``ehandler`` attribute to an :class:`~.ElementHandler` with the resolved
        element requests. Will clear the renderers if the coordinate system changes. Ensures
        that the spatial context is shared between the plot context and resolved context.
        """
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
        self._resolver.context = self._ehandler.context

    @_docstring.interpd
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
            imshow_kwargs: Keyword arguments for the image layer style; see :class:`~.ImageStyle`.
            labels_kwargs: Keyword arguments for the label image style, which takes ``cmap``,
                ``alpha``, ``color``, and any :meth:`~matplotlib.axes.Axes.imshow` keyword; see
                :class:`~.LabelsStyle`. The plot draws each label image as its own layer, in the
                order the label images are selected; a sample-only selection draws them in the
                order the SpatialData object holds them.
            shapes_kwargs: Keyword arguments for the shapes layer style; see :class:`~.ShapeStyle`.
            points_kwargs: Keyword arguments for the points layer style; see :class:`~.PointsStyle`.
            fig_kwargs: Keyword arguments for the figure style.
            legend_kwargs: Keyword arguments for the legend style.
            reset_context: Whether to reset the plot context.
            **axes_kwargs: Keyword arguments for the axes style.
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
        layer = self._layer_for_element_type(element_type)
        layer.clear_renderers()
        #
        request = element_request(element_type, *args, **kwargs)
        elements, _ = self._resolver.resolve_request(request)
        self._ehandler.add_elements(elements)
        #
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
            self._ehandler.context.bbox = None
            self._ehandler.context.bounds = None
        if coordinate_system is not None:
            self._ehandler.coordinate_system = coordinate_system
        if bbox is not None:
            self._ehandler.context.bbox = bbox
        if reset_context or bbox is not None or coordinate_system is not None:
            self._clear_renderers()

    def update_images_style(self, **images_kwargs) -> Self:
        """Update images style settings by overriding or adding to pre-existing settings."""
        self._images.update_style(**images_kwargs)
        return self

    @_docstring.interpd
    def update_labels_style(self, **labels_kwargs) -> Self:
        """Update the label image style by overriding or adding to pre-existing settings."""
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

    @_docstring.interpd
    def show(
        self,
        ax: Axes | None = None,
        *,
        coordinate_system: str | None = None,
        bbox: BBoxInputType | None = None,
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

        Can be called multiple times to update the figure with new styles or
        elements. Layers are rendered in order by their element type, from images through
        label images and shapes to points. Each keyword goes where the :class:`~.SpatialPlot`
        docstring says, and updates the setting that an earlier call made.

        Args:
            ax: The axis to display on. If ``None``, a new figure is created.
            coordinate_system: A coordinate system to update to.
            bbox: A bounding box to update to; see :class:`~.BBox`.
            imshow_kwargs: Keys to update in the image layer style; see :class:`~.ImageStyle`.
            labels_kwargs: Keys to update in the label image style; see :class:`~.LabelsStyle`.
            shapes_kwargs: Keys to update in the shapes layer style; see :class:`~.ShapeStyle`.
            points_kwargs: Keys to update in the points layer style; see
                :class:`~.PointsStyle`.
            fig_kwargs: Keys to update in the figure style.
            legend_kwargs: Keys to update in the legend style.
            reset_context: Whether to clear the ``bbox`` and bounds that an earlier call set.
            **axes_kwargs: Keys to update in the axes style.

        Returns:
            The figure and the axes the plot drew on.

        Raises:
            AxesInputError: If ``ax`` and ``fig_kwargs`` are both given.
            BBoxInputError: If a ``bbox`` axis has its minimum above its maximum.

        Examples:
            .. code-block:: python

                from sidus.plotting import SpatialPlot

                plot = SpatialPlot(sdata, "pt15", labels="labels")
                fig, ax = plot.show(labels_kwargs={"alpha": 0.3})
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
