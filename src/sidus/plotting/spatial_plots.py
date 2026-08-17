"""basic class for graphing and visualizing things."""

import warnings
from collections.abc import Mapping
from math import ceil
from types import MappingProxyType
from typing import Any, Self

import dask.dataframe as dd
import matplotlib.pyplot as plt
from geopandas import GeoDataFrame
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from xarray import DataArray, DataTree

from sidus.logging.warnings import WARN, deprecated_arg_name, sidus_warning
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._spatial_layers import ImageLayer, PointsLayer, ShapesLayer
from sidus.shared._docs import _docstring
from sidus.shared._types import ElementType
from sidus.tools.elements._elements import element_request
from sidus.tools.elements._input_parsers import ElementInputTypes
from sidus.tools.elements._resolver import ElementResolver
from sidus.tools.elements._types import DataElementType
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
        %{tables}s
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
            "table_name": "tables",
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
            strict=False,
        )
        #
        self.sdata = self._resolver.sdata
        """
        The :class:`~spatialdata.SpatialData` containing elements to plot.
        """
        self.ehandler: ElementHandler | None = None
        """
        The :class:`~.ElementHandler` containing resolved elements.

        Will be ``None`` until elements are resolved for plotting.
        """
        imvisible: bool | None = axes_kwargs.pop("imvisible", None)
        #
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
        elements_types_to_plot = self._resolve_elements_to_plot(
            sampleid, images, labels, shapes, points, elements_to_plot
        )
        self._element_types_to_plot = self._check_imvisible_deprecation(
            imvisible=imvisible, elements_to_plot=elements_types_to_plot
        )
        self._rendered = False

    @property
    def coordinate_system(self) -> str | None:
        """Return resolved coordinate system for the active plotting context."""
        if self.ehandler is None:
            resolution_error_msg = (
                "Elements are not resolved. Resolve elements "
                "first to access coordinate system."
            )
            raise ValueError(resolution_error_msg)
        return self.ehandler.coordinate_system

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

        If ``elements_to_plot`` is provided, it takes precedence. Otherwise, if
        ``sampleid`` is provided, all spatial element types will be plotted. If
        neither is provided, element types will be inferred from which of the
        spatial element inputs are provided. If no spatial element inputs are
        provided, all spatial element types will be plotted by default.
        """
        if elements_to_plot is not None:
            elements_to_plot = (
                elements_to_plot if _is_seq(elements_to_plot) else [elements_to_plot]
            )
            return [DataElementType(et) for et in elements_to_plot]
        #
        if sampleid is not None:
            return DataElementType.spatial()
        #
        elements_to_plot = []
        for element_type, model in zip(
            DataElementType.spatial(), [image, labels, shapes, points], strict=True
        ):
            if model is not None:
                elements_to_plot.append(element_type)
        #
        if not elements_to_plot:
            return DataElementType.spatial()
        #
        return elements_to_plot

    def _check_imvisible_deprecation(
        self, *, imvisible: bool | None, elements_to_plot: list[DataElementType]
    ) -> list[DataElementType]:
        if imvisible is None:
            return elements_to_plot
        with sidus_warning():
            warnings.warn(
                WARN.DEPRECATION % ("imvisible", "elements_to_plot"),
                DeprecationWarning,
                stacklevel=2,
            )
            if not imvisible:
                return [et for et in elements_to_plot if et != DataElementType.IMAGES]
            if imvisible and DataElementType.IMAGES not in elements_to_plot:
                elements_to_plot.append(DataElementType.IMAGES)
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

    def resolve(self) -> None:
        """Resolve requests to elements and return idempotent handler."""
        if self.ehandler is not None:
            return
        #
        elements, resolved_context = self._resolver.resolve()
        self.ehandler = ElementHandler(self.sdata, elements, resolved_context)
        # set the plot context
        self.plot_context.context = resolved_context
        if self.plot_context.context.bbox is None:
            bbox = self.ehandler.get_global_bounds()
            self.plot_context.context.bbox = bbox

    def resolve_renderers(self) -> None:
        """Resolve renderers for all elements in the handler."""
        self.resolve()
        for element_type in self._element_types_to_plot:
            layer = self._layer_for_element_type(element_type)
            layer.get_renderers(self.ehandler, self.plot_context)

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        """Pretty print the plot object."""
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        self.resolve_renderers()
        #
        p.text(f"{self.__class__.__name__}(")
        #
        with p.indent(2):
            p.breakable()
            p.text("with Elements:")
        #
        selected_types = set(self.ehandler.element_types).intersection(
            self._element_types_to_plot
        )
        #
        for element_type in DataElementType.spatial():
            if element_type not in selected_types:
                continue
            with p.indent(6):
                for elem in self.ehandler.elements_for(element_type):
                    p.breakable()
                    p.pretty(elem)
                    with p.indent(4):
                        layer = self._layer_for_element_type(element_type)
                        if elem.element_id in layer.renderers:
                            p.breakable()
                            p.pretty(layer.renderers[elem.element_id])
        #
        p.breakable()
        with p.indent(2):
            p.breakable()
            p.text("with Spatial Context:")
        #
        with p.indent(6):
            p.breakable()
            p.text(f"|- Coordinate System: '{self.coordinate_system}'")
            p.breakable()
            p.text("|- BBox: ")
            p.pretty(self.plot_context.context.bbox)
        #
        p.breakable()
        with p.indent(2):
            p.breakable()
            p.text("with Settings:")
        #
        with p.indent(6):
            for style in [
                self.plot_context.fig_style,
                self.plot_context.axes_style,
                self.plot_context.legend_style,
            ]:
                p.breakable()
                p.text("|- ")
                p.pretty(style)
        p.breakable()
        p.text(")")

    def _add_layer(self, element_type: DataElementType, *args, **kwargs) -> Self:
        """Add one request and reset resolved plotting state."""
        request = element_request(element_type, *args, **kwargs)
        self._resolver.add_request(request)
        if self.ehandler is not None:
            self.ehandler = None
        #
        layer = self._layer_for_element_type(element_type)
        layer.clear_renderers()
        #
        if element_type not in self._element_types_to_plot:
            self._element_types_to_plot.append(element_type)
        return self

    def add_image(self, *args, **kwargs) -> Self:
        """Add an image request and reset resolved plotting state."""
        return self._add_layer(DataElementType.IMAGES, *args, **kwargs)

    def add_shapes(self, *args, **kwargs) -> Self:
        """Add a shapes request and reset resolved plotting state."""
        return self._add_layer(DataElementType.SHAPES, *args, **kwargs)

    def add_points(self, *args, **kwargs) -> Self:
        """Add a points request and reset resolved plotting state."""
        return self._add_layer(DataElementType.POINTS, *args, **kwargs)

    def add_labels(self, *args, **kwargs) -> Self:
        """Add a labels request and reset resolved plotting state."""
        return self._add_layer(DataElementType.LABELS, *args, **kwargs)

    def _update_base_styles(
        self,
        ax: Axes | None = None,
        imshow_kwargs: Mapping[str, Any] = MappingProxyType({}),
        labels_kwargs: Mapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        points_kwargs: Mapping[str, Any] = MappingProxyType({}),
        fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **axes_kwargs,
    ) -> None:
        """Update the base styles for the plot context and layers.

        Args:
            ax: The axis to display on. If ``None``, the current axis will
                be used.
            imshow_kwargs: Keyword arguments for the image layer style.
            labels_kwargs: Keyword arguments for the labels layer style.
            shapes_kwargs: Keyword arguments for the shapes layer style.
            points_kwargs: Keyword arguments for the points layer style.
            fig_kwargs: Keyword arguments for the figure style.
            legend_kwargs: Keyword arguments for the legend style.
            axes_kwargs: Keyword arguments for the axes style.
        """
        if ax is not None and fig_kwargs:
            msg = (
                "fig_kwargs cannot be applied when an existing ax is passed "
                "to SpatialPlot.show(). Set figure properties on ax.figure "
                "before calling show(), or omit ax and let SpatialPlot create "
                "the figure."
            )
            raise ValueError(msg)
        #
        if self._rendered or ax is not None:
            self.plot_context.reset_axes(ax=ax)
        #
        self.plot_context.update_styles(
            fig_kwargs=fig_kwargs,
            legend_kwargs=legend_kwargs,
            **axes_kwargs,
        )
        #
        if fig_kwargs and ("figsize" in fig_kwargs or "dpi" in fig_kwargs):
            self._images.clear_renderers()
            self._labels.clear_renderers()
        #
        self._images.update_style(**imshow_kwargs)
        self._labels.update_style(**labels_kwargs)
        self._shapes.update_style(**shapes_kwargs)
        self._points.update_style(**points_kwargs)

    def show(self, ax: Axes | None = None, **kwargs) -> tuple[Figure, Axes]:
        """Show the figure.

        Can be called multiple times to update the figure with new styles
        or elements.

        Args:
            ax: The axis to display on. If ``None``, the current axis will
                be used.
            **kwargs: Keyword arguments for updating the base styles of the
                plot context and layers. See the class docstring for details
                on the available keyword style arguments.
        """
        self._update_base_styles(ax=ax, **kwargs)
        #
        self._rendered = True
        #
        self.resolve()
        self.plot_context.create_axes()
        #
        selected_types = set(self.ehandler.element_types).intersection(
            self._element_types_to_plot
        )
        for element_type in DataElementType.spatial():
            if element_type not in selected_types:
                continue
            layer = self._layer_for_element_type(element_type)
            layer.show(self.ehandler, self.plot_context)
        #
        self.plot_context.ax.set(**self.plot_context.axes_style.kwargs)
        self.plot_context.handle_fontsizes()
        self.plot_context.toggle_axes_visibility()
        self.plot_context.set_axes_extent()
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
        rows = ceil(len(args) / columns)
        self.fig = plt.figure(**self._fig_defaults(kwargs))
        self.axs = []
        #
        for i, pl in enumerate(args):
            pl.plot_context.reset_axes(
                ax=self.fig.add_subplot(rows, columns, i + 1, autoscale_on=True)
            )
            self.axs.append(pl.plot_context.ax)
            pl.show()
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
