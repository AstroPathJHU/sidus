"""basic class for graphing and visualizing things."""

from collections.abc import Mapping, MutableMapping
from math import ceil
from types import MappingProxyType
from typing import Any, Self

import matplotlib.pyplot as plt
from dask import dataframe as dd
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging.warnings import deprecated_arg_name
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._spatial_layers import (
    ImageLayer,
    PointsLayer,
    ShapesLayer,
)
from sidus.shared._docs import _docstring
from sidus.tools.elements._elements import (
    SPATIAL_ELEMENT_TYPES,
    DataElementType,
    ElementRequest,
    element,
)
from sidus.tools.elements._resolver import (
    ElementResolver,
    resolve_annotated_elements,
)
from sidus.tools.handlers._handler import ElementHandler


@_docstring.interpd
class SpatialPlot:
    """class to hold visualization methods.

    Args:
        %(data_args)s
        %(sampleid_args)s
        %(images_args)s
        %(labels_args)s
        %(shapes_args)s
        %(points_args)s
        %(tables_args)s
        %(coordinate_system_args)s
        %(bbox_args)s
        %(column_args)s
        %(groups_args)s
        ax: the axis to display on
        fig_kwargs: A mapping of keyword arguments passed to ``plt.figure``
        legend_kwargs: A mapping of keyword arguments passed to the legend.
            Note, will currently only be applied if the figure already has
            a legend definition.
        axes_visible: whether or not to turn of the axis (Default: True)
        fontsize: A fontsize, all fonts in the figure will be relative to this
            fontsize. Set to ``None`` to turn off font handling.
        **kwargs: A mapping of keyword arguments passed to ``plt.axes``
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
            "imvisible": "imshow_kwargs",
        }
    )
    # pylint: disable=too-many-arguments
    def __init__(  # noqa: PLR0913
        self,
        data: SpatialData | None = None,
        sampleid: (
            str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None
        ) = None,
        *,
        images: (
            str | list | Mapping[str, Any] | DataArray | DataTree | None
        ) = None,
        labels: (
            str | list | Mapping[str, Any] | DataArray | DataTree | None
        ) = None,
        shapes: str | list | Mapping[str, Any] | GeoDataFrame | None = None,
        points: str | list | Mapping[str, Any] | dd.DataFrame | None = None,
        column: (
            str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None
        ) = None,
        groups: (
            str | list[str] | Mapping[str, Any] | list[Mapping[str, Any]] | None
        ) = None,
        coordinate_system: str | None = None,
        bbox: tuple | None = None,
        scale: str | int | None = None,
        ax=None,
        imshow_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        labels_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        shapes_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        points_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        fig_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        legend_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        elements_to_plot: list[DataElementType | str] | None = None,
        **kwargs,
    ):
        #
        self._resolver = ElementResolver.from_inputs(
            data=data,
            sampleid=sampleid,
            images=images,
            labels=labels,
            shapes=shapes,
            points=points,
            column=column,
            groups=groups,
            coordinate_system=coordinate_system,
            bbox=bbox,
            scale=scale,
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
        self.plot_context = PlotContext(
            context=self._resolver.context,
            ax=ax,
            fig_kwargs=fig_kwargs,
            axes_kwargs=kwargs,
            legend_kwargs=legend_kwargs,
        )
        #
        self._images = ImageLayer(imshow_kwargs=imshow_kwargs)
        self._labels = ImageLayer(imshow_kwargs=labels_kwargs)
        self._shapes = ShapesLayer(
            legend_kwargs=self.plot_context.legend_style.to_kwargs(),
            shapes_kwargs=shapes_kwargs,
        )
        self._points = PointsLayer(
            legend_kwargs=self.plot_context.legend_style.to_kwargs(),
            points_kwargs=points_kwargs,
        )
        #
        self._element_types_to_plot = (
            [DataElementType(et) for et in elements_to_plot]
            if elements_to_plot is not None
            else SPATIAL_ELEMENT_TYPES
        )

    @property
    def coordinate_system(self) -> str | None:
        """Return resolved coordinate system for the active plotting context."""
        if self.ehandler is None:
            resolution_error_msg = (
                "Elements are not resolved. Resolve elements first to access "
                "coordinate system."
            )
            raise ValueError(resolution_error_msg)
        return self.ehandler.coordinate_system

    def _add_layer(self, request: ElementRequest) -> Self:
        """Add one request and invalidate resolved plotting state."""
        self._resolver.add_request(request=request)
        if self.ehandler is not None:
            self.ehandler = None
        return self

    def add_image(self, *args, **kwargs) -> Self:
        """Add an image request and invalidate resolved plotting state."""
        return self._add_layer(element(DataElementType.IMAGES, *args, **kwargs))

    def add_shapes(self, *args, **kwargs) -> Self:
        """Add a shapes request and invalidate resolved plotting state."""
        return self._add_layer(element(DataElementType.SHAPES, *args, **kwargs))

    def add_points(self, *args, **kwargs) -> Self:
        """Add a points request and invalidate resolved plotting state."""
        return self._add_layer(element(DataElementType.POINTS, *args, **kwargs))

    def add_labels(self, *args, **kwargs) -> Self:
        """Add a labels request and invalidate resolved plotting state."""
        return self._add_layer(element(DataElementType.LABELS, *args, **kwargs))

    def resolve(self) -> None:
        """Resolve requests to elements and return idempotent handler."""
        if self.ehandler is not None:
            return
        #
        _ = self._resolver.resolve()
        elements, resolved_context = resolve_annotated_elements(self._resolver)
        self.ehandler = ElementHandler(self.sdata, elements, resolved_context)
        # set the plot context
        self.plot_context.context = resolved_context
        if self.plot_context.context.bbox is None:
            bbox = self.ehandler.get_global_bounds()
            self.plot_context.context.bbox = bbox

    def _repr_pretty_(self, p, cycle):
        """Pretty print the plot object."""
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        self.resolve()
        #
        p.text(f"{self.__class__.__name__}(")
        p.breakable()
        #
        with p.indent(2):
            p.breakable()
            p.text("with Elements:")
        #
        selected_types = set(self.ehandler.element_types)
        #
        for element_type in self._element_types_to_plot:
            if element_type not in selected_types:
                continue
            with p.indent(6):
                for elem in self.ehandler.elements_for(element_type):
                    p.breakable()
                    p.pretty(elem)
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
                self._images.style,
                self._shapes.style,
                self._points.style,
            ]:
                p.breakable()
                p.text("|- ")
                p.pretty(style)
        p.breakable()
        p.text(")")

    def show(self):
        """Show the figure."""
        self.resolve()
        self.plot_context.create_axes()
        #
        selected_types = set(self.ehandler.element_types)
        for element_type in self._element_types_to_plot:
            if element_type not in selected_types:
                continue
            if element_type == DataElementType.IMAGES:
                self._images.show(self.ehandler, self.plot_context)
            elif element_type == DataElementType.LABELS:
                self._labels.show(self.ehandler, self.plot_context)
            elif element_type == DataElementType.SHAPES:
                self._shapes.show(self.ehandler, self.plot_context)
            elif element_type == DataElementType.POINTS:
                self._points.show(self.ehandler, self.plot_context)
        #
        self.plot_context.ax.set(**self.plot_context.axes_style.kwargs)
        self.plot_context.handle_fontsizes()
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

    def __init__(self, *args, columns=2, set_aspect=True, **kwargs):
        #
        rows = ceil(len(args) / columns)
        self.fig = plt.figure(**self._fig_defaults(kwargs))
        self.axs = []
        #
        for i, pl in enumerate(args):
            pl.ax = self.fig.add_subplot(
                rows, columns, i + 1, autoscale_on=True
            )
            self.axs.append(pl.ax)
            pl.show()
        #
        if set_aspect:
            for ax in self.axs:
                ax.set_aspect("equal", adjustable="box")

    def _fig_defaults(self, fig_kwargs):
        #
        fig_kwargs = dict(fig_kwargs)
        fig_kwargs.setdefault("layout", "constrained")
        fig_kwargs.setdefault("figsize", (4, 4))
        fig_kwargs.setdefault("dpi", 200)
        #
        return fig_kwargs
