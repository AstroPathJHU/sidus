"""
basic class for graphing and visualizing things
"""

from collections.abc import Mapping, MutableMapping
from dataclasses import asdict
from math import ceil
from types import MappingProxyType
from typing import Any, Self

from dask import dataframe as dd
import matplotlib.pyplot as plt
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging.warnings import deprecated_arg_name
from sidus.shared._docs import _docstring
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.tools.elements._elements import DataElementType, ElementRequest
from sidus.tools.elements._resolver import (
    resolve_annotated_elements,
    ElementResolver,
)
from sidus.tools.handlers._handler import ElementHandler


@_docstring.interpd
class VizBase:
    """
    class to hold visualization methods

    Args:
        %(data)s
        %(sampleid)s
        %(images)s
        %(labels)s
        %(shapes)s
        %(points)s
        %(tables)s
        %(coordinate_system)s
        %(bbox)s
        %(column)s
        %(groups)s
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
            "images_element_id": "images",
            "labels_element_id": "labels",
            "shapes_element_id": "shapes",
            "points_element_id": "points",
            "table_name": "tables",
            "bb": "bbox",
        },
    )
    def __init__(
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
        shapes_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        points_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        fig_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        legend_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        axes_visible: bool = True,
        fontsize: int = 6,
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
        self.plot_context = self._build_plot_context(
            ax=ax,
            fig_kwargs=fig_kwargs,
            axes_kwargs=kwargs,
            legend_kwargs=legend_kwargs,
            axes_visible=axes_visible,
            fontsize=fontsize,
            imshow_kwargs=imshow_kwargs,
            shapes_kwargs=shapes_kwargs,
            points_kwargs=points_kwargs,
        )
        #
        self._fig_kwargs = asdict(self.plot_context.fig_style)
        self._axes_kwargs = asdict(self.plot_context.axes_style)
        self._fontsize_dict = asdict(self.plot_context.fontsize_style)

    @property
    def coordinate_system(self) -> str | None:
        """Return resolved coordinate system for the active plotting context."""
        if self.ehandler is None:
            raise ValueError(
                "Elements are not resolved. Resolve elements "
                "first to access coordinate system."
            )
        return self.ehandler.coordinate_system

    def _add_request(
        self,
        element_type: DataElementType | str | None = None,
        element_id: str | None = None,
        sampleid: str | None = None,
        name: str | None = None,
        *,
        request: ElementRequest | None = None,
        **kwargs,
    ) -> Self:
        """Add one request and invalidate resolved plotting state."""
        self._resolver.add_request(
            element_type=element_type,
            element_id=element_id,
            sampleid=sampleid,
            name=name,
            request=request,
            **kwargs,
        )
        #
        if self.ehandler is not None:
            self.ehandler = None
        #
        return self

    def add_image(self, *args, **kwargs) -> Self:
        """Add an image request and invalidate resolved plotting state."""
        return self._add_request(DataElementType.IMAGES, *args, **kwargs)

    def add_shapes(self, *args, **kwargs) -> Self:
        """Add a shapes request and invalidate resolved plotting state."""
        return self._add_request(DataElementType.SHAPES, *args, **kwargs)

    def resolve(self) -> None:
        """Resolve requests to elements and return idempotent handler."""
        if self.ehandler is not None:
            return
        #
        _ = self._resolver.resolve()
        elements, resolved_context = resolve_annotated_elements(self._resolver)
        self.ehandler = ElementHandler(self.sdata, elements, resolved_context)
        #
        self.plot_context.context = resolved_context
        if self.plot_context.context.bbox is None:
            bbox = self.ehandler.get_global_bounds()
            self.plot_context.context.bbox = bbox

    def _build_plot_context(self, **kwargs) -> PlotContext:
        """Build a plotting context from current request and style state."""
        return PlotContext(context=self._resolver.context, **kwargs)

    def _handle_fonts(self, ymax_def=None, xmax_def=None):
        self.plot_context.handle_fontsizes(
            xmax_tick=xmax_def, ymax_tick=ymax_def
        )

    def show(self):
        """
        show the figure
        """
        self.resolve()
        self.plot_context.create_axes()


class SubPlots:
    """
    Class to create subplots and apply formatting.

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
