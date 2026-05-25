"""
basic class for graphing and visualizing things
"""

from collections.abc import Mapping, MutableMapping
from math import ceil
from types import MappingProxyType
from typing import Any, Self

from dask import dataframe as dd
from cycler import cycler
from matplotlib import font_manager
import matplotlib.pyplot as plt
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.shared._docs import _docstring
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.tools.elements._elements import DataElementType, ElementRequest
from sidus.tools.elements._resolver import (
    build_element_requests,
    resolve_element_requests,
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
        images_element_id: (
            str | list | Mapping[str, Any] | DataArray | DataTree | None
        ) = None,
        labels_element_id: (
            str | list | Mapping[str, Any] | DataArray | DataTree | None
        ) = None,
        shapes_element_id: (
            str | list | Mapping[str, Any] | GeoDataFrame | None
        ) = None,
        points_element_id: (
            str | list | Mapping[str, Any] | dd.DataFrame | None
        ) = None,
        bb: tuple | None = None,
        **kwargs,
    ):
        if images is None and images_element_id is not None:
            images = images_element_id
        if labels is None and labels_element_id is not None:
            labels = labels_element_id
        if shapes is None and shapes_element_id is not None:
            shapes = shapes_element_id
        if points is None and points_element_id is not None:
            points = points_element_id
        if bbox is None and bb is not None:
            bbox = bb
        #
        sdata, self._requests, self._request_context = build_element_requests(
            data,
            sampleid,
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
        self.sdata = sdata
        """
        The :class:`~spatialdata.SpatialData` containing elements to plot.
        """
        self.ehandler: ElementHandler | None = None
        """
        The :class:`~.ElementHandler` containing resolved elements.

        Will be ``None`` until elements are resolved for plotting.
        """
        self._resolved = False
        self._imshow_kwargs = dict(imshow_kwargs)
        self._shapes_kwargs = dict(shapes_kwargs)
        self._points_kwargs = dict(points_kwargs)
        self._fig_defaults(fig_kwargs)
        self._axes_visible = axes_visible
        self.ax = ax
        self.fig = None
        self._legend_kwargs = dict(legend_kwargs)
        self._axes_defaults(**kwargs)
        self._set_fontsize_dict(fontsize)
        self.plot_context = self._build_plot_context(fontsize=fontsize)
        self.resolve()

    @property
    def coordinate_system(self) -> str | None:
        """Return resolved coordinate system for the active plotting context."""
        if self.ehandler is None:
            return self._request_context.coordinate_system
        return self.ehandler.coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, value: str | None):
        """Set coordinate system and invalidate resolved state as needed."""
        self._request_context.coordinate_system = value
        if self.ehandler is not None:
            self.ehandler.coordinate_system = value

    def _invalidate_resolution(self) -> None:
        """Reset cached element resolution state."""
        self._resolved = False
        self.ehandler = None

    def add_request(
        self,
        *,
        element_type: DataElementType | str | None = None,
        element_id: str | None = None,
        sampleid: str | None = None,
        name: str | None = None,
        request: ElementRequest | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add one request and invalidate resolved plotting state."""
        if request is None:
            if isinstance(element_type, str):
                element_type = DataElementType(element_type)
            request = ElementRequest(
                name=name,
                element_id=element_id,
                element_type=element_type,
                sampleid=sampleid,
                kwargs=dict(kwargs or {}),
            )
        self._requests.element_requests.append(request)
        self._invalidate_resolution()
        return self

    def add_image(
        self,
        element_id: str,
        *,
        sampleid: str | None = None,
        name: str | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add an image request and invalidate resolved plotting state."""
        return self.add_request(
            element_type=DataElementType.IMAGES,
            element_id=element_id,
            sampleid=sampleid,
            name=name,
            kwargs=kwargs,
        )

    def add_shapes(
        self,
        element_id: str,
        *,
        sampleid: str | None = None,
        name: str | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Self:
        """Add a shapes request and invalidate resolved plotting state."""
        return self.add_request(
            element_type=DataElementType.SHAPES,
            element_id=element_id,
            sampleid=sampleid,
            name=name,
            kwargs=kwargs,
        )

    def resolve(self) -> ElementHandler:
        """Resolve requests to elements and return idempotent handler."""
        if self._resolved and self.ehandler is not None:
            return self.ehandler
        if self.sdata is None:
            raise ValueError("No data provided to resolve elements from.")
        resolved_sdata, resolved_elements, resolved_context = (
            resolve_element_requests(
                data=self.sdata,
                request_set=self._requests,
                context=self._request_context,
            )
        )
        self.sdata = resolved_sdata
        self._request_context = resolved_context
        self.ehandler = ElementHandler(
            self.sdata,
            resolved_elements,
            self._request_context,
        )
        if self.ehandler.context.bbox is None:
            try:
                self.ehandler.context.bbox = self.ehandler.get_global_bounds()
            except ValueError:
                # Keep lazy behavior for cases without computable extents.
                pass
        self._resolved = True
        return self.ehandler

    def _build_plot_context(self, fontsize: int | None = 6) -> PlotContext:
        """Build a plotting context from current request and style state."""
        return PlotContext(
            context=self._request_context,
            ax=self.ax,
            fig_kwargs=self._fig_kwargs,
            axes_kwargs=self._axes_kwargs,
            legend_kwargs=self._legend_kwargs,
            imshow_kwargs=self._imshow_kwargs,
            shapes_kwargs=self._shapes_kwargs,
            points_kwargs=self._points_kwargs,
            axes_visible=self._axes_visible,
            fontsize=fontsize,
        )

    def _resolve_elements(self):
        """
        resolve elements for plotting
        """
        self.resolve()

    @staticmethod
    def _init_default_kwd_dict(
        kwargs: Mapping[str, Any], new_kwarg_element: str
    ) -> dict:
        #
        kwargs = dict(kwargs)
        #
        if new_kwarg_element in kwargs:
            return dict(kwargs[new_kwarg_element])
        #
        return {}

    def _fig_defaults(self, fig_kwargs):
        #
        fig_kwargs = dict(fig_kwargs)
        fig_kwargs.setdefault("layout", "constrained")
        fig_kwargs.setdefault("figsize", (3, 3))
        fig_kwargs.setdefault("dpi", 200)
        #
        self._fig_kwargs = fig_kwargs

    def _axes_defaults(self, **axes_kwargs):
        #
        self._axes_kwargs = dict(axes_kwargs)
        #
        # self._axes_kwargs.setdefault("labelpad", 3.0)
        # self._axes_kwargs.setdefault("titlecolor", 555555)
        # self._axes_kwargs.setdefault("edgecolor", 555555)
        # self._axes_kwargs.setdefault("linewidth", 1)
        self._axes_kwargs.setdefault(
            "prop_cycle",
            cycler(
                color=[
                    "#0173b2",
                    "tab:orange",
                    "#029e73",
                    "#D55E00",
                    "#cc78bc",
                    "#ca9161",
                    "#fbafe4",
                    "#949494",
                    "#ece133",
                    "#56b4e9",
                    # "#0072B2",
                    # "#009E73",
                    # "#D55E00",
                    # "#CC79A7",
                    # "#F0E442",
                    # "#56B4E9",
                ],
            ),
        )
        #

    def _set_fontsize_dict(self, fontsize):
        #
        fontsize_dict = {}
        #
        if fontsize is not None:
            fontsize_dict.setdefault("x-large", fontsize + 2)
            fontsize_dict.setdefault("large", fontsize + 1)
            fontsize_dict.setdefault("medium", fontsize)
            fontsize_dict.setdefault("small", fontsize - 1)
            fontsize_dict.setdefault("x-small", fontsize - 2)
            fontsize_dict.setdefault("xx-small", fontsize - 3)
        #
        self._fontsize_dict = fontsize_dict

    def _handle_tick_fonts(self, tick_id, max_def=None, ax=None):
        #
        if ax is None:
            ax = self.ax
        tick_min, tick_max = getattr(ax, f"get_{tick_id}lim")()
        # invert if needed
        if tick_max < tick_min:
            tick_min, tick_max = tick_max, tick_min
        # bound to max input
        if max_def is not None:
            tick_max = max_def
        # bound to tick limits
        ticks = [
            tick
            for tick in getattr(ax, f"get_{tick_id}ticks")()
            if tick_min <= tick <= tick_max
        ]
        # set new ticks
        if self._fig_kwargs.get("facecolor", "white") == "white":
            c = "black"
        else:
            c = "white"
        #
        getattr(ax, f"set_{tick_id}ticks")(ticks)
        getattr(ax, f"set_{tick_id}ticklabels")(
            getattr(ax, f"get_{tick_id}ticklabels")(),
            fontsize=self._fontsize_dict["xx-small"],
            # fontname="arial",
            color=c,
        )

    def _handle_fonts(self, ymax_def=None, xmax_def=None):
        #
        if not self._fontsize_dict:
            return
        #
        # self.ax.set_xticklabels(
        #    self.ax.get_xticklabels(), fontsize=self._fontsize_dict["x-small"]
        # )
        if self._fig_kwargs.get("facecolor", "white") == "white":
            c = "black"
        else:
            c = "white"
        #
        self.ax.set_title(
            self.ax.get_title(),
            # fontname="arial",
            fontsize=self._fontsize_dict["small"],
            color=c,
        )
        self.ax.set_ylabel(
            self.ax.get_ylabel(),
            # fontname="arial",
            fontsize=self._fontsize_dict["xx-small"],
            color=c,
        )
        self.ax.set_xlabel(
            self.ax.get_xlabel(),
            # fontname="arial",
            fontsize=self._fontsize_dict["xx-small"],
            color=c,
        )
        #
        self._handle_tick_fonts("x", max_def=xmax_def)
        #
        self._handle_tick_fonts("y", max_def=ymax_def)

    def _create_fig(self):
        """
        create a figure if it does not exist
        """
        # if self.ax is not None:
        #    self.ax.set(**self._axes_kwargs)
        if self.ax is None:  # else:
            self.fig = plt.figure(**self._fig_kwargs)
            self.ax = plt.axes()

        if not self._axes_visible:
            self.ax.axis("off")

    def show(self):
        """
        show the figure
        """
        self._create_fig()

    def add_arial(self):
        """
        add arial font to sys fonts
        """
        font_files = font_manager.findSystemFonts(fontpaths=None, fontext="ttf")
        #
        prop = None
        #
        for font_file in font_files:
            if "arial.ttf" in font_file:
                font_manager.fontManager.addfont(font_file)
                prop = font_manager.FontProperties(fname=font_file)
        #
        if prop is None:
            print("warning no arial font in fonts")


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
