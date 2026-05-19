"""
basic class for graphing and visualizing things
"""

from math import ceil
from types import MappingProxyType
from typing import Any, Mapping, MutableMapping

from dask import dataframe as dd
from cycler import cycler
from matplotlib import font_manager
import matplotlib.pyplot as plt
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.shared._docs import _docstring
from sidus.tools.sdata_utils._handler import ElementHandler


@_docstring.interpd
class VizBase:
    """
    class to hold visualization methods

    Args:
        data: A :class:`~spatialdata.SpatialData`, SpatialElement, or
            :class:`~anndata.AnnData` instance containing elements.
        %(element_sampleid)s
        %(element_coordinate_system)s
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
        data: (
            SpatialData
            | DataArray
            | DataTree
            | GeoDataFrame
            | dd.DataFrame
            | None
        ) = None,
        sampleid: str | int | Mapping[str, Any] | list | None = None,
        coordinate_system: str | None = None,
        ax=None,
        fig_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        legend_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        axes_visible: bool = True,
        fontsize: int = 6,
        **kwargs,
    ):
        #
        self.ehandler, kwargs = self._get_element_handler(
            data, sampleid, coordinate_system, **kwargs
        )
        #
        self._fig_defaults(fig_kwargs)
        self._axes_visible = axes_visible
        self.ax = ax
        self.fig = None
        self._legend_kwargs = dict(legend_kwargs)
        self._axes_defaults(**kwargs)
        self._set_fontsize_dict(fontsize)
        #

    @property
    def coordinate_system(self) -> str:
        """
        The validated coordinate system for elements to plot.
        """
        return self.ehandler.coordinate_system

    def _get_element_handler(
        self,
        data: (
            SpatialData
            | DataArray
            | DataTree
            | GeoDataFrame
            | dd.DataFrame
            | None
        ),
        sampleid: str | int | Mapping[str, Any] | list | None,
        coordinate_system: str | None,
        **kwargs,
    ):
        """
        get the elements to plot based on the kwargs and the sdata.

        Args:
            data: A :class:`~spatialdata.SpatialData`, SpatialElement, or
                :class:`~anndata.AnnData` instance containing elements.
            sampleid: The sample ID for the elements to plot.
            coordinate_system: The coordinate system for the elements to plot.
            **kwargs: Additional keyword arguments for element selection.
        """
        element_kwargs = {}
        for element in ["images", "labels", "shapes", "points"]:
            label = f"{element}_element_id"
            element_kwargs[label] = kwargs.pop(label, None)
        #
        element_kwargs["scale"] = kwargs.pop("scale", None)
        element_kwargs["bb"] = kwargs.pop("bb", None)
        element_kwargs["groups"] = kwargs.pop("groups", None)
        element_kwargs["column"] = kwargs.pop("column", None)
        #
        ehandler = ElementHandler(
            data=data,
            sampleid=sampleid,
            coordinate_system=coordinate_system,
            **element_kwargs,
        )
        return ehandler, kwargs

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
