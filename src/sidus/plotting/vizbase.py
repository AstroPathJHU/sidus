"""
basic class for graphing and visualizing things
"""

from collections.abc import Mapping
from math import ceil
from types import MappingProxyType
from typing import Any, Optional, Union

from anndata import AnnData
from anndata._core.views import ArrayView
from cycler import cycler
from geopandas import GeoDataFrame
import holoviews as hv
import numpy as np
from matplotlib.colors import rgb2hex
from matplotlib.pyplot import get_cmap
from matplotlib import font_manager
import matplotlib.pyplot as plt
from pandas import DataFrame
import panel as pn
import param
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from spatialdata import SpatialData

from ..tools._utils import _is_discrete, _series_to_category
from ..shared._constants import PlotOptions, PlotDocs
from ..shared._docs import _docstring


class VizBase:
    """
    class to hold visualization methods

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object which has
            the *sidus* keys added.
        ax: the axis to display on
        axes_visible: whether or not to turn of the axis (Default: True)
        fig_kwargs: A mapping of keyword arguments passed to ``plt.figure``
        legend_kwargs: A mapping of keyword arguments passed to the legend.
            Note, will currently only be applied if the figure already has
            a legend definition.
        fontsize: A fontsize, all fonts in the figure will be relative to this
            fontsize. Set to ``None`` to turn off font handling.
        **kwargs: A mapping of keyword arguments passed to ``plt.axes``
    """

    def __init__(
        self,
        sdata: Optional[SpatialData] = None,
        ax=None,
        axes_visible: Optional[bool] = True,
        fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),
        fontsize: Optional[int] = 8,
        **kwargs,
    ):
        #
        if sdata is not None and not isinstance(sdata, SpatialData):
            if isinstance(sdata, GeoDataFrame):
                raise TypeError(
                    "sdata must be an instance of spatialdata.SpatialData, "
                    "use shapes_element_id for GeoDataFrame input."
                )
            raise TypeError(
                "sdata must be an instance of spatialdata.SpatialData"
            )
        self.sdata = sdata if sdata is not None else SpatialData()
        #
        self.__fig_defaults(fig_kwargs)
        self.__axes_visible = axes_visible
        self.ax = ax
        self.fig = None
        self._legend_kwargs = dict(legend_kwargs)
        self.__axes_defaults(**kwargs)
        self.__set_fontsize_dict(fontsize)
        #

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

    def __fig_defaults(self, fig_kwargs):
        #
        fig_kwargs = dict(fig_kwargs)
        fig_kwargs.setdefault("layout", "constrained")
        fig_kwargs.setdefault("figsize", (3, 3))
        fig_kwargs.setdefault("dpi", 200)
        #
        self._fig_kwargs = fig_kwargs

    def __axes_defaults(self, **axes_kwargs):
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

    def __set_fontsize_dict(self, fontsize):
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

    def __create_fig(self):
        """
        create a figure if it does not exist
        """
        # if self.ax is not None:
        #    self.ax.set(**self._axes_kwargs)
        if self.ax is None:  # else:
            self.fig = plt.figure(**self._fig_kwargs)
            self.ax = plt.axes()

        if not self.__axes_visible:
            self.ax.axis("off")

    def show(self):
        """
        show the figure
        """
        self.__create_fig()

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
    """

    def __init__(self, *args, columns=2, set_aspect=True, **kwargs):
        #
        rows = ceil(len(args) / columns)
        self.fig = plt.figure(**self.__fig_defaults(kwargs))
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

    def __fig_defaults(self, fig_kwargs):
        #
        fig_kwargs = dict(fig_kwargs)
        fig_kwargs.setdefault("layout", "constrained")
        fig_kwargs.setdefault("figsize", (4, 4))
        fig_kwargs.setdefault("dpi", 200)
        #
        return fig_kwargs


_docstring.interpd.update(PlotDocs.BASIC)


def ensure_backend(backend="bokeh"):
    """ensure backend exists"""
    if backend not in hv.Store.renderers:
        hv.extension(backend)
        pn.extension()


@_docstring.interpd
class HVSDataPlotBase(param.Parameterized):
    """
    Base class for plotting SpatialData Tables using param and holoviews.

    This sets up the basic parameters and methods for indexing into a
    :class:`~spatialdata.SpatialData` object and plotting the data in
    the different tables of that object.

    Args:
        sdata: %(SDATA)s
        table_name: %(TABLE_NAME)s
    """

    sdata = param.ClassSelector(class_=SpatialData, doc=PlotDocs.SDATA)
    table_name = param.Selector(
        default=None, objects=[], doc=PlotDocs.TABLE_NAME
    )
    basis = param.Selector(default=None, objects=[], doc=PlotDocs.BASIS)
    var_column = param.Selector(
        default=None, objects=[], doc=PlotDocs.VAR_COLUMN
    )
    layer = param.Selector(default=None, objects=[], doc=PlotDocs.LAYER)
    colorby = param.Selector(default=None, objects=[], doc=PlotDocs.COLORBY)
    groupby = param.Selector(default=None, objects=[], doc=PlotDocs.GROUPBY)
    kind = param.Selector(default=None, objects=[], doc=PlotDocs.KIND)
    uselog = param.Selector(
        default=False,
        objects=["log1p", "log", "log1px", "logx", "log1py", "logy", False],
        doc=PlotDocs.USELOG,
    )
    var_type = param.String(default=None)
    colorby_groups = param.ListSelector(default=["All"])
    groupby_groups = param.ListSelector(default=["All"])

    def __init__(
        self,
        sdata: SpatialData,
        table_name=None,
        column=None,
        colorby_groups=None,
        groupby_groups=None,
        plot_options=None,
        **params,
    ):
        #
        if not sdata.tables:
            raise ValueError(
                "SpatialData object must contain at least one table."
            )
        #
        if isinstance(column, list):
            self.columns = column
            column = None
        else:
            self.columns = [column]
        #
        if isinstance(table_name, list):
            self.table_names = table_name
            table_name = None
        else:
            self.table_names = [table_name]
        #
        super().__init__(
            sdata=sdata,
            table_name=table_name,
            colorby_groups=self._update_grouping_input(colorby_groups),
            groupby_groups=self._update_grouping_input(groupby_groups),
            **params,
        )
        # This is done here because the number of allowed inputs can vary.
        self.column = pn.widgets.MultiChoice(
            options=[],
            name="Column",
            description=PlotDocs.COLUMN,
            width=275,
            min_width=200,
            max_width=300,
            height=90,
            min_height=90,
            max_height=90,
            height_policy="fixed",
        )
        self.handle_column_input(column)
        self.update_plot_options(plot_options)
        self._init_cmap = self.cmap = self.plot_options.pop("cmap", None)
        self._adata_nunique = {"obs": None, "var": None}
        self.update_sdata(sdata)

    @property
    def adata(self) -> AnnData:
        """Returns the AnnData object for the currently selected table."""
        return self.sdata[self.table_name]

    def _update_grouping_input(self, grouping):
        if grouping is None:
            return ["All"]
        if isinstance(grouping, str):
            return [grouping]
        return grouping

    def handle_column_input(self, column):
        """handle the column input"""
        self.column_id = None
        if column is None:
            return
        column = [column] if isinstance(column, str) else column
        if isinstance(column, dict):
            self.column_id = list(column.keys())[0]
            column = list(column.values())
        if not isinstance(column, list):
            raise ValueError("column must be a string, list or dict")
        with param.parameterized.discard_events(self):
            self.column.value = column

    def update_plot_options(self, plot_options):
        """
        Update the plot options based on the plot `kind`
        """
        self.plot_options = getattr(PlotOptions, self.kind.upper()).copy()
        if self.kind == "histogram":
            self.legend_options = {
                "legend_opts": self.plot_options.pop("legend_opts")
            }
        else:
            self.legend_options = None
        if plot_options is not None:
            self.plot_options.update(plot_options)

    def _update_param(self, param_name: str, new_params, ndims=2):
        """
        Updates a parameters objects and sets the parameter if not already set.
        """
        c_param = getattr(self, param_name)
        c_param_param = getattr(self.param, param_name)
        if isinstance(c_param_param, param.Integer):
            c_param_param.bounds = new_params
        else:
            c_param_param.objects = new_params
        #
        with param.parameterized.discard_events(self):
            # list selectors of n dims
            if isinstance(c_param_param, param.ListSelector):
                #
                if isinstance(ndims, str) and ndims == "reset":
                    setattr(self, param_name, new_params)
                    return
                #
                c_new_params = c_param
                for dim in range(ndims):
                    if c_new_params[dim] not in new_params:
                        c_new_params[dim] = new_params[dim]
                if c_new_params != c_param:
                    setattr(self, param_name, c_new_params)
            # integer selectors inside range
            elif isinstance(c_param_param, param.Integer):
                if c_param > new_params[1]:
                    setattr(self, param_name, new_params[1])
            # single string selectors in categories
            elif c_param not in new_params:
                setattr(self, param_name, new_params[0])

    def update_sdata(self, new_sdata: SpatialData):
        """
        Dynamically update the ``sdata`` instance and refresh table options.
        """
        self.sdata = new_sdata
        self._update_param("table_name", list(new_sdata.tables.keys()))
        self._on_table_change()

    def update_layer_options(self):
        """Update ``layer`` options based on the selected ``table_name``."""
        layers = list(self.adata.layers.keys())
        if "X" not in layers:
            layers.insert(0, "X")
        #
        self._update_param("layer", layers)

    def update_adata_unique(self):
        """
        Update ``_adata_nunique`` dict for obs and var nunique elements.

        These are referenced later when updating the options for the plot.
        """
        self._adata_nunique["obs"] = self.adata.obs.nunique()
        self._adata_nunique["var"] = self.adata.var.nunique()

    def update_var_column_options(self):
        """
        Update ``var_column`` options based on the selected ``table_name``.

        These are used to color the plots by a particular column in ``var``.
        The column should be categorical, thus columns with types of 'object',
        'category', or 'int' and less than 50 unique values are included.
        """
        var_cols = ["None"] + list(
            set(
                self.adata.var.select_dtypes(
                    ["object", "category", "int"]
                ).columns.tolist()
                + self.adata.var.columns[
                    self._adata_nunique["var"] < 50
                ].tolist()
            )
        )
        #
        self._update_param("var_column", var_cols)

    def _update_obs_column_options(self) -> list[str]:
        """on obs basis options"""
        obs_cols_numeric = self.adata.obs.select_dtypes(
            include=np.number
        ).columns
        obs_cols_nunique = self.adata.obs.columns[
            self._adata_nunique["obs"] > 5
        ]
        return list(set(obs_cols_numeric) & set(obs_cols_nunique))

    def _update_var_column_options(self):
        """on var basis options check for var_column"""
        if self.var_column not in (None, "None"):
            return list(self.adata.var.loc[:, self.var_column].unique())
        return self.adata.var_names.tolist()

    def _update_var_columns_column_options(self):
        """on var columns basis options"""
        return self.adata.var.select_dtypes(include=np.number).columns.tolist()

    def _filter_adata_on_groups(self, groups=None) -> AnnData:
        """
        Filter ``adata`` based on the selected groups.

        Groups should be a tuple of (element, column, values) where element
        is the element to filter on (``obs`` or ``var_columns``), column is
        the column to filter on from the element, and values are the values
        in the column to filter on.
        """
        if groups is None:
            return self.adata
        #
        if groups[0] == "var_columns":
            return self.adata[
                :, self.adata.var.loc[:, groups[1]].isin(groups[2])
            ]
        #
        return self.adata[self.adata.obs.loc[:, groups[1]].isin(groups[2])]

    def _get_obs_data(self, adata: AnnData, column=None):
        """
        See method :meth:`~.MetricsPlotBase._get_data`
        """
        return adata.obs.loc[:, column]

    def _layer(
        self,
        adata: AnnData,
        ravel: Optional[bool] = True,
    ):
        #
        if self.layer is not None and self.layer != "X":
            _x = adata.layers[self.layer]
        else:
            _x = adata.X
        #
        if isspmatrix_coo(_x):
            _x = csr_matrix(_x)  # COO not subscriptable
        #
        if issparse(_x):
            _x.eliminate_zeros()
            _x = _x.todense()
        #
        if ravel:
            return np.ravel(_x)
        #
        return _x

    def _get_var_data(
        self,
        adata: AnnData,
        column: Optional[Union[list[str], str]] = None,
        ravel: Optional[bool] = True,
    ):
        """
        See method :meth:`~.MetricsPlotBase._get_data`
        """
        if column is not None:
            if self.var_column not in (None, "None"):
                adata = adata[
                    :,
                    adata.var.loc[:, self.var_column].isin(
                        column if isinstance(column, list) else [column]
                    ),
                ]
            else:
                adata = adata[:, column]
        return self._layer(adata, ravel)

    def _get_var_columns_data(self, adata: AnnData, column):
        """
        See method :meth:`~.MetricsPlotBase._get_data`
        """
        return adata.var.loc[:, column]

    def _get_obsm_data(self, adata: AnnData, column, field):
        """
        See method :meth:`~.MetricsPlotBase._get_data`
        """
        return adata.obsm[field][:, column]

    def _get_data(self, element=None, column=None, field=None, groups=None):
        """
        Returns the data from the specified element.
        """
        adata = self._filter_adata_on_groups(groups)
        #
        if element is None:
            if column is None or column in adata.var_names:
                element = "var"
            elif column in adata.obs.columns:
                element = "obs"
            elif column in adata.var.columns:
                element = "var_columns"
            else:
                raise ValueError(f"{column} is not valid")
        if element in ("var", "var_columns", "obs"):
            return getattr(self, f"_get_{element}_data")(adata, column=column)
        return getattr(self, f"_get_{element}_data")(adata, column, field)

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        self.update_layer_options()
        self.update_adata_unique()
        self.update_var_column_options()

    def _check_uselog(self, x, y) -> tuple[float, float]:
        # should probably also be sure to pop from plot_options
        # at the beginning of the func, just incase
        # possible issue with log when switching basis or dimensions
        # need to somehow check when that happens and remove log,
        # but also need it to work when rendering a layout
        self.plot_options["logx"] = False
        self.plot_options["logy"] = False
        #
        if not self.uselog:
            return x, y
        #
        if self.uselog in ("log1p", "log1px"):
            x = np.log1p(x)  # self.plot_options["logx"] = True
        if self.uselog in ("log1p", "log1py"):
            y = np.log1p(y)  # self.plot_options["logy"] = True
        if self.uselog in ("log", "logx"):
            x = np.log10(x)  # self.plot_options["logx"] = True
        if self.uselog in ("log", "logy"):
            y = np.log10(y)  # self.plot_options["logy"] = True
        #
        return x, y

    def _get_lims(self, x, y):
        return (
            (0.95 * np.min(x), 1.05 * np.max(x)),
            (0.95 * np.min(y), 1.05 * np.max(y)),
        )

    def _update_cmap(self, column, use_init=True, default_categorical=True):
        """
        Check or create a colormapping in the table for a column.
        """
        if self._init_cmap is not None and use_init:
            self.cmap = self._init_cmap
        elif column is None and default_categorical:
            self.cmap = "Set1"
        elif column is None and not default_categorical:
            self.cmap = "magma_r"
        elif isinstance(column, (ArrayView, np.ndarray)):
            self.cmap = "magma_r"
        elif column.nunique() == 2:
            self.cmap = "RdBu"
        elif _is_discrete(column, 20):
            #
            column = _series_to_category(column)
            color_key = f"{column.name}_colors"
            cats = column.cat.categories
            #
            if color_key in self.adata.uns:
                colors = self.adata.uns[color_key]
                if isinstance(colors, dict):
                    self.cmap = colors
                else:
                    self.cmap = dict(zip(cats, colors))
            else:
                colors = [
                    rgb2hex(color)
                    for color in get_cmap("tab20", lut=len(cats)).colors
                ]
                self.adata.uns[color_key] = colors
                self.cmap = dict(zip(cats, colors))
        else:
            self.cmap = "magma_r"

    def _get_grouping_options(
        self, grouping_col, default_categorical=True, update_cmap=False
    ):
        if (
            grouping_col not in ("columns", "None")
            and self.basis == "var_columns"
        ):
            col_data = self.adata.var.loc[:, grouping_col]
        elif grouping_col in self.adata.obs:
            col_data = self.adata.obs.loc[:, grouping_col]
        else:
            col_data = None
        #
        if update_cmap:
            self._update_cmap(col_data, default_categorical=default_categorical)
        if col_data is None or (
            not default_categorical and not _is_discrete(col_data, 20)
        ):
            return []
        return col_data.unique().tolist()

    def _get_colors_from_cmap(self, color_groups=None):
        """
        Return a colors list from a dictionary color map or a cmap name.
        """
        if isinstance(self.cmap, dict):
            return [self.cmap[color] for color in sorted(color_groups)]
        #
        colors_list = [
            rgb2hex(color)
            for color in get_cmap(self.cmap, lut=len(color_groups)).colors
        ]
        #
        return colors_list  # dict(zip(color_groups, colors_list))

    def _empty_plot_df(
        self,
        colorby="All",
        groupby="All",
        values="values",
        color="color",
        group="group",
    ):
        """
        Create an empty DataFrame with the same columns as the data.
        """
        return DataFrame(
            [[0, colorby, groupby]], columns=[values, color, group]
        )
