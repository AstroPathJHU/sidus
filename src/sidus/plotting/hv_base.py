"""base classes for plotting with HoloViews and Panel."""

from abc import abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Optional, Union

from anndata import AnnData
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, rgb2hex
from matplotlib.pyplot import get_cmap
from pandas import DataFrame
import panel as pn
import param
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from spatialdata import SpatialData

from sidus.shared._constants import PlotOptions, PlotDocs, PlotWidgets
from sidus.shared._docs import _docstring
from sidus.tools.sdata_utils._tables import (
    set_adata_nunique,
    _select_adata_elements_by_nunique,
)
from sidus.tools._utils import _is_discrete


class HVRenderBase(param.Parameterized):
    """
    Abstract base class for rendering HoloViews plot classes.

    The abstract class defines the basic properties and methods required for
    the plot rendering interface which includes logic
    for rendering as single graphs, layouts, or Panel objects.
    """

    height = param.Integer(default=500)
    width = param.Integer(default=600)
    _nrenders: int = param.Integer(default=0, doc="Number of renders.")
    __abstract = True

    def __init__(
        self,
        dynamic: bool = True,
        debug: bool = False,
        # height: int = 500,
        # width: int = 600,
        **params,
    ):
        #
        self._dynamic: bool = dynamic
        self._debug: bool = debug
        #
        # self.height = height
        # self.width = width
        self._debug_pane = pn.pane.Str("")
        self.__panel_grid = pn.GridSpec()
        self.watchers = []
        #
        super().__init__(**params)
        self._initialize_params()

    @property
    @abstractmethod
    def widgets(self):
        """
        Returns the widgets for the panel grid.
        """

    @property
    @abstractmethod
    def as_layout(self) -> bool:
        """
        Logical which determines when plotting should be returned as a layout.
        """

    @abstractmethod
    def _initialize_params(self):
        """
        Initialize the parameters to initial values for plotting.
        """

    @abstractmethod
    def _get_data_df(self):
        """
        Get the data as a DataFrame for plotting.
        """

    @abstractmethod
    def render_graph(self):
        """
        Render a single hologviews graph for the plot or panel.
        """

    @abstractmethod
    def render_layout(self):
        """
        Render a layout of plots.
        """

    def _widget_param(
        self,
        widgets,
        show_name=False,
        margin=5,
        sizing_mode="scale_both",
        align="center",
        max_height=75,
        **kwargs,
    ):
        """
        Create a Panel parameter widget with specified formatting.
        """
        return pn.Param(
            self.param,
            parameters=list(widgets.keys()),
            widgets=widgets,
            show_name=show_name,
            margin=margin,
            sizing_mode=sizing_mode,
            align=align,
            max_height=max_height,
            **kwargs,
        )

    def _build_widgets_row(self, *widget_groups, **kwargs):
        kwargs.setdefault("max_height", 100 * len(widget_groups))
        return pn.Row(
            *[
                self._widget_param(widgets, margin=2, **kwargs)
                for widgets in widget_groups
                if widgets
            ]
        )

    def _render_panel_grid(self):
        """
        Render the plot as a Panel grid.
        """
        width = 400 + self.width
        if self._debug:
            width += 400
        ncols = 1 + (width // 200)
        #
        self.__panel_grid = pn.GridSpec(
            max_width=width,
            ncols=ncols,
            sizing_mode="scale_both",
            max_height=450,
            design=pn.theme.Material,
        )
        # widgets panel
        self.__panel_grid[:, 0:2] = pn.Card(
            self.widgets, align="center", hide_header=True, collapsible=True
        )
        # graph panel
        if self._debug:
            dpane = ncols - 2
            self.__panel_grid[:, dpane:] = self._debug_pane
            self.__panel_grid[:, 2:dpane] = self.render_graph
        else:
            self.__panel_grid[:, 2:] = self.render_graph

    def _set_watchers(self):
        """
        Set watchers for the parameters to trigger refresh on change.
        """
        watched_params = [
            p for p in self.param if p not in ("_nrenders", "name")
        ]
        self.watchers = self.param.watch(self._refresh, list(watched_params))

    def _set_loading(self, loading: bool):
        """
        Set the loading state of the panel grid.

        Args:
            loading: Whether to set the loading state to True or False.
        """
        if not self.as_layout and self._dynamic:
            self.__panel_grid.loading = loading
            # so we don't retrigger the watchers while loading
            if loading:
                self.param.unwatch(self.watchers)
            else:
                self._set_watchers()

    def _refresh(self, event):
        """
        Refresh the plot based on parameter changes.

        Args:
            event: The parameter change event.
        """
        self._set_loading(True)
        if hasattr(self, "_on_" + event.name + "_change"):
            getattr(self, "_on_" + event.name + "_change")()
        self._nrenders += 1
        self._set_loading(False)

    def render_output(self):
        """
        Render the output of the plot.
        """
        if self.as_layout:
            return self.render_layout()
        if not self._dynamic:
            return self.render_graph()
        self._render_panel_grid()
        self._set_watchers()
        return self.__panel_grid


class ParamUtils(param.Parameterized):
    """
    Utility class for managing parameters.
    """

    def _init_iterable_param(self, param_name: str, value: Any):
        """
        Set a parameter that will be iterated for layouts.
        """
        value = list(value) if isinstance(value, range) else value
        if isinstance(value, list):
            setattr(self, param_name, value)
            return value[0]
        setattr(self, param_name, [value])
        return value

    def _init_iterable_params(self, **kwargs):
        """
        Initialize multiple iterable parameters.
        """
        return [
            self._init_iterable_param(param_name, value)
            for param_name, value in kwargs.items()
        ]

    def _init_grouping_input(self, grouping, default="All"):
        if grouping is None:
            return [default] if isinstance(default, str) else default
        return [grouping] if isinstance(grouping, str) else grouping

    def _update_param(self, param_name: str, new_params, ndims=2):
        """
        Updates a parameters objects and sets the parameter if not valid.
        """
        c_param = getattr(self, param_name)
        c_param_param = getattr(self.param, param_name)
        # set the new options for the parameter
        if isinstance(c_param_param, param.Integer):
            c_param_param.bounds = new_params
        else:
            c_param_param.objects = new_params
        #
        # set the parameter value if current value is not valid
        if isinstance(c_param_param, param.ListSelector):
            # ndims 'reset', sets the parameter to new_params
            if isinstance(ndims, str) and ndims == "reset":
                setattr(self, param_name, new_params)
                return
            # list selectors of length=ndims
            c_new_params = c_param
            for dim in range(ndims):
                if c_new_params[dim] not in new_params:
                    c_new_params[dim] = new_params[dim]
            if c_new_params != c_param:
                setattr(self, param_name, c_new_params)
        # integer selectors inside range
        elif isinstance(c_param_param, param.Integer):
            # set to outer bounds if current value is outside
            if c_param > new_params[1]:
                setattr(self, param_name, new_params[1])
        # single Selectors default here to first option
        elif c_param not in new_params:
            setattr(self, param_name, new_params[0])


class ParamPlotBase(ParamUtils):
    """
    Base class for plotting with Param, sets base variables and methods.

    The parameters defined here are used to control the basic behavior of
    the plot, not specificially for SpatialData or AnnData objects.
    """

    kind = param.Selector(default="base", doc=PlotDocs.KIND)
    uselog = param.Selector(
        default=False,
        objects=["log1p", "log", "log1px", "logx", "log1py", "logy", False],
        doc=PlotDocs.USELOG,
    )
    fraction = param.Boolean(default=False)
    log1p = param.Boolean(default=False)
    unique = param.Boolean(default=False)

    def __init__(self, plot_options=None, **params):
        #
        self.__log_lines = []
        #
        super().__init__(
            # height=plot_options.pop("height", 500),
            # width=plot_options.pop("width", 600),
            **params,
        )
        self._debug_pane = pn.pane.Str(
            "",
            height=50,
            sizing_mode="stretch_width",
            styles=PlotWidgets.DEBUG_STYLES,
        )
        self._init_plot_options(plot_options)
        self._init_cmap = self.cmap = self.plot_options.pop("cmap", None)

    def _init_plot_options(self, plot_options):
        """
        Update the plot options based on the plot `kind`
        """
        self.plot_options = getattr(PlotOptions, self.kind.upper()).copy()
        if plot_options is not None:
            self.plot_options.update(plot_options)
        if self.kind == "histogram":
            self.legend_options = {
                "legend_opts": self.plot_options.pop("legend_opts"),
                "legend_position": self.plot_options.pop(
                    "legend_position", "top_right"
                ),
                "legend_offset": self.plot_options.pop("legend_offset", (0, 0)),
                "legend_cols": self.plot_options.pop("legend_cols", 1),
            }
        else:
            self.legend_options = None

    def _log(self, *msg):
        """
        Send log messages to the debug pane.

        Args:
            msg: The message(s) to log. Can be a single entry or a tuple.
        """
        _max_log_lines = 20
        # Convert and flatten tuple into a single string
        if isinstance(msg, tuple):
            msg = "\n".join(str(m) for m in msg)
        else:
            msg = str(msg)

        # Split into lines
        new_lines = msg.splitlines()

        # If new message exceeds limit, display it fully
        if len(new_lines) > _max_log_lines:
            self.__log_lines = new_lines
        else:
            self.__log_lines.extend(new_lines)
            self.__log_lines = self.__log_lines[-_max_log_lines:]

        self._debug_pane.object = "\n".join(self.__log_lines)

    def _get_lims(self, x, y):
        return (
            (0.95 * np.min(x), 1.05 * np.max(x)),
            (0.95 * np.min(y), 1.05 * np.max(y)),
        )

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

    def _get_discrete_cmap(self, uns, colorby, categories):
        """
        Get a discrete colormap for the given column, using the uns dict
        """
        color_key = f"{colorby}_colors"
        categories = list(map(str, categories))
        #
        if (
            uns
            and color_key in uns
            and all(key in uns[color_key] for key in categories)
        ):
            colors = uns[color_key]
            if isinstance(colors, dict):
                return colors
            return dict(zip(categories, colors))
        colors = [
            rgb2hex(color)
            for color in get_cmap("tab20", lut=len(categories)).colors
        ]
        if uns:
            uns[color_key] = colors
        return dict(zip(categories, colors))

    def _get_cmap(
        self,
        column,
        use_init: bool = True,
        default_categorical: bool = True,
        uns: Mapping[str, Any] = MappingProxyType({}),
        colorby=None,
        categories=None,
    ):
        """
        Check or create a colormapping in the table for a column.
        """
        if self._init_cmap is not None and use_init:
            return self._init_cmap
        if column is None and default_categorical:
            return "Set1"
        if column is None and not default_categorical:
            return "magma"
        if categories and len(categories) == 2:
            return "RdBu"
        if categories:
            return self._get_discrete_cmap(uns, colorby, categories)
        return "magma"

    def _empty_plot_df(
        self,
        colorby="All",
        groupby="All",
        values="values",
        color="color",
        group="group",
    ):
        """
        Create an empty DataFrame with the same columns as expected data.
        """
        return DataFrame(
            [[0, colorby, groupby]], columns=[values, color, group]
        )

    def _get_colors_from_cmap(self, cmap, color_groups):
        """
        Return a colors list from a dictionary color map or a cmap name.
        """
        if isinstance(cmap, dict):
            return [
                cmap.get(color, "#000000") for color in sorted(color_groups)
            ]
        #
        cmap = get_cmap(cmap, lut=len(color_groups))
        #
        if isinstance(cmap, LinearSegmentedColormap):
            return [
                rgb2hex(color)
                for color in cmap(np.linspace(0, 1, len(color_groups)))
            ]
        return [rgb2hex(color) for color in cmap.colors]


_docstring.interpd.update(PlotDocs.BASIC)


@_docstring.interpd
class HVSDataPlotBase(ParamPlotBase):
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
    var_type = param.String(default=None)
    colorby_groups = param.ListSelector(default=["All"])
    groupby_groups = param.ListSelector(default=["All"])
    column_value = param.ListSelector(default=["None"])

    def __init__(
        self,
        sdata: SpatialData,
        table_name=None,
        column=None,
        colorby_groups=None,
        groupby_groups=None,
        **params,
    ):
        #
        sdata = self._validate_sdata_input(sdata)
        self.column_id, self.columns, self.table_names = None, [None], [None]
        #
        self._init_column_widget(column, params.get("colorby", None))
        table_name = table_name or next(iter((sdata.tables.keys())))
        #
        super().__init__(
            sdata=sdata,
            table_name=self._init_iterable_param("table_names", table_name),
            colorby_groups=self._init_grouping_input(colorby_groups),
            groupby_groups=self._init_grouping_input(groupby_groups),
            column_value=self.column.value,
            **params,
        )
        #
        self.param.table_name.objects = list(self.sdata.tables.keys())

    @property
    def adata(self) -> AnnData:
        """Returns the AnnData object for the currently selected table."""
        return self.sdata[self.table_name]

    def adata_element(self, adata: Optional[AnnData] = None):
        """
        The adata element to use for the plot depending on basis (obs / var).

        This is var for "var_columns" basis and obs for all other bases.
        """
        return (
            self._get_adata(adata).var
            if self.basis == "var_columns"
            else self._get_adata(adata).obs
        )

    @property
    def adata_element_id(self):
        """
        The adata element to use for the plot depending on basis (obs / var).

        This is var for "var_columns" basis and obs for all other bases.
        """
        return "var" if self.basis == "var_columns" else "obs"

    @property
    def layer_options(self) -> list[str]:
        """``layer`` options based on the selected ``table_name``."""
        layers = list(self.adata.layers.keys())
        if "X" not in layers:
            layers.insert(0, "X")
        return layers

    @property
    def _adata_nunique(self):
        """
        ``_adata_nunique`` dict for obs and var nunique elements.

        These are referenced later when updating the options for the plot.
        """
        return self.adata.uns["data_nunique"]

    @property
    def var_column_options(self) -> list[str]:
        """
        ``var_column`` options based on the selected ``table_name``.

        Can use these columns as alternative var_names for the plots
        """
        return ["None"] + [
            col
            for col in self.adata.var.columns
            if self.adata.var[col].is_unique
        ]

    def _validate_sdata_input(self, sdata: Union[AnnData, SpatialData]):
        """
        Initialize the SpatialData inputs for the plot.
        """
        if isinstance(sdata, AnnData):
            sdata = SpatialData(tables=sdata)
        #
        if not isinstance(sdata, SpatialData):
            raise TypeError("sdata must be a SpatialData object")
        #
        if not sdata.tables:
            raise ValueError(
                "SpatialData object must contain at least one table."
            )
        return sdata

    def _init_column_input(self, column, colorby=None):
        """handle the column input"""
        column = [column] if not column or isinstance(column, str) else column
        self.columns = column
        if isinstance(column, dict):
            self.column_id, column = list(column.items())[0]
        if not isinstance(column, list):
            raise TypeError("column must be a string, list or dict")
        if len(column) > 1 and colorby != "columns":
            if self.column_id is not None:
                raise ValueError(
                    "Passing a list of `columns` with `colorby`!= `columns` "
                    "implies rendering multiple plots. When a dictionary is "
                    "passed to `column`, each key-value pair should correspond "
                    "to a single plot."
                )
            column = [self.columns[0]]
        return column

    @param.depends("colorby", watch=True)
    def _sync_column_limit(self):
        self.column.max_items = 10 if self.colorby == "columns" else 1

    # @param.depends("column_value", watch=True)
    def _sync_column_value(self, event):
        # self.column.value = self.column_value
        self.column_value = event.new

    def _init_column_widget(self, column, colorby):
        # This is done here because the number of allowed inputs can vary.
        # so we need access to the panel object rather than the param object
        column = self._init_column_input(column, colorby=colorby)
        self.column = pn.widgets.MultiChoice(
            value=column,
            description=PlotDocs.COLUMN,
            max_items=10 if colorby == "columns" else 1,
            **PlotWidgets.MULTI_CHOICE_PARAMS,
        )
        self.column.param.watch(self._sync_column_value, "value")

    def _on_table_name_change(self):
        set_adata_nunique(self.adata)
        self._update_param("layer", self.layer_options)
        self._update_param("var_column", self.var_column_options)

    def _update_column_options(self, column_options=None):
        """
        Update available columns for selection.
        """
        if column_options is None:
            column_options = getattr(
                self, f"_update_{self.basis}_column_options"
            )()
        #
        self.column.options = column_options
        #
        # panel checks this part when setting options
        # but it doesn't seem to trigger in headless mode
        #
        valid_options = [c for c in self.column_value if c in column_options]
        #
        if len(valid_options) == 0:
            self.column.value = [column_options[0]]
        elif len(valid_options) == 1 or self.colorby == "columns":
            self.column.value = valid_options
        else:
            self.column.value = [valid_options[0]]

    def _update_obs_column_options(self) -> list[str]:
        """on obs basis options"""
        obs_cols_numeric = self.adata.obs.select_dtypes(
            include=np.number
        ).columns
        obs_cols_nunique = _select_adata_elements_by_nunique(
            self.adata, "obs", 5
        )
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
        # potential adata_element usage
        if groups[0] == "var_columns":
            return self.adata[
                :, self.adata.var.loc[:, groups[1]].isin(groups[2])
            ]
        #
        return self.adata[self.adata.obs.loc[:, groups[1]].isin(groups[2])]

    def _get_adata(self, adata: Optional[AnnData] = None):
        #
        if adata is None:
            return self.adata
        return adata

    def _get_obs_data(self, column=None, adata: Optional[AnnData] = None, **_):
        """
        See method :meth:`~.HVSDataPlotBase._get_data`
        """
        return self._get_adata(adata).obs.loc[:, column]

    def _layer(self, adata: Optional[AnnData] = None, **_):
        #
        adata = self._get_adata(adata)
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
        if _x.ndim >= 1 and _x.shape[-1] == 1:
            return np.ravel(_x)
        #
        return _x

    def _get_var_data(
        self,
        column: Optional[Union[list[str], str]] = None,
        adata: Optional[AnnData] = None,
        **_,
    ):
        """
        See method :meth:`~.HVSDataPlotBase._get_data`
        """
        adata = self._get_adata(adata)
        #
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
        return self._layer(adata)

    def _get_var_columns_data(
        self, column, adata: Optional[AnnData] = None, **_
    ):
        """
        See method :meth:`~.HVSDataPlotBase._get_data`
        """
        return self._get_adata(adata).var.loc[:, column]

    def _get_obsm_data(
        self, column, field: str, adata: Optional[AnnData] = None, **_
    ):
        """
        See method :meth:`~.HVSDataPlotBase._get_data`
        """
        _x = self._get_adata(adata).obsm[field][:, column]
        if _x.ndim >= 1 and _x.shape[-1] == 1:
            return np.ravel(_x)
        return _x

    def _get_data(self, element=None, column=None, field=None, **kwargs):
        """
        Returns the data from the specified element.
        """
        column = [column] if not isinstance(column, list) else column
        #
        if element is None:
            if (
                column is None
                or set(column).issubset(self.adata.var_names)
                or (
                    self.var_column not in (None, "None")
                    and set(column).issubset(
                        self.adata.var[self.var_column].values
                    )
                )
            ):
                element = "var"
            elif set(column).issubset(self.adata.obs.columns):
                element = "obs"
            elif set(column).issubset(self.adata.var.columns):
                element = "var_columns"
            else:
                raise ValueError(f"{column} is not valid")
        if element in ("var", "var_columns", "obs"):
            return getattr(self, f"_get_{element}_data")(
                column=column, **kwargs
            )
        return getattr(self, f"_get_{element}_data")(column, field, **kwargs)

    def _get_grouping_options(self, grouping_col, default_categorical=True):
        # possible adata_element usage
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
        if col_data is None or (
            not default_categorical and not _is_discrete(col_data, 20)
        ):
            return []
        return list(map(str, col_data.unique().tolist()))

    def _get_updated_opts(self, param_name, new_opts):
        """
        Update the options for a parameter based on the new options.
        """
        c_param = getattr(self, param_name)
        if (
            len(new_opts) == 0
            or len(c_param) == 0
            or (len(c_param) > 0 and not set(c_param).issubset(new_opts))
        ):
            return new_opts
        #
        return c_param

    def _sync_group_options(self, which, group_opts=None, **kwargs):
        """Update the groupby_groups or colorby_groups based on selection."""
        param_name = f"{which}_groups"
        # ### add all policy -> all subset, all global, neg, and none
        if group_opts is None:
            group_opts = self._get_grouping_options(
                getattr(self, which), **kwargs
            )
        self.param[param_name].objects = group_opts
        #
        group_opts = self._get_updated_opts(param_name, group_opts)
        #
        self.param.update(**{param_name: group_opts})
