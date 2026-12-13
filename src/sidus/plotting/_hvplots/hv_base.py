"""base classes for plotting with HoloViews and Panel."""

from abc import abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import panel as pn
import param
from anndata import AnnData
from matplotlib.colors import LinearSegmentedColormap, rgb2hex
from matplotlib.pyplot import get_cmap
from pandas import CategoricalDtype, DataFrame, Series
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from spatialdata import SpatialData

from sidus.logging.exceptions import PlotTableNameError
from sidus.shared._constants.plotconst import PlotOptions, PlotWidgets
from sidus.shared._docs import PlotDocs, _docstring
from sidus.tools.handlers._tables import _select_adata_elements_by_nunique, set_adata_nunique
from sidus.utils._utils import _is_discrete


class HVRenderBase(param.Parameterized):
    """Abstract base class for rendering HoloViews plot classes.

    The abstract class defines the basic properties and methods required for
    the plot rendering interface which includes logic
    for rendering as single graphs, layouts, or Panel objects.
    """

    height = param.Integer(default=500, doc="Figure height when the plot options set none.")
    width = param.Integer(default=600, doc="Figure width when the plot options set none.")
    _nrenders: int = param.Integer(default=0, doc="Number of renders.")
    plot_options: dict[str, Any]
    __abstract = True

    def __init__(self, *, dynamic: bool = True, debug: bool = False, **params: Any) -> None:
        #
        self._dynamic: bool = dynamic
        self._debug: bool = debug
        #
        self._debug_pane = pn.pane.Str("")
        self.__panel_grid = pn.GridSpec()
        self.watchers = []
        #
        super().__init__(**params)
        self._initialize_params()

    @property
    @abstractmethod
    def widgets(self) -> pn.Column:
        """Returns the widgets for the panel grid."""

    @property
    @abstractmethod
    def as_layout(self) -> bool:
        """Determines when plot should be returned as a layout."""

    @abstractmethod
    def _initialize_params(self) -> None:
        """Initialize the parameters to initial values for plotting."""

    @abstractmethod
    def _get_data_df(self) -> DataFrame:
        """Get the data as a DataFrame for plotting."""

    @abstractmethod
    def render_graph(self) -> Any:
        """Render a single hologviews graph for the plot or panel."""

    @abstractmethod
    def render_layout(self) -> Any:
        """Render a layout of plots."""

    def _widget_param(
        self,
        widgets: Mapping[str, Any],
        margin: int = 5,
        *,
        show_name: bool = False,
        sizing_mode: str = "stretch_width",
        align: str = "center",
        max_height: int = 75,
        **kwargs: Any,
    ) -> pn.Param:
        """Create a Panel parameter widget with specified formatting."""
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

    def _build_widgets_row(self, *widget_groups: Mapping[str, Any], **kwargs: Any) -> pn.Row:
        kwargs.setdefault("max_height", 100 * len(widget_groups))
        return pn.Row(
            *[
                self._widget_param(widgets, margin=2, **kwargs)
                for widgets in widget_groups
                if widgets
            ]
        )

    def _render_panel_grid(self) -> None:
        """Render the plot as a Panel grid."""
        width = 400 + self.plot_options["width"]
        if self._debug:
            width += 400
        ncols = 1 + (width // 200)
        #
        self.__panel_grid = pn.GridSpec(
            min_width=width,
            max_width=width,
            ncols=ncols,
            sizing_mode="fixed",
            design=pn.theme.Material,
        )
        # widgets panel
        self.__panel_grid[:, 0:2] = pn.Card(
            self.widgets, align="center", hide_header=True, collapsible=True
        )
        # graph panel
        graph = pn.panel(self.render_graph, align="center")
        if self._debug:
            dpane = ncols - 2
            self.__panel_grid[:, dpane:] = self._debug_pane
            self.__panel_grid[:, 2:dpane] = graph
        else:
            self.__panel_grid[:, 2:] = graph

    def _set_watchers(self) -> None:
        """Set watchers for the parameters to trigger refresh on change."""
        watched_params = [p for p in self.param if p not in ("_nrenders", "name")]
        self.watchers = self.param.watch(self._refresh, list(watched_params))

    def _set_loading(self, *, loading: bool) -> None:
        """Set the loading state of the panel grid.

        Watchers are removed while loading so parameter updates do not retrigger a refresh.

        Args:
            loading: Whether the panel grid is loading.
        """
        if not self.as_layout and self._dynamic:
            self.__panel_grid.loading = loading
            if loading:
                self.param.unwatch(self.watchers)
            else:
                self._set_watchers()

    def _refresh(self, event: Any) -> None:
        """Refresh the plot based on parameter changes.

        Args:
            event: The parameter change event.
        """
        self._set_loading(loading=True)
        if hasattr(self, "_on_" + event.name + "_change"):
            getattr(self, "_on_" + event.name + "_change")()
        self._nrenders += 1
        self._set_loading(loading=False)

    def render_output(self) -> pn.GridSpec | Any:
        """Render the output of the plot."""
        if self.as_layout:
            return self.render_layout()
        self.plot_options.setdefault("width", self.width)
        self.plot_options.setdefault("height", self.height)
        if not self._dynamic:
            return self.render_graph()
        self._render_panel_grid()
        self._set_watchers()
        return self.__panel_grid


class ParamUtils(param.Parameterized):
    """Utility class for managing parameters."""

    def _init_iterable_param(self, param_name: str, value: Any) -> Any:
        """Set a parameter that will be iterated for layouts."""
        value = list(value) if isinstance(value, range) else value
        if isinstance(value, list):
            setattr(self, param_name, value)
            return value[0]
        setattr(self, param_name, [value])
        return value

    def _init_iterable_params(self, **kwargs: Any) -> list[Any]:
        """Initialize multiple iterable parameters."""
        return [
            self._init_iterable_param(param_name, value)
            for param_name, value in kwargs.items()
        ]

    def _init_grouping_input(self, grouping: Any, default: str = "All") -> list[Any]:
        if grouping is None:
            return [default] if isinstance(default, str) else default
        return [grouping] if isinstance(grouping, str) else grouping

    def _update_param(self, param_name: str, new_params: Any, ndims: int | str = 2) -> None:
        """Updates a parameters objects and sets the parameter if not valid."""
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
            # list selectors of up to ndims entries, replaced in a copy so watchers fire
            c_new_params = list(c_param)
            for dim in range(min(ndims, len(c_new_params))):
                if c_new_params[dim] not in new_params:
                    c_new_params[dim] = new_params[min(dim, len(new_params) - 1)]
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
    """Base class for plotting with Param, sets base variables and methods.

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

    def __init__(self, plot_options: dict[str, Any] | None = None, **params: Any) -> None:
        #
        self.__log_lines = []
        #
        super().__init__(**params)
        self._debug_pane = pn.pane.Str(
            "", height=50, sizing_mode="stretch_width", styles=PlotWidgets.DEBUG_STYLES
        )
        self._init_plot_options(plot_options)
        self._init_cmap = self.cmap = self.plot_options.pop("cmap", None)

    def _init_plot_options(self, plot_options: dict[str, Any] | None) -> None:
        """Update the plot options based on the plot `kind`."""
        self.plot_options = getattr(PlotOptions, self.kind.upper()).copy()
        if plot_options is not None:
            self.plot_options.update(plot_options)
        if self.kind == "histogram":
            self.legend_options = {
                "legend_opts": self.plot_options.pop("legend_opts"),
                "legend_position": self.plot_options.pop("legend_position", "top_right"),
                "legend_offset": self.plot_options.pop("legend_offset", (0, 0)),
                "legend_cols": self.plot_options.pop("legend_cols", 1),
            }
        else:
            self.legend_options = None

    def _log(self, *msg: Any) -> None:
        """Send log messages to the debug pane.

        Args:
            msg: The message(s) to log. Can be a single entry or a tuple.
        """
        _max_log_lines = 20
        # Convert and flatten tuple into a single string
        msg = "\n".join(str(m) for m in msg) if isinstance(msg, tuple) else str(msg)
        # Split into lines
        new_lines = msg.splitlines()

        # If new message exceeds limit, display it fully
        if len(new_lines) > _max_log_lines:
            self.__log_lines = new_lines
        else:
            self.__log_lines.extend(new_lines)
            self.__log_lines = self.__log_lines[-_max_log_lines:]

        self._debug_pane.object = "\n".join(self.__log_lines)

    def _get_lims(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return x and y limits padded outward by 5 % of each bound's magnitude."""
        return tuple(
            (np.min(v) - 0.05 * abs(np.min(v)), np.max(v) + 0.05 * abs(np.max(v)))
            for v in (x, y)
        )

    def _check_uselog(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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

    # pylint: disable-next=unused-argument
    def _palette_order(self, colorby: Any) -> list[str] | None:  # noqa: ARG002
        """Return the category order a stored list palette pairs with, ``None`` if unknown."""
        return None

    def _get_discrete_cmap(
        self, uns: Mapping[str, Any], colorby: Any, categories: list[Any]
    ) -> dict[str, str]:
        """Map categories to colors from the palette stored in ``uns`` as ``<colorby>_colors``.

        A dict palette maps categories directly. A list palette pairs with
        :meth:`~.ParamPlotBase._palette_order`, or with ``categories`` when that is ``None``.
        Without a palette covering every category, tab20 colors are generated, and stored
        only when no palette exists.
        """
        color_key = f"{colorby}_colors"
        categories = list(map(str, categories))
        order = self._palette_order(colorby) or categories
        palette = uns.get(color_key) if uns else None
        #
        if palette is not None and not isinstance(palette, Mapping):
            palette = (
                dict(zip(order, palette, strict=True)) if len(palette) == len(order) else None
            )
        if palette is not None and all(key in palette for key in categories):
            return dict(palette)
        #
        order += [key for key in categories if key not in order]
        colors = [rgb2hex(color) for color in get_cmap("tab20", lut=len(order)).colors]
        if uns and color_key not in uns:
            uns[color_key] = colors
        return dict(zip(order, colors, strict=True))

    def _get_cmap(
        self,
        column: Any,
        option_type: str = "categorical",
        uns: Mapping[str, Any] = MappingProxyType({}),
        colorby: Any = None,
        categories: Any = None,
        *,
        use_init: bool = True,
    ) -> Any:
        """Check or create a colormapping in the table for a column."""
        if self._init_cmap is not None and use_init:
            return self._init_cmap
        if column is None and option_type == "categorical":
            return "Set1"
        if column is None and option_type != "categorical":
            return "magma"
        if categories and len(categories) == 2:  # noqa: PLR2004
            return "RdBu"
        if categories:
            return self._get_discrete_cmap(uns, colorby, categories)
        return "magma"

    def _empty_plot_df(
        self,
        colorby: str = "All",
        groupby: str = "All",
        values: str = "values",
        color: str = "color",
        group: str = "group",
    ) -> DataFrame:
        """Create an empty DataFrame with the same columns as expected data."""
        return DataFrame([[0, colorby, groupby]], columns=[values, color, group])

    def _get_colors_from_cmap(self, cmap: Any, color_groups: list[Any]) -> list[str]:
        """Return a colors list from a dictionary color map or a cmap name."""
        if isinstance(cmap, dict):
            return [cmap.get(color, "#000000") for color in sorted(color_groups)]
        #
        cmap = get_cmap(cmap, lut=len(color_groups))
        #
        if isinstance(cmap, LinearSegmentedColormap):
            return [rgb2hex(color) for color in cmap(np.linspace(0, 1, len(color_groups)))]
        return [rgb2hex(color) for color in cmap.colors]


_docstring.interpd.update(PlotDocs.BASIC)


@_docstring.interpd
class HVSDataPlotBase(ParamPlotBase):
    """Base class for plotting SpatialData Tables using param and holoviews.

    This sets up the basic parameters and methods for indexing into a
    :class:`~spatialdata.SpatialData` object and plotting the data in
    the different tables of that object.

    Args:
        sdata: %{SDATA}s
        table_name: %{TABLE_NAME}s
    """

    sdata = param.ClassSelector(class_=SpatialData, doc=PlotDocs.SDATA)
    table_name = param.Selector(default=None, objects=[], doc=PlotDocs.TABLE_NAME)
    basis = param.Selector(default=None, objects=[], doc=PlotDocs.BASIS)
    var_column = param.Selector(default=None, objects=[], doc=PlotDocs.VAR_COLUMN)
    layer = param.Selector(default=None, objects=[], doc=PlotDocs.LAYER)
    colorby = param.Selector(default=None, objects=[], doc=PlotDocs.COLORBY)
    groupby = param.Selector(default=None, objects=[], doc=PlotDocs.GROUPBY)
    var_type = param.String(default=None)
    colorby_groups = param.ListSelector(default=["All"])
    groupby_groups = param.ListSelector(default=["All"])
    column_value = param.ListSelector(default=["None"])

    def __init__(
        self,
        sdata: SpatialData | AnnData,
        table_name: str | list[str] | None = None,
        column: str | list[str] | dict[str, str | list[str]] | None = None,
        colorby_groups: list[str] | None = None,
        groupby_groups: list[str] | None = None,
        **params,
    ) -> None:
        #
        sdata = self._validate_sdata_input(sdata)
        self.column_id, self.columns, self.table_names = None, [None], [None]
        #
        self._init_column_widget(column, params.get("colorby"))
        table_name = self._init_iterable_param(
            "table_names", table_name or next(iter(sdata.tables.keys()))
        )
        self._validate_table_names(sdata)
        #
        super().__init__(
            sdata=sdata,
            table_name=table_name,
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

    def adata_element(self, adata: AnnData | None = None) -> DataFrame:
        """The adata element to use for the plot depending on basis (obs / var).

        This is var for "var_columns" basis and obs for all other bases.
        """
        return (
            self._get_adata(adata).var
            if self.basis == "var_columns"
            else self._get_adata(adata).obs
        )

    @property
    def adata_element_id(self) -> str:
        """The adata element to use for the plot depending on basis (obs / var).

        This is var for "var_columns" basis and obs for all other bases.
        """
        return "var" if self.basis == "var_columns" else "obs"

    @property
    def layer_options(self) -> list[str]:
        """``layer`` options based on the selected ``table_name``."""
        return list(self.adata.layers.keys())

    @property
    def _adata_nunique(self) -> dict[str, int]:
        """``_adata_nunique`` dict for obs and var nunique elements.

        These are referenced later when updating the options for the plot.
        """
        return self.adata.uns["data_nunique"]

    @property
    def var_column_options(self) -> list[str]:
        """``var_column`` options based on the selected ``table_name``.

        Can use these columns as alternative var_names for the plots
        """
        return ["None"] + [
            col for col in self.adata.var.columns if self.adata.var[col].is_unique
        ]

    def _validate_sdata_input(self, sdata: SpatialData | AnnData) -> SpatialData:
        """Initialize the SpatialData inputs for the plot."""
        if isinstance(sdata, AnnData):
            sdata = SpatialData(tables={"table": sdata})
        #
        if not isinstance(sdata, SpatialData):
            input_error_msg = (
                "Expected input of type SpatialData or"
                f" AnnData, but got {type(sdata).__name__}."
            )
            raise TypeError(input_error_msg)
        #
        if not sdata.tables:
            msg = "SpatialData object must contain at least one table."
            raise ValueError(msg)
        return sdata

    def _validate_table_names(self, sdata: SpatialData) -> None:
        """Check that every requested table in ``table_names`` is in ``sdata``."""
        for table_name in self.table_names:
            if table_name not in sdata.tables:
                raise PlotTableNameError(table_name, list(sdata.tables))

    def _init_column_input(
        self,
        column: str | list[str] | dict[str, str | list[str]] | None = None,
        colorby: str | None = None,
    ) -> list[str]:
        """Normalize ``column`` to a list, taking a dict's single entry as id and columns."""
        column = [column] if column is None or isinstance(column, str) else column
        self.columns = column
        if isinstance(column, dict):
            self.column_id, column = next(iter(column.items()))
            column = [column] if isinstance(column, str) else column
        if not isinstance(column, list):
            column_msg = (
                "Expected `column` to be a string, list, "
                f"or dict, but got {type(column).__name__}."
            )
            raise TypeError(column_msg)
        if len(column) > 1 and colorby != "columns":
            if self.column_id is not None:
                column_id_msg = (
                    "When passing a dictionary to `column` with multiple "
                    "columns, the `colorby` parameter must be set to "
                    "`columns` and `column_id` must not be specified."
                )
                raise ValueError(column_id_msg)
            column = [self.columns[0]]
        return column

    @param.depends("colorby", watch=True)
    def _sync_column_limit(self) -> None:
        self.column.max_items = 10 if self.colorby == "columns" else 1

    # @param.depends("column_value", watch=True)
    def _sync_column_value(self, event: param.parameterized.Event) -> None:
        self.column_value = event.new

    def _init_column_widget(
        self,
        column: str | list[str] | dict[str, str | list[str]] | None = None,
        colorby: str | None = None,
    ) -> None:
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

    def _on_table_name_change(self) -> None:
        set_adata_nunique(self.adata)
        self._update_param("layer", self.layer_options)
        self._update_param("var_column", self.var_column_options)

    def _update_column_options(self, column_options: list[str] | None = None) -> None:
        """Update available columns for selection."""
        if column_options is None:
            column_options = getattr(self, f"_update_{self.basis}_column_options")()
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
        """On obs basis options."""
        obs_cols_nunique = set(_select_adata_elements_by_nunique(self.adata, "obs", 5))
        obs_cols_numeric = self.adata.obs.select_dtypes(include=np.number).columns
        return [col for col in obs_cols_numeric if col in obs_cols_nunique]

    def _update_var_column_options(self) -> list[str]:
        """On var basis options check for var_column."""
        if self.var_column not in (None, "None"):
            return list(self.adata.var.loc[:, self.var_column].unique())
        return self.adata.var_names.tolist()

    def _update_var_columns_column_options(self) -> list[str]:
        """On var columns basis options."""
        return self.adata.var.select_dtypes(include=np.number).columns.tolist()

    def _filter_adata_on_groups(self, groups: tuple[str, str, list] | None = None) -> AnnData:
        """Filter ``adata`` based on the selected groups.

        Groups should be a tuple of (element, column, values) where element
        is the element to filter on (``obs`` or ``var_columns``), column is
        the column to filter on from the element, and values are the values
        in the column to filter on.
        """
        if groups is None:
            return self.adata
        # potential adata_element usage
        if groups[0] == "var_columns":
            return self.adata[:, self.adata.var.loc[:, groups[1]].isin(groups[2])]
        return self.adata[self.adata.obs.loc[:, groups[1]].isin(groups[2])]

    def _get_adata(self, adata: AnnData | None = None) -> AnnData:
        #
        if adata is None:
            return self.adata
        return adata

    def _get_obs_data(
        self, column: str | list[str] | None = None, adata: AnnData | None = None, **_
    ) -> DataFrame:
        """See method :meth:`~.HVSDataPlotBase._get_data`."""
        return self._get_adata(adata).obs.loc[:, column]

    def _layer(self, adata: AnnData | None = None, **_) -> np.ndarray:
        #
        adata = self._get_adata(adata)
        #
        _x = (
            adata.layers[self.layer]
            if self.layer is not None and self.layer != "X"
            else adata.X
        )
        #
        if isspmatrix_coo(_x):
            _x = csr_matrix(_x)  # COO not subscriptable
        #
        if issparse(_x):
            _x.eliminate_zeros()
            _x = _x.toarray()
        #
        if _x.ndim >= 1 and _x.shape[-1] == 1:
            return np.ravel(_x)
        #
        return _x

    def _get_var_data(
        self,
        column: str | list[str] | None = None,
        adata: AnnData | None = None,
        **_,
    ) -> np.ndarray:
        """See method :meth:`~.HVSDataPlotBase._get_data`."""
        adata = self._get_adata(adata)
        #
        if column is not None:
            if self.var_column not in (None, "None"):
                var_names = Series(
                    adata.var_names.to_numpy(), index=adata.var[self.var_column].to_numpy()
                )
                column = var_names.loc[
                    column if isinstance(column, list) else [column]
                ].tolist()
            adata = adata[:, column]
        return self._layer(adata)

    def _get_var_columns_data(
        self, column: str | list[str], adata: AnnData | None = None, **_
    ) -> DataFrame:
        """See method :meth:`~.HVSDataPlotBase._get_data`."""
        return self._get_adata(adata).var.loc[:, column]

    def _get_obsm_data(
        self, column: str | list[str], field: str, adata: AnnData | None = None, **_
    ) -> np.ndarray:
        """See method :meth:`~.HVSDataPlotBase._get_data`."""
        _x = self._get_adata(adata).obsm[field][:, column]
        if _x.ndim >= 1 and _x.shape[-1] == 1:
            return np.ravel(_x)
        return _x

    def _get_data(
        self,
        element: str | None = None,
        *,
        column: str | int | list[str] | list[int],
        field: str | None = None,
        **kwargs,
    ) -> np.ndarray | DataFrame:
        """Return ``column`` from ``element``, inferring ``element`` from names when ``None``.

        Names are looked up in var names (or ``var_column`` values), then obs columns, then
        var columns. An ``obsm`` read takes dimension indices from the ``field`` array.
        """
        column = [column] if not isinstance(column, list) else column
        #
        if element is None:
            if set(column).issubset(self.adata.var_names) or (
                self.var_column not in (None, "None")
                and set(column).issubset(self.adata.var[self.var_column].values)
            ):
                element = "var"
            elif set(column).issubset(self.adata.obs.columns):
                element = "obs"
            elif set(column).issubset(self.adata.var.columns):
                element = "var_columns"
            else:
                column_msg = f"Column(s) {column} not found in obs, var, or var_columns."
                raise ValueError(column_msg)
        if element in ("var", "var_columns", "obs"):
            return getattr(self, f"_get_{element}_data")(column=column, **kwargs)
        return getattr(self, f"_get_{element}_data")(column, field, **kwargs)

    def _get_grouping_options(
        self, grouping_col: str, option_type: str = "categorical"
    ) -> list[str]:
        """Return the values of ``grouping_col`` in the basis element as strings.

        A column absent from the element, or continuous when ``option_type`` is not
        categorical, offers no options.
        """
        col_data = self.adata_element().get(grouping_col)
        if col_data is None or (
            option_type != "categorical" and not _is_discrete(col_data, 20)
        ):
            return []
        return list(map(str, col_data.unique().tolist()))

    def _palette_order(self, colorby: Any) -> list[str] | None:
        """Return the category order of a categorical ``colorby`` column, as scanpy uses it."""
        column = self.adata_element().get(colorby)
        if isinstance(getattr(column, "dtype", None), CategoricalDtype):
            return list(map(str, column.cat.categories))
        return None

    def _get_updated_opts(self, param_name: str, new_opts: list[str]) -> list[str]:
        """Update the options for a parameter based on the new options."""
        c_param = getattr(self, param_name)
        if (
            len(new_opts) == 0
            or len(c_param) == 0
            or (len(c_param) > 0 and not set(c_param).issubset(new_opts))
        ):
            return new_opts
        #
        return c_param

    def _sync_group_options(
        self, which: str, group_opts: list[str] | None = None, **kwargs
    ) -> None:
        """Update the groupby_groups or colorby_groups based on selection."""
        param_name = f"{which}_groups"
        # ### add all policy -> all subset, all global, neg, and none
        if group_opts is None:
            group_opts = self._get_grouping_options(getattr(self, which), **kwargs)
        self.param[param_name].objects = group_opts
        #
        group_opts = self._get_updated_opts(param_name, group_opts)
        #
        self.param.update(**{param_name: group_opts})
