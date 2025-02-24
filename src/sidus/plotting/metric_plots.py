"""plot some metrics"""

from typing import Union, Optional

from anndata import AnnData
from anndata._core.views import ArrayView
import holoviews as hv
from holoviews import opts
from matplotlib.colors import rgb2hex
from matplotlib.pyplot import get_cmap
import numpy as np
import pandas as pd
import panel as pn
import param
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from spatialdata import SpatialData

from ..tools._math import get_histogram, get_histogram_parameters
from ..tools._utils import _is_discrete, _get_std_title, _series_to_category
from ..shared._constants import PlotOptions


def ensure_backend(backend="bokeh"):
    """ensure backend exists"""
    if backend not in hv.Store.renderers:
        hv.extension(backend)


class MetricsPlotBase(param.Parameterized):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
    """

    sdata = param.ClassSelector(class_=SpatialData, doc="SpatialData object")
    table_name = param.Selector(default=None, objects=[])
    var_column = param.Selector(default=None, objects=[])
    colorby = param.Selector(default=None, objects=[])
    layer = param.Selector(default=None, objects=[])
    kind = param.Selector(default=None, objects=[])
    uselog = param.Selector(
        default=False,
        objects=["log1p", "log", "log1px", "logx", "log1py", "logy", False],
    )
    var_type = param.String(default=None)

    def __init__(self, sdata: SpatialData, plot_options=None, **params):
        if not sdata.tables:
            raise ValueError(
                "SpatialData object must contain at least one table."
            )
        super().__init__(sdata=sdata, **params)
        self.update_plot_options(plot_options)
        self._init_cmap = self.cmap = self.plot_options.pop("cmap", None)
        self._adata_nunique = {"obs": None, "var": None}
        self.update_sdata(sdata)

    @property
    def adata(self) -> AnnData:
        """Returns the AnnData object for the currently selected table."""
        return self.sdata[self.table_name]

    def update_plot_options(self, plot_options):
        """
        Update the plot options based on the plot `kind`
        """
        self.plot_options = getattr(PlotOptions, self.kind.upper()).copy()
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

        ###############################################################
        # should add ndims argument, for default number of ndims to include
        ##############################################################
        with param.parameterized.discard_events(self):
            if isinstance(c_param_param, param.ListSelector):
                if (
                    ndims == 2
                    and c_param[0] not in new_params
                    or c_param[1] not in new_params
                ):
                    setattr(self, param_name, [new_params[0], new_params[1]])
                elif c_param[0] not in new_params:
                    setattr(self, param_name, [new_params[0]])
            elif isinstance(c_param_param, param.Integer):
                if c_param > new_params[1]:
                    setattr(self, param_name, new_params[1])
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
        """Update ``_adata_nunique`` dict for obs and var nunique elements"""
        self._adata_nunique["obs"] = self.adata.obs.nunique()
        self._adata_nunique["var"] = self.adata.var.nunique()

    def update_var_column_options(self):
        """
        Update ``var_column`` options based on the selected ``table_name``.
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

    def _filter_adata_on_groups(self, groups=None) -> AnnData:
        #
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
            self.cmap = "Category10"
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


KDE_DOCSTRING = """
When plotting a histogram, whether or not to plot the density or frequency of
observations.
"""


class MetricsPlot(MetricsPlotBase):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
    """

    column = param.Selector(default=None, objects=[])
    groupby = param.Selector(default=None, objects=[])
    kind = param.Selector(objects=["histogram", "violin", "bar"])
    kde = param.Boolean(default=True, doc=KDE_DOCSTRING)

    def update_column_options(self):
        """Update available columns for selection."""
        obs_cols_cat = self.adata.obs.columns[
            (self._adata_nunique["obs"] < 50) & (self._adata_nunique["obs"] > 1)
        ].tolist()
        obs_cols_numeric = self.adata.obs.columns[
            self._adata_nunique["obs"] > 50
        ].tolist()
        #
        var_names = list(self.adata.var_names)
        #
        self._update_param("column", obs_cols_numeric + var_names)
        self._update_param("colorby", ["None"] + obs_cols_cat)
        self._update_param("groupby", ["None"] + obs_cols_cat)

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        super()._on_table_change()
        self.update_column_options()

    def _get_data_df(self):
        #
        df = pd.DataFrame(
            {"value": self._get_data(column=self.column)},
            index=self.adata.obs.index,
        )
        #
        if self.colorby != "None" and self.colorby in self.adata.obs:
            col_data = self.adata.obs.loc[:, self.colorby]
            self._update_cmap(col_data)
            df["color"] = col_data.astype(str)
        else:
            df["color"] = "All"
            self._update_cmap(None)
        #
        if self.groupby != "None" and self.groupby in self.adata.obs:
            df["group"] = self.adata.obs.loc[:, self.groupby].astype(str)
        else:
            df["group"] = "All"
        return df

    def _get_column_dim(self, value=None, bounds=None):
        value = value if value is not None else self.column
        if bounds is None:
            return hv.Dimension("value", label=_get_std_title(value))
        return hv.Dimension("value", label=_get_std_title(value), range=bounds)

    def _render_histogram_overlay(self, df):
        #
        unique_colors = df["color"].unique()
        _step_size, bounds = get_histogram_parameters(df["value"].values)
        vdim = "Density" if self.kde else "Frequency"
        pidx = 1 if self.kde else 2
        #
        overlays = []
        for color in sorted(unique_colors):
            color_df = df.loc[df["color"] == color]
            hist_data = get_histogram(
                color_df["value"].values, _step_size, bounds
            )
            overlays.append(
                hv.Area(
                    (hist_data[0], hist_data[pidx]),
                    kdims=self._get_column_dim(bounds=bounds),
                    vdims=vdim,
                    label=_get_std_title(color),
                )
            )
        overlay = hv.Overlay(
            overlays,
            kdims=_get_std_title(self.colorby),
            group=_get_std_title(self.column),
        )
        if isinstance(self.cmap, dict):
            colors = [self.cmap[color] for color in sorted(unique_colors)]
        else:
            colors = self.cmap
        return overlay.opts(
            opts.Area(color=hv.Cycle(colors), **self.plot_options),
            opts.Overlay(PlotOptions.OVERLAY),
        )

    def _render_histogram(self, df):
        #
        if self.groupby == "None":
            return self._render_histogram_overlay(df)
        #
        layouts = []
        group_id = ""
        groups = self.adata.obs[self.groupby].unique()
        cols = len(groups)
        #
        for group in sorted(groups):
            group_id = f"{self.groupby}: {str(group)} - "
            group_df = df.loc[df["group"] == group]
            overlay = self._render_histogram_overlay(group_df)
            layouts.append(overlay.relabel(group_id))
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)

    def _get_grouping_dims(self):
        kdims = []
        if self.groupby != "None":
            kdims.append(
                hv.Dimension("group", label=_get_std_title(self.groupby))
            )
        if self.colorby != "None":
            kdims.append(
                hv.Dimension("color", label=_get_std_title(self.colorby))
            )
        return kdims

    def _render_violin(self, df):
        #
        violin = hv.Violin(
            df,
            kdims=self._get_grouping_dims(),
            vdims=self._get_column_dim(),
            group=_get_std_title(self.column),
        ).sort()
        #
        violin_args = {"violin_cmap": self.cmap}
        #
        if self.colorby != "None":
            violin_args["violin_color"] = hv.dim("color").str()
        #
        return violin.opts(opts.Violin(**violin_args, **self.plot_options))

    def _render_bar(self, df):
        #
        agg_func = self.plot_options.pop("agg_func", "mean")
        if agg_func == "mean":
            agg_func = np.mean
        elif agg_func == "sum":
            agg_func = np.sum
        else:
            raise NotImplementedError
        #
        bars = (
            hv.Bars(
                df,
                kdims=self._get_grouping_dims(),
                vdims=self._get_column_dim(),
                group=_get_std_title(self.column),
            )
            .aggregate(function=agg_func)
            .sort()
        )
        #
        return bars.opts(opts.Bars(cmap=self.cmap, **self.plot_options))

    @param.depends("table_name", "column", "layer", "colorby", "groupby", "kde")
    def render_graph(self):
        """
        Render the graph for the plot type.

        Would need to add an optional depends on ``groupby``
        """
        return getattr(self, f"_render_{self.kind}")(self._get_data_df())


class MetricsLayout(MetricsPlot):
    """
    Class for plotting the Metrics as a HoloViews layout.
    """

    def __init__(self, *args, columns, table_names, **params):
        super().__init__(*args, **params)
        self.columns = [columns] if isinstance(columns, str) else columns
        self.table_names = (
            [table_names] if isinstance(table_names, str) else table_names
        )

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        if self.kind == "histogram" and self.groupby != "None":
            cols = len(self.adata.obs[self.groupby].unique())
        else:
            cols = (
                len(self.columns)
                if len(self.columns) > 1
                else len(self.table_names)
            )
        #
        layouts = []
        for self.table_name in self.table_names:
            for self.column in self.columns:
                layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


def metrics_plot(
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    column: Union[str, list[str]] = None,
    layer: Optional[str] = None,
    colorby: Optional[str] = None,
    groupby: Optional[str] = None,
    kind: Optional[str] = "histogram",
    kde: Optional[bool] = True,
    dynamic: Optional[bool] = True,
    **kwargs,
):
    """
    Creates a visualization of a table in SpatialData.

    Args:
        data: The :class:`~spatialdata.SpatialData` instance containing tables
            to plot.
        table_name: The table or list of tables from the
            :class:`~spatialdata.SpatialData` object to plot. If multiple table
            names are provided multiple plots will be rendered.
        column: A column or list of columns to plot from obs or a var_name.
            Each column will be rendered on its own plot.
        layer: A layer from the :attr:`~anndata.AnnData.layers` attribute of
            the table to plot. Defaults to use ``X``.
        colorby: A column from ``obs`` to use to color the plot by.
            The default is ``None``.
        groupby: A column from ``obs`` to use to group the plot by.
            The default is ``None``. For histograms, each group is rendered
            in a separate plot. For other plots the groups are rendered in the
            same plot.
        kind: The kind of plot to make, options are 'histogram', 'bar', and
            'violin'. More may be added.
        kde: When plotting a histogram, whether or not to plot the density or
            frequency of observations.
        dynamic: Whether or not to return a DynamicMap with button for changing
            plotted elements or the plot element itself (only valid if a single
            plot is to be rendered).
        **kwargs: Custom Holoviews options for the plot kind.

    Returns:
        Either a pn.Row; a Panel layout with widgets and an interactive
        plot or a layout with multiple plots (will not render widgets).
    """
    ensure_backend("bokeh")

    if (
        isinstance(column, list)
        or (kind == "histogram" and groupby is not None)
        or isinstance(table_name, list)
    ):
        kwargs.setdefault("width", 350)
        kwargs.setdefault("height", 350)
        return MetricsLayout(
            sdata=sdata,
            table_names=table_name,
            layer=layer,
            columns=column,
            groupby=groupby,
            colorby=colorby,
            kind=kind,
            kde=kde,
            plot_options=kwargs,
        ).render_layout()
    #
    _plot = MetricsPlot(
        sdata=sdata,
        table_name=table_name,
        layer=layer,
        column=column,
        colorby=colorby,
        groupby=groupby,
        kind=kind,
        kde=kde,
        plot_options=kwargs,
    )
    #
    if not dynamic:
        return _plot.render_graph()
    #
    if kind == "histogram":
        visible_widgets = ["table_name", "column", "colorby", "kde", "layer"]
    else:
        visible_widgets = [
            "table_name",
            "column",
            "colorby",
            "groupby",
            "layer",
        ]
    widgets = pn.WidgetBox(
        pn.Param(
            _plot,
            name="Plot Settings",
            parameters=visible_widgets,
        )
    )
    return pn.Row(hv.DynamicMap(_plot.render_graph), widgets)


class ScatterPlot(MetricsPlotBase):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
    """

    basis = param.Selector(default=None, objects=[])
    dimensions = param.ListSelector(default=[None, None])
    x_dimension = param.Selector(default=None, objects=[])
    y_dimension = param.Selector(default=None, objects=[])
    groups = param.ListSelector(default=["All"], objects=["All"])
    kind = param.Selector(default="scatter", objects=["scatter"])

    def update_basis_options(self):
        """
        Update ``basis`` options based on the selected ``table_name``.
        """
        basi = list(self.adata.obsm.keys())
        #
        if "var" not in basi:
            basi.insert(0, "var")
        if "var_columns" not in basi:
            basi.insert(0, "var_columns")
        #
        self._update_param("basis", basi)
        self.update_dimensions_options()
        self.update_colorby_options()

    def update_dimensions_options(self):
        """
        Update ``dimensions`` options based on the selected ``basis``.
        """
        if self.basis == "var":
            if self.var_column is not None and self.var_column != "None":
                dimensions_opts = list(
                    self.adata.var.loc[:, self.var_column].unique()
                )
            else:
                dimensions_opts = list(self.adata.var_names)
        elif self.basis == "var_columns":
            dimensions_opts = self.adata.var.select_dtypes(
                include=np.number
            ).columns.tolist()
        else:
            dimensions_opts = list(
                range(0, self.adata.obsm[self.basis].shape[1])
            )
        #
        self._update_param("dimensions", dimensions_opts)
        #
        self.param.x_dimension.objects = dimensions_opts
        self.param.y_dimension.objects = dimensions_opts
        #
        self.param.update(
            x_dimension=self.dimensions[0], y_dimension=self.dimensions[1]
        )

    def update_colorby_options(self):
        """
        Update available ``colorby`` options for selection.
        """
        if self.basis == "var_columns":
            colorby_opts = ["None"] + self.adata.var.columns.tolist()
        else:
            colorby_opts = (
                ["None"]
                + self.adata.obs.columns.tolist()
                + list(self.adata.var_names)
            )
        #
        self._update_param("colorby", colorby_opts)
        self._on_colorby_change()

    def update_groups_options(self):
        """
        Update available ``groups`` options for selection.
        """
        if self.colorby != "None" and self.basis == "var_columns":
            col_data = self.adata.var.loc[:, self.colorby]
        elif self.colorby in self.adata.obs:
            col_data = self.adata.obs.loc[:, self.colorby]
        else:
            col_data = None
        #
        self._update_cmap(col_data, default_categorical=False)
        #
        if col_data is not None and _is_discrete(col_data):
            group_opts = col_data.unique().tolist()
        else:
            group_opts = []
        #
        group_opts = ["All"] + group_opts
        #
        self.param.groups.objects = group_opts
        if self.groups not in group_opts:
            self.param.update(groups=["All"])

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        super()._on_table_change()
        self.update_basis_options()

    @param.depends("basis", watch=True)
    def _on_basis_change(self):
        self.param.update(uselog=False)  # seems to reinvoke
        self.update_dimensions_options()
        self.update_colorby_options()

    @param.depends("var_column", watch=True)
    def _on_var_column_change(self):
        if self.basis == "var":
            self.update_dimensions_options()
            self.update_colorby_options()

    @param.depends("colorby", watch=True)
    def _on_colorby_change(self):
        self.update_groups_options()

    @param.depends("x_dimension", "y_dimension", watch=True)
    def _on_xy_dimension_change(self):
        self.dimensions = [self.x_dimension, self.y_dimension]

    @param.depends(
        "table_name",
        "basis",
        "var_column",
        "dimensions",
        "colorby",
        "layer",
        "groups",
        "uselog",
    )
    def render_scatterplot(self):
        """
        collect the data and render the heatmap when any settings change.
        """
        grps = (
            [self.basis, self.colorby, self.groups]
            if self.groups[0] != "All"
            else None
        )
        #
        if self.basis in ("var", "var_columns"):
            elmnt = self.basis
            fld = None
            spec = ""
            xlbl = _get_std_title(self.dimensions[0])
            ylbl = _get_std_title(self.dimensions[1])
        else:
            elmnt = "obsm"
            fld = self.basis
            spec = self.basis.replace("X", "").upper()
            xlbl = _get_std_title(f"{spec} {self.dimensions[0]}")
            ylbl = _get_std_title(f"{spec} {self.dimensions[1]}")
            spec = f"{spec} by"
        #
        dims = (
            self._get_data(
                element=elmnt, column=self.dimensions[0], field=fld, groups=grps
            ),
            self._get_data(
                element=elmnt, column=self.dimensions[1], field=fld, groups=grps
            ),
        )
        #
        dims = self._check_uselog(*dims)
        xlim, ylim = self._get_lims(*dims)
        kdims = hv.Dimension("x", label=xlbl, range=xlim)
        vdims = hv.Dimension("y", label=ylbl, range=ylim)
        #
        if self.colorby != "None":
            if self.basis == "var_columns":
                z = self._get_data(
                    element=self.basis, column=self.colorby, groups=grps
                )
            else:
                z = self._get_data(column=self.colorby, groups=grps)
            vdims = [vdims, hv.Dimension("z", label=self.colorby)]
            if not isinstance(z, (ArrayView, np.ndarray)) and _is_discrete(
                z, 10
            ):
                z = _series_to_category(z)
                legend_pos = "bottom_left"
            else:
                legend_pos = "top_right"
            #
            lbl = _get_std_title(f"{spec} {self.colorby}")
            return hv.Scatter(
                (dims[0], dims[1], z), kdims=kdims, vdims=vdims, label=lbl
            ).opts(
                color="z",
                cmap=self.cmap,
                xlim=xlim,
                ylim=ylim,
                legend_position=legend_pos,
                **self.plot_options,
            )
        #
        return hv.Scatter(dims, kdims=kdims, vdims=vdims).opts(
            cmap=self.cmap, xlim=xlim, ylim=ylim, **self.plot_options
        )


class ScatterPlotLayout(ScatterPlot):
    """
    Class for plotting the Metrics as a HoloViews layout.
    """

    def __init__(
        self, *args, multi_dimensions, colorbys, table_names, **params
    ):
        super().__init__(*args, **params)
        self.multi_dimensions = (
            multi_dimensions
            if isinstance(multi_dimensions[0], list)
            else [multi_dimensions]
        )
        self.colorbys = [colorbys] if isinstance(colorbys, str) else colorbys
        self.table_names = (
            [table_names] if isinstance(table_names, str) else table_names
        )

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        n_dims, n_colors, n_tables = map(
            len, [self.multi_dimensions, self.colorbys, self.table_names]
        )
        #
        cols = n_colors if n_dims == 1 else n_dims
        cols = n_tables if cols == 1 else cols
        cols = min(cols, 4)
        #
        layouts = []
        #
        for table_name in self.table_names:
            self.table_name = table_name
            for colorby in self.colorbys:
                if colorby is not None:
                    self.colorby = colorby
                for dimensions in self.multi_dimensions:
                    if None not in dimensions:
                        self.dimensions = dimensions
                    layouts.append(self.render_scatterplot())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


def scatter_plot(
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    basis: Optional[str] = None,
    var_column: Optional[str] = None,
    dimensions: Optional[Union[list[tuple[str, int]], tuple[int, str]]] = None,
    colorby: Optional[Union[list[str], str]] = None,
    layer: Optional[str] = None,
    groups: Optional[list[str]] = "All",
    uselog: Optional[bool] = False,
    dynamic: Optional[bool] = True,
    **kwargs,
):
    """
    A scatter plot using HoloViews from a :class:`~spatialdata.SpatialData`.

    Will render single or multiple plots based on the input. If a single plot
    is to be rendered, it will return a ``DynamicMap`` with buttons to change
    the data plotted.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` instance containing tables
            to plot.
        table_name: The table or list of tables from the
            :class:`~spatialdata.SpatialData` object to plot. If multiple table
            names are provided multiple plots will be rendered.
        basis: The basis for the plot, either 'var', 'var_columns'
            or a field from ``obsm``. Only one ``basis`` can be provided
            at a time.
        var_column: A column from the ``var`` table to use for the
            ``dimensions``, for example alternative 'gene names'. Similar to
            ``basis`` only one ``var_column`` can be provided at a time.
        dimensions: A tuple or list of tuples to plot. If ``basis`` is 'var'
            the ``dimensions`` should indicate ``var_names`` or, if
            ``var_column`` is provided, correspond to categories in the
            ``var_column``. If ``basis`` is 'var_columns' the ``dimensions``
            should indicate the columns from ``var`` to use.  If the ``basis``
            is a field from 'obsm', the ``dimensions`` should be integers
            corresponding to which ``dimensions`` to use. If a list of
            tuples is passed, multiple plots will be rendered.
        colorby: A column to use to color the plot by. If the ``basis`` is
            'var' or an 'obsm' field this should indicate a column from ``obs``
            or another ``var_name`` / category in the ``var_column``. If the
            ``basis`` is 'var_columns' this should indicate another column in
            ``var``. The default is ``None``.
        layer: A layer from the :attr:`~anndata.AnnData.layers` attribute of
            the table to plot. Defaults to use ``X``.
        groups: Groups from the ``colorby`` column to plot (only valid if
            the ``colorby`` column is categorical (defined as having ``dtypes``
            of integer or string or having less than 50 elements). ``groups``
            will be cast to all plots.
        uselog: Plot as log, option added to allow for natural log plus 1 and
            changing for log in dynamic mode. Options are ``False``, 'logx',
            'logy', 'log', 'log1p', 'log1px', 'log1py'.
        dynamic: Whether or not to return a DynamicMap with button for changing
            plotted elements or the plot element itself (only valid if a single
            plot is to be rendered).
        **kwargs: Custom Holoviews options for the scatter plot.

    Returns:
        Either a pn.Row; a Panel layout with widgets and an interactive scatter
        plot or a layout with multiple plots (will not render widgets).
    """
    ensure_backend()
    #
    dimensions = [None, None] if dimensions is None else dimensions
    #
    if (
        isinstance(dimensions[0], list)
        or isinstance(colorby, list)
        or isinstance(table_name, list)
    ):
        kwargs = dict(kwargs)
        kwargs.setdefault("width", 350)
        kwargs.setdefault("height", 350)
        return ScatterPlotLayout(
            sdata=sdata,
            table_names=table_name,
            layer=layer,
            colorbys=colorby,
            basis=basis,
            multi_dimensions=dimensions,
            groups=[groups] if isinstance(groups, str) else groups,
            var_column=var_column,
            uselog=uselog,
            plot_options=kwargs,
        ).render_layout()
    #
    _scatterplot = ScatterPlot(
        sdata=sdata,
        table_name=table_name,
        layer=layer,
        colorby=colorby,
        basis=basis,
        dimensions=dimensions,
        groups=[groups] if isinstance(groups, str) else groups,
        var_column=var_column,
        uselog=uselog,
        plot_options=kwargs,
    )
    #
    if not dynamic:
        return _scatterplot.render_scatterplot()
    #
    widgets = pn.WidgetBox(
        pn.Param(
            _scatterplot,
            name="Scatter Plot Settings",
            parameters=[
                "table_name",
                "basis",
                "var_column",
                "x_dimension",
                "y_dimension",
                "colorby",
                "layer",
                "groups",
                "uselog",
            ],
        )
    )

    dmap = hv.DynamicMap(_scatterplot.render_scatterplot)

    return pn.Row(dmap, widgets)
