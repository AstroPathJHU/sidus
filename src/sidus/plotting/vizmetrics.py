"""plot some metrics"""

from collections.abc import Mapping
from typing import Any, Union, Optional

import holoviews as hv
from holoviews import opts
import numpy as np
import pandas as pd
import panel as pn
import param
from spatialdata import SpatialData

from .vizbase import HVSDataPlotBase, ensure_backend
from ..tools._math import get_histogram, get_histogram_parameters
from ..tools._utils import _is_discrete, _get_std_title, _series_to_category
from ..shared._constants import PlotDocs, MetricWidgets
from ..shared._docs import _docstring


class MetricsPlotBase(HVSDataPlotBase):
    """
    Base class for generating basic metrics plots.

    The base class is created to enable standardization of the histograms
    violins and bar plots. The class is not intended to be used directly.
    """

    kind = param.Selector(objects=["histogram", "violin", "bar"])
    kde = param.Boolean(default=True, doc=PlotDocs.KDE)
    fraction = param.Boolean(default=False)
    log1p = param.Boolean(default=False)
    unique = param.Boolean(default=False)
    step_size = param.Number(default=0, bounds=(0, None))

    def _get_data_df(self):
        """
        Get the data for the plot.

        This method should be overriden in the base class.
        """
        return None

    def _column_name(self):
        if len(self.column.value) > 1 and self.column_id is not None:
            return self.column_id
            # return hv.Dimension("value", label=_get_std_title(self.column_id))
        if len(self.column.value) == 1:
            return self.column.value[0]
        return "values"

    def _get_column_dim(self, value=None, bounds=None):
        value = value if value is not None else self._column_name()
        if bounds is None:
            return hv.Dimension("values", label=_get_std_title(value))
        return hv.Dimension("values", label=_get_std_title(value), range=bounds)

    def _render_histogram_overlay(self, df):
        #
        unique_colors = sorted(df["color"].unique())
        _step_size, bounds = get_histogram_parameters(df["values"].values)
        _step_size = (
            max(_step_size, 1) if self.step_size == 0 else self.step_size
        )
        vdim = "Density" if self.kde else "Frequency"
        pidx = 1 if self.kde else 2
        #
        overlays = []
        for color in unique_colors:
            color_df = df.loc[df["color"] == color]
            if color_df["values"].nunique() < 3:
                continue
            hist_data = get_histogram(
                color_df["values"].values, _step_size, bounds
            )
            overlays.append(
                hv.Area(
                    (hist_data[0], hist_data[pidx]),
                    kdims=self._get_column_dim(bounds=bounds),
                    vdims=vdim,
                    label=_get_std_title(color),
                )
            )
        #
        kdims = (
            []
            if self.colorby == "None"
            else hv.Dimension("color", label=_get_std_title(self.colorby))
        )
        overlay = hv.Overlay(
            overlays, kdims=kdims, group=_get_std_title(self._column_name())
        )
        #
        return overlay.opts(
            opts.Area(
                color=hv.Cycle(self._get_colors_from_cmap(unique_colors)),
                line_color=hv.Cycle(self._get_colors_from_cmap(unique_colors)),
                **self.plot_options,
            ),
            opts.Overlay(**self.legend_options),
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
            group=_get_std_title(self._column_name()),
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
        popts = self.plot_options.copy()
        agg_func = popts.pop("agg_func", "mean")
        if agg_func == "mean":
            agg_func = np.mean
        elif agg_func == "sum":
            agg_func = np.sum
        else:
            raise NotImplementedError(agg_func)
        #
        bars = (
            hv.Bars(
                df,
                kdims=self._get_grouping_dims(),
                vdims=self._get_column_dim(),
                group=_get_std_title(self._column_name()),
            )
            .aggregate(function=agg_func)
            .sort()
        )
        #
        return bars.opts(opts.Bars(cmap=self.cmap, **popts))

    def render_graph(self):
        """
        A placeholder for the method to render the graph for the plot type.

        This method should be overridden in the base class.
        """
        return getattr(self, f"_render_{self.kind}")(self._get_data_df())


@_docstring.interpd
class MetricsPlot(MetricsPlotBase):
    """
    Class for plotting metrics from a spatialdata table as a HoloViews panel.

    Args:
        %(MetricsPlotBase:args)s
        column: %(COLUMN)s
        groupby: %(GROUPBY)s
        basis: %(BASIS)s
        var_column: %(VAR_COLUMN)s
        colorby: %(COLORBY)s
        layer: %(LAYER)s
        kind: %(KIND)s
        uselog: %(USELOG)s
        var_type: The type of the variable to plot, either 'obs' or 'var'.
        kind: %(KIND)s
        kde: %(KDE)s
    """

    basis = param.Selector(default="obs", objects=["obs", "var", "var_columns"])

    @param.depends("colorby", watch=True)
    def _on_colorby_change(self):
        """
        Update available ``groups`` options for selection.
        """
        if self.colorby == "columns":
            self.column.max_items = 10
        else:
            self.column.max_items = 1
        group_opts = self._get_grouping_options(self.colorby)
        # ### add all policy -> all subset, all global, neg, and none
        self.param.colorby_groups.objects = group_opts
        self.param.update(colorby_groups=group_opts)

    @param.depends("groupby", watch=True)
    def _on_groupby_change(self):
        """
        Update available ``groups`` options for selection.
        """
        group_opts = self._get_grouping_options(self.groupby)
        # ### add all policy -> all subset, all global, neg, and none
        self.param.groupby_groups.objects = group_opts
        self.param.update(groupby_groups=group_opts)

    def _get_grouping_categories(self, grouping_id):
        if self.basis == "var_columns":
            gopts = self.adata.var.columns[
                (self._adata_nunique["var"] < 50)
                & (self._adata_nunique["var"] > 1)
            ].tolist()
        else:
            gopts = self.adata.obs.columns[
                (self._adata_nunique["obs"] < 50)
                & (self._adata_nunique["obs"] > 1)
            ].tolist()
            if grouping_id == "colorby":
                return ["None", "columns"] + gopts
        return ["None"] + gopts

    def update_column_options(self):
        """Update available columns for selection."""
        if self.basis in ("obs", "var", "var_columns"):
            column_opts = getattr(
                self, f"_update_{self.basis}_column_options"
            )()
        else:
            raise ValueError("basis must be 'obs', 'var', or 'var_columns'")
        #
        self.column.options = column_opts
        valid_current_cols = [
            col for col in self.column.value if col in column_opts
        ]
        #
        with param.parameterized.discard_events(self):
            if (
                len(self.column.value) == 0
                or (len(valid_current_cols) != len(self.column.value))
                or (len(self.column.value) > 1 and self.colorby != "columns")
            ):
                self.column.value = [column_opts[0]]

    @param.depends("basis", watch=True)
    def _on_basis_change(self):
        #
        self._update_param("colorby", self._get_grouping_categories("colorby"))
        self._on_colorby_change()
        #
        self._update_param("groupby", self._get_grouping_categories("groupby"))
        self._on_groupby_change()
        #
        self.update_column_options()

    @param.depends("var_column", watch=True)
    def _on_var_column_change(self):
        """
        If the basis is var and the var_names change we should update as well.

        The dimensions should be updated to reflect the new ``var_names``.
        """
        if self.basis == "var":
            self.update_column_options()

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        super()._on_table_change()
        self._on_basis_change()

    def _get_data_df(self):
        #
        df = pd.DataFrame(
            {"values": self._get_data(column=self.column.value[0])},
            index=self.adata.obs.index,
        )
        #
        df = df.dropna()
        #
        if self.colorby in self.adata.obs:  # and self.colorby != "None"
            col_data = self.adata.obs.loc[:, self.colorby]
            self._update_cmap(col_data)
            df["color"] = col_data.astype(str)
        else:
            df["color"] = "All"
            self._update_cmap(None)
        #
        if self.groupby in self.adata.obs:  # and self.groupby != "None"
            df["group"] = self.adata.obs.loc[:, self.groupby].astype(str)
        else:
            df["group"] = "All"
        #
        if self.colorby == "columns":
            df["color"] = self.column.value[0]
            dfs = [df]
            for col in self.column.value[1:]:
                df_c = pd.DataFrame(
                    {"values": self._get_data(column=col)},
                    index=self.adata.obs.index,
                )
                df_c["color"] = col
                dfs.append(df_c)
            df = pd.concat(dfs)
        #
        if len(self.param.colorby_groups.objects) > 1:
            g = [str(gp) for gp in self.colorby_groups]
            df = df.loc[df["color"].isin(g)]
        if len(self.param.groupby_groups.objects) > 1:
            g = [str(gp) for gp in self.groupby_groups]
            df = df.loc[df["group"].isin(g)]
        #
        return df

    @param.depends(
        "table_name",
        "basis",
        "column.value",
        "var_column",
        "layer",
        "colorby",
        "colorby_groups",
        "groupby",
        "groupby_groups",
        "kde",
    )
    def render_graph(self):
        """
        Render the graph for the plot type.

        Would need to add an optional depends on ``groupby``
        """
        if len(self.column.value) > 0:
            return getattr(self, f"_render_{self.kind}")(self._get_data_df())
        return getattr(self, f"_render_{self.kind}")(self._empty_plot_df())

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
        for table_name in self.table_names:
            if table_name is not None:
                self.table_name = table_name
            for column in self.columns:
                self.handle_column_input(column)
                layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


def _bottom_widgets_row(_plot, bottom_left, bottom_right):
    """
    Define the bottom widgets for the plot.

    Args:
        bottom_left: The left side widgets.
        bottom_right: The right side widgets.

    Returns:
        A dictionary with the defined widgets.
    """
    return pn.Row(
        pn.Param(
            _plot.param,
            parameters=list(bottom_left.keys()),
            widgets=bottom_left,
            show_name=False,
            margin=2,
        ),
        pn.Param(
            _plot.param,
            parameters=list(bottom_right.keys()),
            widgets=bottom_right,
            show_name=False,
            margin=2,
        ),
    )


def _create_plot_grid(widgets, _plot):
    """
    Create a grid layout for the plot.

    Args:
        widgets: The widgets to display.
        _plot: The plot to display.

    Returns:
        A grid layout with the widgets and the plot.
    """
    gspec = pn.GridSpec(
        max_width=800,
        ncols=5,
        sizing_mode="scale_both",
        max_height=400,
        design=pn.theme.Material,
    )
    gspec[:, 0:2] = pn.Card(widgets, hide_header=True)
    gspec[0:4, 2:5] = hv.DynamicMap(_plot.render_graph).opts(responsive=True)
    return gspec


@_docstring.interpd
def metrics_plot(
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    column: Union[str, Mapping[str, Any], list[str, Mapping[str, Any]]] = None,
    basis: Optional[str] = "obs",
    layer: Optional[str] = None,
    colorby: Optional[str] = None,
    colorby_groups: Optional[Union[str, list[str]]] = None,
    groupby: Optional[str] = None,
    groupby_groups: Optional[Union[str, list[str]]] = None,
    kind: Optional[str] = "histogram",
    kde: Optional[bool] = True,
    step_size: Optional[float] = 0,
    dynamic: Optional[bool] = True,
    **plot_options,
):
    """
    Creates a visualization of a table in SpatialData.

    Args:
        %(MetricsPlot:args)s
        dynamic: %(DYNAMIC)s
        **plot_options: Custom Holoviews options for the plot kind.

    Returns:
        Either a pn.Row; a Panel layout with widgets and an interactive
        plot or a layout with multiple plots (will not render widgets).
    """
    ensure_backend("bokeh")
    #
    _plot = MetricsPlot(
        sdata=sdata,
        table_name=table_name,
        column=column,
        basis=basis,
        layer=layer,
        colorby=colorby,
        colorby_groups=colorby_groups,
        groupby=groupby,
        groupby_groups=groupby_groups,
        kind=kind,
        kde=kde,
        step_size=step_size,
        plot_options=plot_options,
    )
    #
    if any(isinstance(x, list) for x in (table_name, column)) or (
        kind == "histogram" and groupby is not None
    ):
        return _plot.render_layout()
    #
    if not dynamic:
        return _plot.render_graph()
    #
    bottom_right = MetricWidgets.BOTTOM_RIGHT.copy()
    #
    if kind == "histogram":
        bottom_right["kde"] = {"type": pn.widgets.Checkbox}
    else:
        bottom_right["groupby"] = MetricWidgets.SELECTOR
        bottom_right["groupby_groups"] = MetricWidgets.MULTI_CHOICE
    #
    widgets = pn.Column(
        pn.Param(
            _plot.param,
            parameters=list(MetricWidgets.TOP.keys()),
            widgets=MetricWidgets.TOP,
            show_name=False,
        ),
        _plot.column,
        _bottom_widgets_row(_plot, MetricWidgets.BOTTOM_LEFT, bottom_right),
    )
    #
    return _create_plot_grid(widgets, _plot)


class ScatterPlotBase(HVSDataPlotBase):
    """
    Class for plotting scatter plots as a HoloViews panel.
    """

    basis = param.Selector(default=None, objects=[])
    dimensions = param.ListSelector(
        default=[None, None], doc=PlotDocs.DIMENSIONS
    )
    x_dimension = param.Selector(default=None, objects=[])
    y_dimension = param.Selector(default=None, objects=[])
    kind = param.Selector(default="scatter", objects=["scatter"])

    def __init__(self, *args, dimensions=None, colorby=None, **params):
        #
        if isinstance(dimensions[0], list):
            self.multi_dimensions = dimensions
            dimensions = None
        else:
            self.multi_dimensions = [dimensions]
        #
        if isinstance(colorby, list):
            self.colorbys = colorby
            colorby = None
        else:
            self.colorbys = [colorby]
        super().__init__(
            *args, dimensions=dimensions, colorby=colorby, **params
        )

    @param.depends("x_dimension", "y_dimension", watch=True)
    def _on_xy_dimension_change(self):
        self.dimensions = [self.x_dimension, self.y_dimension]

    def _update_dims(self, x, y, lbl=None):
        #
        dims = self._check_uselog(x, y)
        lims = self._get_lims(*dims)
        #
        if lbl is not None:
            x_lbl = _get_std_title(f"{lbl} {str(self.dimensions[0])}")
            y_lbl = _get_std_title(f"{lbl} {str(self.dimensions[1])}")
        else:
            x_lbl = _get_std_title(str(self.dimensions[0]))
            y_lbl = _get_std_title(str(self.dimensions[1]))
        #
        kdims = [
            hv.Dimension("x", label=x_lbl, range=lims[0]),
            hv.Dimension("y", label=y_lbl, range=lims[1]),
        ]
        #
        return (pd.DataFrame({"x": dims[0], "y": dims[1]}), kdims, lims)

    def render_scatterplot(self):
        """
        Render the scatterplot.

        This method should be overridden in the base class.
        """
        return hv.Points(self._get_data()).opts(**self.plot_options)

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        n_dims, n_colors, n_tables = map(
            len, [self.multi_dimensions, self.colorbys, self.table_names]
        )
        #
        self.plot_options.setdefault("width", 350)
        self.plot_options.setdefault("height", 350)
        #
        cols = n_colors if n_dims == 1 else n_dims
        cols = n_tables if cols == 1 else cols
        cols = min(cols, 4)
        #
        layouts = []
        #
        for table_name in self.table_names:
            if table_name is not None:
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


class ScatterPlot(ScatterPlotBase):
    """
    Class for plotting scatter plots as a HoloViews panel.
    """

    def update_dimensions_options(self):
        """
        Update ``dimensions`` options based on the selected ``basis``.
        """
        if self.basis == "var":
            dimensions_opts = self._update_var_column_options()
        elif self.basis == "var_columns":
            dimensions_opts = self.adata.var.select_dtypes(
                include=np.number
            ).columns.tolist()
        else:
            dimensions_opts = list(
                range(0, self.adata.obsm[self.basis].shape[1])
            )  # columns in obsm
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

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        super()._on_table_change()
        basi = ["var", "var_columns"]
        #
        for bas in ("X_pca", "X_umap", "X_tsne", "X_diffmap"):
            if bas in self.adata.obsm:
                basi.append(bas)
        #
        self._update_param("basis", basi)
        self.update_dimensions_options()
        self.update_colorby_options()

    @param.depends("basis", watch=True)
    def _on_basis_change(self):
        self.param.update(uselog=False)  # seems to reinvoke
        self.update_dimensions_options()
        self.update_colorby_options()

    @param.depends("var_column", watch=True)
    def _on_var_column_change(self):
        """
        If the basis is var and the var_names change we should update as well.

        The dimensions should be updated to reflect the new ``var_names``.
        ? should the colorby options change?
        """
        if self.basis == "var":
            self.update_dimensions_options()
            self.update_colorby_options()

    @param.depends("colorby", watch=True)
    def _on_colorby_change(self):
        group_opts = self._get_grouping_options(
            self.colorby, default_categorical=False, update_cmap=True
        )
        #
        self.param.colorby_groups.objects = group_opts
        self.param.update(colorby_groups=group_opts)

    def _var_scatterplot(self, grps):
        """
        Get the data for the scatterplot from var type data.

        This method should be overriden in the base class.
        """
        #
        dims = (
            self._get_data(
                element=self.basis,
                column=self.dimensions[0],
                field=None,
                groups=grps,
            ),
            self._get_data(
                element=self.basis,
                column=self.dimensions[1],
                field=None,
                groups=grps,
            ),
        )
        #
        dims, kdims, lims = self._update_dims(*dims)
        #
        if self.colorby != "None" and self.basis == "var_columns":
            color = self._get_data(
                element=self.basis, column=self.colorby, groups=grps
            )
            if isinstance(color, pd.Series):
                color = color.values
            dims["color"] = color
        #
        return dims, kdims, lims

    def _obsm_scatterplot(self, grps):
        """
        Get the data for the scatterplot from obsm.

        This method should be overriden in the base class.
        """
        #
        dims = (
            self._get_data(
                element="obsm",
                column=self.dimensions[0],
                field=self.basis,
                groups=grps,
            ),
            self._get_data(
                element="obsm",
                column=self.dimensions[1],
                field=self.basis,
                groups=grps,
            ),
        )
        #
        dims, kdims, lims = self._update_dims(
            *dims, lbl=self.basis.replace("X_", "").upper()
        )
        #
        if self.colorby != "None":
            color = self._get_data(column=self.colorby, groups=grps)
            if isinstance(color, pd.Series):
                color = color.values
            dims["color"] = color
        #
        return dims, kdims, lims

    @param.depends(
        "table_name",
        "basis",
        "var_column",
        "dimensions",
        "colorby",
        "layer",
        "colorby_groups",
        "uselog",
    )
    def render_scatterplot(self):
        """
        collect the data and render the heatmap when any settings change.
        """
        grps = (
            [self.basis, self.colorby, self.colorby_groups]
            if len(self.param.colorby_groups.objects) > 1
            else None
        )
        #
        if self.basis in ("var", "var_columns"):
            dims, kdims, lims = self._var_scatterplot(grps)
        else:
            dims, kdims, lims = self._obsm_scatterplot(grps)
        #
        if self.colorby == "None":
            return hv.Points(dims, kdims=kdims).opts(
                cmap=self.cmap, xlim=lims[0], ylim=lims[1], **self.plot_options
            )
        #
        if _is_discrete(dims["color"], 10):
            dims["color"] = _series_to_category(dims["color"])
            legend_pos = "bottom_left"
        else:
            legend_pos = "top_right"
        #
        return hv.Points(
            dims, kdims=kdims, vdims=hv.Dimension("color", label=self.colorby)
        ).opts(
            color="color",
            cmap=self.cmap,
            xlim=lims[0],
            ylim=lims[1],
            legend_position=legend_pos,
            **self.plot_options,
        )


@_docstring.interpd
def scatter_plot(
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    basis: Optional[str] = None,
    var_column: Optional[str] = None,
    dimensions: Optional[Union[list[tuple[str, int]], tuple[int, str]]] = None,
    colorby: Optional[Union[list[str], str]] = None,
    layer: Optional[str] = None,
    colorby_groups: Optional[Union[str, list[str]]] = None,
    uselog: Optional[bool] = False,
    dynamic: Optional[bool] = True,
    **plot_options,
):
    """
    A scatter plot using HoloViews from a :class:`~spatialdata.SpatialData`.

    Will render single or multiple plots based on the input. If a single plot
    is to be rendered, it will return a ``DynamicMap`` with buttons to change
    the data plotted.

    Args:
        %(HVSDataPlotBase:args)s
        basis: The basis for the plot, either 'var', 'var_columns'
            or a field from ``obsm``. Only one ``basis`` can be provided
            at a time.
        var_column: %(VAR_COLUMN)s
        dimensions: A tuple or list of tuples to plot. If ``basis`` is 'var'
            the ``dimensions`` should indicate ``var_names`` or, if
            ``var_column`` is provided, correspond to categories in the
            ``var_column``. If ``basis`` is 'var_columns' the ``dimensions``
            should indicate the columns from ``var`` to use.  If the ``basis``
            is a field from 'obsm', the ``dimensions`` should be integers
            corresponding to which ``dimensions`` to use. If a list of
            tuples is passed, multiple plots will be rendered.
        colorby: %(COLORBY)s
        layer: %(LAYER)s
        colorby_groups: Groups from the ``colorby`` column to plot (only valid
            if
            the ``colorby`` column is categorical (defined as having ``dtypes``
            of integer or string or having less than 50 elements). ``groups``
            will be cast to all plots.
        uselog: %(USELOG)s
        dynamic: %(DYNAMIC)s
        **plot_options: Custom Holoviews options for the plot kind.

    Returns:
        Either a pn.Row; a Panel layout with widgets and an interactive scatter
        plot or a layout with multiple plots (will not render widgets).
    """
    ensure_backend()
    #
    dimensions = [None, None] if dimensions is None else dimensions
    #
    _scatterplot = ScatterPlot(
        sdata=sdata,
        table_name=table_name,
        layer=layer,
        colorby=colorby,
        basis=basis,
        dimensions=dimensions,
        colorby_groups=colorby_groups,
        var_column=var_column,
        uselog=uselog,
        plot_options=plot_options,
    )
    #
    if (
        isinstance(dimensions[0], list)
        or isinstance(colorby, list)
        or isinstance(table_name, list)
    ):
        return _scatterplot.render_layout()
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
                "colorby_groups",
                "uselog",
            ],
        )
    )

    dmap = hv.DynamicMap(_scatterplot.render_scatterplot)

    return pn.Row(dmap, widgets)
