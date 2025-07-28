"""plot some metrics"""

from abc import abstractmethod

import holoviews as hv
from holoviews import opts
import numpy as np
import pandas as pd
import panel as pn
import param

from .hv_base import HVRenderBase, HVSDataPlotBase
from ..shared._constants import PlotDocs, MetricWidgets, ScatterWidgets
from ..shared._docs import _docstring
from ..tools._math import get_histogram, get_histogram_parameters
from ..tools._utils import _is_discrete, _get_std_title, _series_to_category


class MetricsPlotBase(HVSDataPlotBase):
    """
    Base class for generating basic metrics plots.

    The base class is created to enable standardization of the histograms
    violins and bar plots. The class is not intended to be used directly.
    """

    __abstract = True

    kind = param.Selector(objects=["histogram", "violin", "bar"])
    kde = param.Boolean(default=True, doc=PlotDocs.KDE)
    step_size = param.Number(default=0, bounds=(0, None))

    @property
    def as_layout(self):
        """
        Logical which determines when plotting should be returned as a layout.
        """
        return (
            len(self.table_names) > 1
            or (self.kind == "histogram" and self.groupby != "None")
            or (len(self.columns) > 1 and self.colorby != "columns")
        )

    @property
    @abstractmethod
    def groupby_opts(self):
        """
        Available options for the groupby parameter.
        """

    @property
    @abstractmethod
    def colorby_opts(self):
        """
        Available options for the colorby parameter.
        """

    @abstractmethod
    def _on_groupby_change(self):
        """
        Update available ``groups`` options for selection.
        """

    @abstractmethod
    def _on_colorby_change(self):
        """
        Update available ``colorby`` options for selection.
        """

    @abstractmethod
    def _column_name(self):
        """
        The label for the column to be plotted.
        """

    def _update_column_options(self):
        """
        Update available columns for selection.

        Updates the column options based on the current basis and colorby
        selection. For example, if the basis is 'var_columns', it will update
        the column options to include the var columns. This method triggers
        a change in the plot unless it is silenced externally, if silenced
        it must be triggered manually to sync with ``column_options`` and the
        plot itself.
        """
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

    def _default_grouping_categories(self, with_columns=False):
        """
        Used to get the grouping categories for colorby or groupby.

        Lanched in _on_basis_change. Differentiates between obs and var
        basis vs var_columns basis.
        """
        elem = "var" if self.basis == "var_columns" else "obs"
        gopts = self.adata_element.columns[
            (self._adata_nunique[elem] < 20) & (self._adata_nunique[elem] > 1)
        ].tolist()
        if with_columns:
            return ["None", "columns"] + gopts
        return ["None"] + gopts

    def _on_basis_change(self):
        #
        self._update_param("colorby", self.colorby_opts)
        self._update_param("groupby", self.groupby_opts)
        self._update_column_options()
        self._on_colorby_change()
        self._on_groupby_change()

    def _on_table_name_change(self):
        super()._on_table_name_change()
        self._on_basis_change()

    def _initialize_params(self):
        self._on_table_name_change()

    def _on_var_column_change(self):
        """
        If the basis is var and the var_names change we should update as well.

        The dimensions should be updated to reflect the new ``var_names``.
        """
        if self.basis == "var":
            self._update_column_options()

    def _get_column_dim(self, value=None, bounds=None):
        name = value or self._column_name()
        dim = hv.Dimension("values", label=_get_std_title(name))
        return dim if bounds is None else dim.clone(range=bounds)

    def _histogram_from_df(self, df, c_color, _step_size, bounds):
        """
        Generate a histogram from the DataFrame.

        Args:
            df: The DataFrame containing the data.
            c_color: The color for the histogram.
            _step_size: The step size for the histogram.
            bounds: The bounds for the histogram.

        Returns:
            A HoloViews Area object representing the histogram.
        """
        vdim, pidx = ["Density", 1] if self.kde else ["Frequency", 2]
        color_df = df.loc[df["color"] == c_color, "values"]
        hist_data = get_histogram(color_df.values, _step_size, bounds)
        return hv.Area(
            (hist_data[0], hist_data[pidx]),
            kdims=self._get_column_dim(bounds=bounds),
            vdims=hv.Dimension(vdim),
            label=_get_std_title(c_color),
        )

    def _render_histogram_overlay(self, df):
        #
        uni_col = sorted(df["color"].unique())
        _step_size, bounds = get_histogram_parameters(
            df["values"].values, self.step_size
        )
        #
        overlays = []
        for c_color in uni_col:
            overlays.append(
                self._histogram_from_df(df, c_color, _step_size, bounds)
            )
        #
        c_cycle = hv.Cycle(self._get_colors_from_cmap(uni_col))
        kdim = (
            []
            if self.colorby == "None"
            else [
                hv.Dimension(
                    "color", label=_get_std_title(self.colorby), values=uni_col
                )
            ]
        )
        overlays = hv.Overlay(
            overlays,
            group=_get_std_title(self._column_name()),
            kdims=kdim,
        )
        return overlays.opts(
            opts.Area(
                fill_color=c_cycle, line_color=c_cycle, **self.plot_options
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
        cols = len(self.groupby_groups)
        #
        for group in sorted(self.groupby_groups):
            group_id = f"{self.groupby}: {str(group)} - "
            group_df = df.loc[df["group"] == group]
            overlay = self._render_histogram_overlay(group_df)
            layouts.append(overlay.relabel(group_id))
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)

    def _get_grouping_kdims(self):
        """
        get the kdims for Violin and Bar plots.
        """
        if self.groupby == "None" and self.colorby == "None":
            return hv.Dimension("group", label="Group")
        #
        kdims = []
        #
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
            kdims=self._get_grouping_kdims(),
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
                kdims=self._get_grouping_kdims(),
                vdims=self._get_column_dim(),
                group=_get_std_title(self._column_name()),
            )
            .aggregate(function=agg_func)
            .sort()
        )
        # to color groups with no colorby
        # use color=hv.dim("group").str()
        # is buggy with colorby for some reason
        #
        return bars.opts(opts.Bars(cmap=self.cmap, **popts))

    @abstractmethod
    def _get_data_df(self):
        """
        Get the DataFrame containing the data to be plotted.

        This method should be implemented in subclasses to return the
        appropriate DataFrame based on the current parameters.
        """

    @param.depends("_nrenders", watch=False)
    def render_graph(self):
        """
        Render the graph for the plot type.

        Would need to add an optional depends on ``groupby``
        """
        if len(self.column_value) > 0:
            return getattr(self, f"_render_{self.kind}")(self._get_data_df())
        return getattr(self, f"_render_{self.kind}")(self._empty_plot_df())

    def _validate_column_inputs(self, column):
        """
        Validate the column input for the plot.

        Args:
            column: The column input to validate.

        Raises:
            TypeError: If the column input is not valid.
        """
        if column is None:
            return
        if not isinstance(column, (str, list)):
            raise TypeError(
                f"Invalid column type: {type(column)}, column "
                "should be None, a string, list of strings, or"
                " a set of mappings."
            )
        column = [column] if isinstance(column, str) else column
        if len(column) > 1 and self.colorby != "columns":
            raise ValueError(
                "Passing a list of `columns` with `colorby`!= `columns` "
                "implies rendering multiple plots. When rendering as a "
                "layout all plots rendered together should use `colorby` "
                "as `columns` or `columns` should be a list of strings or "
                "a mapping of plot ids to single columns."
            )
        self.column.value = column

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        if self.kind == "histogram" and self.groupby != "None":
            cols = len(self.groupby_groups)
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
            if isinstance(self.columns, list):
                for column in self.columns:
                    self._validate_column_inputs(column)
                    layouts.append(self.render_graph())
            elif isinstance(self.columns, dict):
                for self.column_id, column in self.columns.items():
                    self._validate_column_inputs(column)
                    layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


@_docstring.interpd
class MetricsPlot(MetricsPlotBase, HVRenderBase):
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

    @property
    def widgets(self):
        """
        Return the widgets for the metrics panel grid.
        """
        return pn.Column(
            self._widget_param(MetricWidgets.TOP),
            self.column,
            self._build_widgets_row(
                MetricWidgets.BOTTOM_LEFT,
                (
                    MetricWidgets.BOTTOM_RIGHT
                    if self.kind != "histogram"
                    else MetricWidgets.BOTTOM_RIGHT_HISTOGRAM
                ),
            ),
        )

    @property
    def groupby_opts(self):
        """
        Available options for the groupby parameter.
        """
        return self._default_grouping_categories()

    @property
    def colorby_opts(self):
        """
        Available options for the colorby parameter.
        """
        return self._default_grouping_categories(with_columns=True)

    def _on_groupby_change(self):
        """
        Update available ``groups`` options for selection.
        """
        self._sync_group_options("groupby")

    def _on_colorby_change(self):
        """
        Update available ``colorby`` options for selection.
        """
        self._sync_group_options("colorby")
        #
        if self.colorby != "columns" and len(self.column_value) > 1:
            self._update_column_options()

    def _column_name(self):
        """
        The label for the column to be plotted.
        """
        if self.colorby == "columns":
            if self.column_id is not None:
                return self.column_id
        elif len(self.column_value) == 1:
            return self.column_value[0]
        return "values"

    def _get_data_df(self):
        #
        df = self._get_data(element=self.basis, column=self.column_value)
        if isinstance(df, np.ndarray):
            df = pd.DataFrame(
                df, columns=self.column_value, index=self.adata_element.index
            )
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"Expected data to be a DataFrame, got {type(df)}"
                "internal error, please report."
            )
        #
        if self.groupby in self.adata_element:
            df["group"] = self.adata_element.loc[:, self.groupby].astype(str)
        else:
            df["group"] = "All"
        #
        if self.colorby == "columns":
            df = df.melt(var_name="color", value_name="values", id_vars="group")
            self._update_cmap(None, uns=self.adata.uns)
        elif self.colorby in self.adata_element:
            # could do better if colorby is in obs and column in obs
            df = df.rename(columns={self.column_value[0]: "values"})
            col_data = self.adata_element.loc[:, self.colorby]
            self._update_cmap(col_data, uns=self.adata.uns)
            df["color"] = col_data.astype(str)
        else:
            df = df.rename(columns={self.column_value[0]: "values"})
            df["color"] = "All"
            self._update_cmap(None, uns=self.adata.uns)
        #
        if len(self.param.colorby_groups.objects) > 1:
            df = df[df["color"].isin(map(str, self.colorby_groups))]
        if len(self.param.groupby_groups.objects) > 1:
            df = df[df["group"].isin(map(str, self.groupby_groups))]
        #
        return df


class ScatterPlotBase(HVSDataPlotBase):
    """
    Base abstract class for plotting scatter plots as a HoloViews panel.
    """

    __abstract = True

    basis = param.Selector(default=None, objects=[])
    dimensions = param.ListSelector(
        default=[None, None], doc=PlotDocs.DIMENSIONS
    )
    x_dimension = param.Selector(default=None, objects=[])
    y_dimension = param.Selector(default=None, objects=[])
    kind = param.Selector(default="scatter", objects=["scatter"])

    def __init__(self, *args, dimensions=None, **params):
        #
        self.colorbys, self.x_dimensions, self.y_dimensions = [[None]] * 3
        i_dims = {
            "x_dimensions": self._parse_dimensions(dimensions, ndim=0),
            "y_dimensions": self._parse_dimensions(dimensions, ndim=1),
            "colorbys": params.pop("colorby", None),
        }
        i_dim_vals = self._init_iterable_params(**i_dims)
        #
        super().__init__(
            *args, dimensions=i_dim_vals[:2], colorby=i_dim_vals[2], **params
        )

    @property
    def as_layout(self):
        """
        Logical which determines when plotting should be returned as a layout.
        """
        return (
            len(self.x_dimensions) > 1
            or len(self.colorbys) > 1
            or len(self.table_names) > 1
        )

    @property
    def obsm_array_basis_opts(self):
        """
        Get the basis for the x dimension based on the selected basis.

        Returns:
            The basis for the x dimension.
        """
        return [bas for bas in self.adata.obsm if bas.startswith("X_")]

    @property
    @abstractmethod
    def default_basis_opts(self):
        """
        The default basis options for the scatter plot.
        """

    @property
    @abstractmethod
    def colorby_opts(self):
        """
        Collect available ``colorby`` options for selection.

        Need to restrict large categories to avoid performance issues.
        """

    @property
    def dimensions_opts(self):
        """
        Find the available dimensions options based on the basis.

        Returns:
            A list of available dimensions options.
        """
        if self.basis == "var":
            return self._update_var_column_options()
        if self.basis == "var_columns":
            return self._update_var_columns_column_options()
        return list(range(0, self.adata.obsm[self.basis].shape[1]))

    @staticmethod
    def _parse_dimensions(dimensions, ndim):
        if not isinstance(dimensions, list):
            return None
        if isinstance(dimensions, list) and isinstance(dimensions[0], list):
            return [dim[ndim] for dim in dimensions]
        return dimensions[ndim]

    def _on_x_dimension_change(self):
        self.dimensions[0] = self.x_dimension

    def _on_y_dimension_change(self):
        self.dimensions[1] = self.y_dimension

    def _update_dimensions_options(self):
        """
        Update ``dimensions`` options based on the selected ``basis``.
        """
        d_opts = self.dimensions_opts
        self._update_param("dimensions", d_opts)
        #
        self.param.x_dimension.objects = d_opts
        self.param.y_dimension.objects = d_opts
        #
        self.param.update(
            x_dimension=self.dimensions[0], y_dimension=self.dimensions[1]
        )

    def _on_table_name_change(self):
        #
        super()._on_table_name_change()
        self._update_param(
            "basis", self.default_basis_opts + self.obsm_array_basis_opts
        )
        self._on_basis_change()

    def _on_basis_change(self):
        self._update_param("colorby", self.colorby_opts)
        self._on_colorby_change()
        self.param.update(uselog=False)
        self._update_dimensions_options()

    def _initialize_params(self):
        self._on_table_name_change()

    def _on_var_column_change(self):
        """
        If the basis is var and the var_names change we should update as well.

        The dimensions should be updated to reflect the new ``var_names``.
        """
        if self.basis == "var":
            self._update_dimensions_options()

    @abstractmethod
    def _on_colorby_change(self):
        """
        Update available ``colorby`` options for selection.
        """

    @abstractmethod
    def _get_default_basis_data(self):
        """
        Get data method for the default basis options.
        """

    def _get_colorby_column_data(self, df):
        """
        Add a color column to the DataFrame based on the colorby selection.

        Args:
            df: The DataFrame to which the color column will be added.

        Returns:
            The DataFrame with the added color column.
        """
        el = self.basis if self.basis == "var_columns" else None
        color = self._get_data(element=el, column=self.colorby)
        #
        if len(self.param.colorby_groups.objects) > 1:
            if not isinstance(color, pd.DataFrame):
                raise TypeError(
                    "Internal error, colorby should be a DataFrame "
                    f"but got {type(color)}, please report."
                )
            df["color"] = color.astype(str)
            return df[df["color"].isin(map(str, self.colorby_groups))]
        #
        if isinstance(color, np.ndarray):
            color = pd.Series(
                color, index=self.adata_element.index, name="color"
            )
        #
        df["color"] = color
        return df

    def _get_data_df(self):
        #
        if self.basis in self.default_basis_opts:
            df = self._get_default_basis_data()
        else:
            df = self._get_data(
                element="obsm", column=self.dimensions, field=self.basis
            )
        #
        if isinstance(df, np.ndarray):
            df = pd.DataFrame(
                df, columns=["x", "y"], index=self.adata_element.index
            )
        else:
            df = df.rename(
                columns={self.dimensions[0]: "x", self.dimensions[1]: "y"}
            )
        # dims = self._check_uselog(x, y)
        if self.colorby != "None":
            return self._get_colorby_column_data(df)
        return df

    def _kdim(self, axis, lims, lbl=None):
        """
        Get the label for the dimension based on the ndim.

        Args:
            ndim: The dimension index (0 or 1).
            lbl: Optional label to prepend to the dimension label.

        Returns:
            A holoviews dimension with a formatted label.
        """
        ndim = 0 if axis == "x" else 1
        if lbl is not None:
            lbl = _get_std_title(f"{lbl} {str(self.dimensions[ndim])}")
        else:
            lbl = _get_std_title(str(self.dimensions[ndim]))
        return hv.Dimension(axis, label=lbl, range=lims[ndim])

    def _get_dims(self, df):
        """
        Get the dimensions for the scatter plot.

        Args:
            df: The DataFrame containing the data.

        Returns:
            A tuple of x and y dimensions.
        """
        if self.basis in self.default_basis_opts:
            lbl = None
        else:
            lbl = self.basis.replace("X_", "").upper()
        lims = self._get_lims(df["x"].values, df["y"].values)
        kdims = [self._kdim("x", lims, lbl), self._kdim("y", lims, lbl)]
        return kdims, lims

    def _render_scatter_no_color(self):
        """
        Render a scatter plot without color grouping.
        """
        df = self._get_data_df()
        kdims, lims = self._get_dims(df)
        self._update_cmap(None, default_categorical=False, uns=self.adata.uns)
        #
        return hv.Points(df, kdims=kdims).opts(
            cmap=self.cmap, xlim=lims[0], ylim=lims[1], **self.plot_options
        )

    def _render_scatter_color(self):
        """
        Render a scatter plot with color grouping.
        """
        df = self._get_data_df()
        kdims, lims = self._get_dims(df)
        self._update_cmap(
            df["color"], default_categorical=False, uns=self.adata.uns
        )
        #
        _plot_opts = self.plot_options.copy()
        _plot_opts.update(
            {
                "color": hv.dim("color"),
                "cmap": self.cmap,
                "xlim": lims[0],
                "ylim": lims[1],
            }
        )
        #
        if _is_discrete(df["color"], 10):
            df["color"] = _series_to_category(df["color"])
            _plot_opts["legend_position"] = "bottom_left"
        else:
            _plot_opts["legend_position"] = "top_right"
        #
        vdims = [hv.Dimension("color", label=self.colorby)]
        if "count" in df.columns:
            size_scaling = _plot_opts.pop("size", 10)
            _plot_opts["size"] = hv.dim("count").norm() * size_scaling
            vdims.append(hv.Dimension("count"))
            _plot_opts.setdefault("alpha", 0.5)
        #
        return hv.Points(df, kdims=kdims, vdims=vdims).opts(**_plot_opts)

    @param.depends("_nrenders", watch=False)
    def render_graph(self):
        """
        collect the data and render the heatmap when any settings change.
        """
        if self.colorby == "None":
            return self._render_scatter_no_color()
        return self._render_scatter_color()

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        n_dims, n_colors, n_tables = map(
            len, [self.x_dimensions, self.colorbys, self.table_names]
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
                for i, dims in enumerate(self.x_dimensions):
                    if dims is not None:
                        self.dimensions = [dims, self.y_dimensions[i]]
                    layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


class ScatterPlot(ScatterPlotBase, HVRenderBase):
    """
    Class for plotting scatter plots as a HoloViews panel.
    """

    @property
    def widgets(self):
        """
        Return the widgets for the metrics panel grid.
        """
        return pn.Column(
            self._build_widgets_row(
                ScatterWidgets.TOP_LEFT,
                ScatterWidgets.TOP_RIGHT,
            ),
            self._build_widgets_row(
                ScatterWidgets.BOTTOM_LEFT,
                ScatterWidgets.BOTTOM_RIGHT,
            ),
        )

    @property
    def default_basis_opts(self):
        """
        The default basis options for the scatter plot.
        """
        return ["var", "var_columns"]

    @property
    def colorby_opts(self):
        """
        Collect available ``colorby`` options for selection.

        Need to restrict large categories to avoid performance issues.
        """
        if self.basis == "var_columns":
            return ["None"] + self.adata.var.columns.tolist()
        return (
            ["None"]
            + self.adata.obs.columns.tolist()
            + self._update_var_column_options()
        )

    def _on_colorby_change(self):
        """
        Update available ``colorby`` options for selection.
        """
        self._sync_group_options("colorby", default_categorical=False)

    def _get_default_basis_data(self):
        """
        Get data method for the default basis options.
        """
        return self._get_data(element=self.basis, column=self.dimensions)
