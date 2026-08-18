"""plot some metrics."""

from abc import abstractmethod
from typing import Any

import datashader as ds
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import param
from holoviews import opts
from holoviews.operation.datashader import datashade, dynspread, rasterize
from pandas import DataFrame, Series

from sidus.plotting._hvplots.hv_base import HVRenderBase, HVSDataPlotBase
from sidus.shared._constants.plotconst import MetricWidgets, PlotOptions, ScatterWidgets
from sidus.shared._docs import PlotDocs, _docstring
from sidus.tools.handlers._tables import _select_adata_elements_by_nunique
from sidus.utils._math import get_histogram, get_histogram_parameters
from sidus.utils._utils import (
    StratifiedSampler,
    _get_std_title,
    _is_discrete,
    zero_padded_dataframe,
)


class MetricsPlotBase(HVSDataPlotBase):
    """Base class for generating basic metrics plots.

    The base class is created to enable standardization of the histograms
    violins and bar plots. The class is not intended to be used directly.
    """

    __abstract = True

    kind = param.Selector(objects=["histogram", "violin", "bar"])
    kde = param.Boolean(default=True, doc=PlotDocs.KDE)
    step_size = param.Number(default=0, bounds=(0, None))
    agg_func = param.Selector(objects=["mean", "median", "sum"], default="mean")

    @property
    def as_layout(self) -> bool:
        """Determines when plotting should be returned as a layout."""
        return (
            len(self.table_names) > 1
            or (self.kind == "histogram" and self.groupby != "None")
            or (len(self.columns) > 1 and self.colorby != "columns")
        )

    @property
    @abstractmethod
    def groupby_opts(self) -> list[str]:
        """Available options for the groupby parameter."""

    @property
    @abstractmethod
    def colorby_opts(self) -> list[str]:
        """Available options for the colorby parameter."""

    @abstractmethod
    def _on_groupby_change(self) -> None:
        """Update available ``groups`` options for selection."""

    @abstractmethod
    def _on_colorby_change(self) -> None:
        """Update available ``colorby`` options for selection."""

    @abstractmethod
    def _column_name(self) -> str:
        """The label for the column to be plotted."""

    def _default_grouping_categories(self, *, with_columns: bool = False) -> list[str]:
        """Used to get the grouping categories for colorby or groupby."""
        elem = "var" if self.basis == "var_columns" else "obs"
        gopts = _select_adata_elements_by_nunique(self.adata, elem, 1, 100)
        if with_columns:
            return ["None", "columns", *gopts]
        return ["None", *gopts]

    def _on_basis_change(self) -> None:
        #
        self._update_param("colorby", self.colorby_opts)
        self._update_param("groupby", self.groupby_opts)
        self._update_column_options()
        self._on_colorby_change()
        self._on_groupby_change()

    def _on_table_name_change(self) -> None:
        super()._on_table_name_change()
        self._on_basis_change()

    def _initialize_params(self) -> None:
        self._on_table_name_change()

    def _on_var_column_change(self) -> None:
        """If the basis is var and var_names change we should update as well.

        The dimensions should be updated to reflect the new ``var_names``.
        """
        if self.basis == "var":
            self._update_column_options()

    def _set_cmap(self, df: pd.DataFrame) -> tuple[str, Any]:
        """Set the colormap for the plot.

        This method is used to set the colormap based on the current
        colorby selection and the available colors in the adata.uns.
        """
        if (
            self.colorby == "columns"
            or len(self.column_value) == 0
            or (self.colorby == "None" and self.groupby == "None")
        ):
            return "color", self._get_cmap(None)
        #
        colorid = "group" if self.colorby == "None" else "color"
        colorby = getattr(self, f"{colorid}by")
        groups = sorted(self.param[f"{colorid}by_groups"].objects)
        #
        return colorid, self._get_cmap(
            df[colorid], uns=self.adata.uns, colorby=colorby, categories=groups
        )
        #

    def _handle_histogram_colors(self, df: pd.DataFrame) -> tuple[list[str], str, Any]:
        """Handle the colors for the histogram plot."""
        _, cmap = self._set_cmap(df)
        #
        if self.colorby == "None" or len(self.column_value) == 0:
            unique_colors = ["All"]
            colorby_id = "all"
        elif self.colorby == "columns":
            unique_colors = sorted(self.column_value)
            colorby_id = "columns"
        else:
            unique_colors = sorted(self.colorby_groups)
            colorby_id = self.colorby
        #
        return unique_colors, colorby_id, cmap

    def _get_column_dim(self, bounds: tuple[float, float] | None = None) -> hv.Dimension:
        dim = hv.Dimension("values", label=self._column_name())
        return dim if bounds is None else dim.clone(range=bounds)

    def _histogram_from_df(
        self,
        df: pd.DataFrame,
        c_color: str,
        _step_size: float,
        bounds: tuple[float, float] | None,
    ) -> hv.Area:
        """Generate a histogram from the DataFrame."""
        vdim, pidx = ["Density", 1] if self.kde else ["Frequency", 2]
        color_df = df.loc[df["color"] == c_color, "values"]
        values = color_df.values
        # An inclusive last bin (`epsilon=1`) is only correct for integer
        # count data; float data should bin with `step_size` exactly.
        eps = 1 if np.issubdtype(values.dtype, np.integer) else None
        hist_data = get_histogram(values, _step_size, bounds, epsilon=eps)
        return hv.Area(
            (hist_data[0], hist_data[pidx]),
            kdims=self._get_column_dim(bounds=bounds),
            vdims=hv.Dimension(vdim),
            label=_get_std_title(c_color),
        )

    def _render_histogram_overlay(
        self, df: pd.DataFrame, unique_colors: list[str], colorby_id: str, cmap: Any
    ) -> hv.Overlay:
        #
        c_cycle = hv.Cycle(self._get_colors_from_cmap(cmap, unique_colors))
        #
        _step_size, bounds = get_histogram_parameters(df["values"].values, self.step_size)
        #
        overlays = hv.Overlay(
            [
                self._histogram_from_df(df, c_color, _step_size, bounds)
                for c_color in unique_colors
                # `get_histogram` raises on empty input; a color with no
                # rows left after sampling has nothing to plot.
                if not df.loc[df["color"] == c_color, "values"].empty
            ],
            group=self._column_name(),
            kdims=hv.Dimension("color", label=_get_std_title(colorby_id)),
        )
        #
        return overlays.opts(
            opts.Area(fill_color=c_cycle, line_color=c_cycle, **self.plot_options),
            opts.Overlay(**self.legend_options),
        )

    def _render_histogram(self, df: pd.DataFrame) -> hv.Layout | hv.Overlay:
        #
        unique_colors, colorby_id, cmap = self._handle_histogram_colors(df)
        #
        if self.groupby == "None":
            return self._render_histogram_overlay(df, unique_colors, colorby_id, cmap)
        #
        layouts = []
        cols = len(self.groupby_groups)
        #
        for group in sorted(self.groupby_groups):
            group_id = f"{self.groupby}: {group!s} - "
            group_df = df.loc[df["group"] == group]
            unique_colors = sorted(group_df["color"].unique())
            overlay = self._render_histogram_overlay(group_df, unique_colors, colorby_id, cmap)
            layouts.append(overlay.relabel(group_id))
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)

    def _get_dims(self) -> tuple[list[hv.Dimension], list[hv.Dimension], str]:
        """Get the dims for Violin and Bar plots."""
        kdims: list[hv.Dimension] = []
        #
        if self.groupby != "None":
            group_label = _get_std_title(self.groupby)
            kdims.append(hv.Dimension("group", label=f" {group_label}"))

        #
        if self.colorby != "None":
            kdims.append(hv.Dimension("color", label=_get_std_title(self.colorby)))
        #
        if not kdims:
            kdims.append(hv.Dimension("color", label="Group"))
        #
        return kdims, [self._get_column_dim()], self._column_name()

    def _render_violin(self, df: pd.DataFrame) -> hv.Element:
        #
        kdims, vdims, group = self._get_dims()
        colorid, cmap = self._set_cmap(df)
        #
        violin = hv.Violin(df, kdims=kdims, vdims=vdims, group=group).sort()
        violin_args = {
            "violin_cmap": cmap,
            "violin_color": hv.dim(colorid).str(),
        }
        return violin.opts(opts.Violin(**violin_args, **self.plot_options))

    def _render_bar(self, df: pd.DataFrame) -> hv.Element:
        #
        if self.agg_func not in PlotOptions.BAR_AGGERGATE_OPTIONS:
            invalid_agg_func_error = (
                f"Invalid aggregation function: {self.agg_func}. "
                "Available options are: "
                f"{', '.join(PlotOptions.BAR_AGGERGATE_OPTIONS.keys())}."
            )
            raise ValueError(invalid_agg_func_error)
        agg_func = PlotOptions.BAR_AGGERGATE_OPTIONS.get(self.agg_func)
        #
        kdims, vdims, group = self._get_dims()
        colorid, cmap = self._set_cmap(df)
        bars = (
            hv.Bars(df, kdims=kdims, vdims=vdims, group=group)
            .aggregate(function=agg_func)
            .sort()
        )
        #
        return bars.opts(
            opts.Bars(cmap=cmap, color=hv.dim(colorid).str(), **self.plot_options)
        )

    @abstractmethod
    def _get_data_df(self) -> DataFrame:
        """Get the DataFrame containing the data to be plotted.

        This method should be implemented in subclasses to return the
        appropriate DataFrame based on the current parameters.
        """

    @param.depends("_nrenders", watch=False)
    def render_graph(self) -> hv.Element:
        """Render the graph for the plot type.

        Would need to add an optional depends on ``groupby``
        """
        if len(self.column_value) > 0:
            return getattr(self, f"_render_{self.kind}")(self._get_data_df())
        return getattr(self, f"_render_{self.kind}")(self._empty_plot_df())

    def _validate_column_inputs(self, column: str | list[str] | None) -> None:
        """Validate the column input for the plot."""
        if column is None:
            return
        if not isinstance(column, (str, list)):
            invalid_input_error = (
                f"Invalid column type: {type(column)}, column "
                "should be None, a string, or a list of strings."
            )
            raise TypeError(invalid_input_error)
        column = [column] if isinstance(column, str) else column
        if len(column) > 1 and self.colorby != "columns":
            invalid_input_error = (
                "Passing a list of `columns` with `colorby`!= `columns` "
                "implies rendering multiple plots. When rendering as a "
                "layout all plots rendered together should use `colorby` "
                "as `columns` or `columns` should be a list of strings or "
                "a mapping of plot ids to single columns."
            )
            raise ValueError(invalid_input_error)
        self.column.value = column

    def _render_layout(
        self, column: str | list[str] | dict[str, str] | None, table_name: str | None
    ) -> hv.Element:
        #
        self._validate_column_inputs(column)
        #
        if len(self.table_names) > 1:
            table_label = f" {_get_std_title(table_name)}\n"
            return self.render_graph().relabel(table_label)
        return self.render_graph()

    def render_layout(self) -> hv.Layout:
        """Render a layout with multiple columns or groups."""
        if self.kind == "histogram" and self.groupby != "None":
            cols = len(self.groupby_groups)
        else:
            cols = len(self.columns) if len(self.columns) > 1 else len(self.table_names)
        #
        layouts = []
        for table_name in self.table_names:
            if table_name is not None:
                self.table_name = table_name
                self._on_table_name_change()
            if isinstance(self.columns, list):
                for column in self.columns:
                    layouts.append(self._render_layout(column, table_name))  # noqa: PERF401
            elif isinstance(self.columns, dict):
                for (
                    self.column_id,  # noqa: B020
                    column,
                ) in self.columns.items():
                    layouts.append(self._render_layout(column, table_name))
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


@_docstring.interpd
class MetricsPlot(MetricsPlotBase, HVRenderBase):
    """Class for plotting metrics from a spatialdata table as a HoloViews panel.

    Args:
        %{HVSDataPlotBase:args}s
        column: %{COLUMN}s
        groupby: %{GROUPBY}s
        basis: %{BASIS}s
        var_column: %{VAR_COLUMN}s
        colorby: %{COLORBY}s
        layer: %{LAYER}s
        kind: %{KIND}s
        uselog: %{USELOG}s
        var_type: The type of the variable to plot, either 'obs' or 'var'.
        kind: %{KIND}s
        kde: %{KDE}s
    """

    basis = param.Selector(default="obs", objects=["obs", "var", "var_columns"])

    @property
    def widgets(self) -> pn.Column:
        """Return the widgets for the metrics panel grid."""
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
    def groupby_opts(self) -> list[str]:
        """Available options for the groupby parameter."""
        return self._default_grouping_categories()

    @property
    def colorby_opts(self) -> list[str]:
        """Available options for the colorby parameter."""
        return self._default_grouping_categories(with_columns=True)

    def _on_groupby_change(self) -> None:
        """Update available ``groups`` options for selection."""
        self._sync_group_options("groupby")

    def _on_colorby_change(self) -> None:
        """Update available ``colorby`` options for selection."""
        self._sync_group_options("colorby")
        if self.colorby != "columns" and len(self.column_value) > 1:
            self._update_column_options()

    def _column_name(self) -> str:
        """The label for the column to be plotted."""
        if self.colorby == "columns" and self.column_id is not None:
            return f"{_get_std_title(self.column_id)} "
        if self.colorby != "columns" and len(self.column_value) == 1:
            return f"{_get_std_title(self.column_value[0])} "
        return "Values"

    def _sample_adata(
        self, n_rows: int = PlotOptions.SAMPLING_N_ROWS
    ) -> tuple[Any, dict[str, int]]:
        """Sample the adata object to reduce the number of rows for plotting."""
        sampling_groupby_groups = {}
        #
        if self.groupby != "None":
            sampling_groupby_groups[self.groupby] = self.groupby_groups
        if self.colorby not in ("None", "columns"):
            sampling_groupby_groups[self.colorby] = self.colorby_groups
        #
        groups = list(sampling_groupby_groups.keys())
        sampler = StratifiedSampler(
            self.adata_element().loc[:, groups],
            groups=groups,
            n_rows=n_rows,
            groupby_groups=sampling_groupby_groups,
        )
        inds = sampler.select_indices(as_dict=False)
        #
        adata = self.adata[:, inds] if self.basis == "var_columns" else self.adata[inds, :]
        #
        return adata, sampler.group_sizes

    def _get_data_df(self) -> DataFrame:
        #
        sampling_groups = []
        sampling_groupby_groups = {}
        #
        adata, group_counts = self._sample_adata()
        df = self._get_data(element=self.basis, column=self.column_value, adata=adata)
        if isinstance(df, np.ndarray):
            df = DataFrame(
                df,
                columns=self.column_value,
                index=self.adata_element(adata).index,
            )
        if not isinstance(df, DataFrame):
            internal_return_error = (
                "Expected data to be a DataFrame, got "
                f"{type(df)}. This is an internal error, "
                "please report this issue."
            )
            raise TypeError(internal_return_error)
        #
        if self.groupby != "None":
            df["group"] = self.adata_element(adata).loc[:, self.groupby].astype(str)
            sampling_groups.append("group")
            sampling_groupby_groups["group"] = self.groupby_groups
        else:
            df["group"] = "All"
        #
        if self.colorby == "columns":
            df = df.melt(var_name="color", value_name="values", id_vars="group")
            sampling_groups.append("color")
            sampling_groupby_groups["color"] = self.column_value
        elif self.colorby != "None":
            # could do better if colorby is in obs and column in obs
            df = df.rename(columns={self.column_value[0]: "values"})
            df["color"] = self.adata_element(adata).loc[:, self.colorby].astype(str)
            sampling_groups.append("color")
            sampling_groupby_groups["color"] = self.colorby_groups
        else:
            df = df.rename(columns={self.column_value[0]: "values"})
            df["color"] = "All"
        #
        return zero_padded_dataframe(
            df,
            sampling_groups,
            value_cols="values",
            n_rows=2,
            group_counts=group_counts,
        )


class ScatterPlotBase(HVSDataPlotBase):
    """Base abstract class for plotting scatter plots as a HoloViews panel."""

    __abstract = True

    basis = param.Selector(default=None, objects=[])
    dimensions = param.ListSelector(default=[None, None], doc=PlotDocs.DIMENSIONS)
    x_dimension = param.Selector(default=None, objects=[])
    y_dimension = param.Selector(default=None, objects=[])
    kind = param.Selector(default="scatter", objects=["scatter"])

    def __init__(self, *args: Any, dimensions: Any | None = None, **params: Any) -> None:
        #
        self.colorbys, self.x_dimensions, self.y_dimensions = [[None]] * 3
        i_dims = {
            "x_dimensions": self._parse_dimensions(dimensions, ndim=0),
            "y_dimensions": self._parse_dimensions(dimensions, ndim=1),
            "colorbys": params.pop("colorby", None),
        }
        i_dim_vals = self._init_iterable_params(**i_dims)
        #
        super().__init__(*args, dimensions=i_dim_vals[:2], colorby=i_dim_vals[2], **params)

    @property
    def as_layout(self) -> bool:
        """Determines when plotting should be returned as a layout."""
        return (
            len(self.x_dimensions) > 1 or len(self.colorbys) > 1 or len(self.table_names) > 1
        )

    @property
    def obsm_array_basis_opts(self) -> list[str]:
        """Get the basis for the x dimension based on the selected basis."""
        return [bas for bas in self.adata.obsm if bas.startswith("X_")]

    @property
    @abstractmethod
    def default_basis_opts(self) -> list[str]:
        """The default basis options for the scatter plot."""

    @property
    @abstractmethod
    def colorby_opts(self) -> list[str]:
        """Collect available ``colorby`` options for selection."""

    @property
    def dimensions_opts(self) -> list[Any]:
        """Find the available dimensions options based on the basis."""
        if self.basis == "var":
            return self._update_var_column_options()
        if self.basis == "var_columns":
            return self._update_var_columns_column_options()
        return list(range(self.adata.obsm[self.basis].shape[1]))

    @staticmethod
    def _parse_dimensions(dimensions: Any, ndim: int) -> Any:
        if not isinstance(dimensions, list):
            return None
        if isinstance(dimensions, list) and isinstance(dimensions[0], list):
            return [dim[ndim] for dim in dimensions]
        return dimensions[ndim]

    def _on_x_dimension_change(self) -> None:
        self.dimensions[0] = self.x_dimension

    def _on_y_dimension_change(self) -> None:
        self.dimensions[1] = self.y_dimension

    def _update_dimensions_options(self) -> None:
        """Update ``dimensions`` options based on the selected ``basis``."""
        d_opts = self.dimensions_opts
        self._update_param("dimensions", d_opts)
        #
        self.param.x_dimension.objects = d_opts
        self.param.y_dimension.objects = d_opts
        #
        self.param.update(x_dimension=self.dimensions[0], y_dimension=self.dimensions[1])

    def _on_table_name_change(self) -> None:
        #
        super()._on_table_name_change()
        self._update_param("basis", self.default_basis_opts + self.obsm_array_basis_opts)
        self._on_basis_change()

    def _on_basis_change(self) -> None:
        self._update_param("colorby", self.colorby_opts)
        self._on_colorby_change()
        self.param.update(uselog=False)
        self._update_dimensions_options()

    def _initialize_params(self) -> None:
        self._on_table_name_change()

    def _on_var_column_change(self) -> None:
        """If the basis is var and var_names change we should update as well.

        The dimensions should be updated to reflect the new ``var_names``.
        """
        if self.basis == "var":
            self._update_param("colorby", self.colorby_opts)
            self._on_colorby_change()
            self._update_dimensions_options()

    @abstractmethod
    def _on_colorby_change(self) -> None:
        """Update available ``colorby`` options for selection."""

    @abstractmethod
    def _get_default_basis_data(self) -> Any:
        """Get data method for the default basis options."""

    def _get_colorby_column_data(self, df: DataFrame) -> DataFrame:
        """Add a color column to the DataFrame based on the colorby."""
        el = self.basis if self.basis == "var_columns" else None
        color = self._get_data(element=el, column=self.colorby)
        #
        if isinstance(color, np.ndarray):
            color = Series(color, index=self.adata_element().index, name="color")
        #
        if not isinstance(color, (Series, DataFrame)):
            internal_return_error = (
                "Expected color data to be a Series or DataFrame, got "
                f"{type(color)}. This is an internal error, "
                "please report this issue."
            )
            raise TypeError(internal_return_error)
        #
        df["color"] = color
        #
        if _is_discrete(df["color"], 20):
            df["color"] = df["color"].astype(str)
        #
        if len(self.param.colorby_groups.objects) > 1:
            return df[df["color"].isin(self.colorby_groups)]
        #
        return df

    def _get_data_df(self) -> DataFrame:
        #
        if self.basis in self.default_basis_opts:
            df = self._get_default_basis_data()
        else:
            df = self._get_data(element="obsm", column=self.dimensions, field=self.basis)
        #
        if isinstance(df, np.ndarray):
            df = DataFrame(df, columns=["x", "y"], index=self.adata_element().index)
        else:
            df = df.rename(columns={self.dimensions[0]: "x", self.dimensions[1]: "y"})
        #
        if self.colorby != "None":
            return self._get_colorby_column_data(df)
        return df

    def _kdim(self, axis: str, lims: Any, lbl: str | None = None) -> hv.Dimension:
        """Get the label for the dimension based on the ndim."""
        ndim = 0 if axis == "x" else 1
        if lbl is not None:
            lbl = _get_std_title(f"{lbl} {self.dimensions[ndim]}")
        else:
            lbl = _get_std_title(self.dimensions[ndim])
        return hv.Dimension(axis, label=lbl, range=lims[ndim])

    def _get_dims(self, df: DataFrame) -> tuple[list[hv.Dimension], Any]:
        """Get the dimensions for the scatter plot."""
        if self.basis in self.default_basis_opts:
            lbl = None
        else:
            lbl = self.basis.replace("X_", "").upper()
        lims = self._get_lims(df["x"].values, df["y"].values)
        kdims = [self._kdim("x", lims, lbl), self._kdim("y", lims, lbl)]
        return kdims, lims

    def _clean_plot_options(
        self, plot_opts: dict[str, Any], options_to_remove: list[str] | None = None
    ) -> dict[str, Any]:
        """Clean the plot options for the scatter plot."""
        if options_to_remove is None:
            options_to_remove = [
                "legend_offset",
                "legend_opts",
                "legend_position",
            ]
        for k in options_to_remove:
            plot_opts.pop(k, None)
        return plot_opts

    def _get_cmap_sp(self, df: DataFrame | None = None, *, check_as_dict: bool = False) -> Any:
        #
        if df is None:
            return self._get_cmap(None, option_type="continuous")
        #
        cmap = self._get_cmap(
            df["color"],
            option_type="continuous",
            uns=self.adata.uns,
            colorby=self.colorby,
            categories=self.param.colorby_groups.objects,
        )
        #
        if check_as_dict and not isinstance(cmap, dict):
            cmap = dict(
                zip(
                    self.colorby_groups,
                    self._get_colors_from_cmap(cmap, self.colorby_groups),
                    strict=True,
                )
            )
        return cmap

    def _render_scatter_no_color(self) -> hv.Element:
        """Render a scatter plot without color grouping."""
        df = self._get_data_df()
        kdims, lims = self._get_dims(df)
        _plot_opts = self.plot_options.copy()
        #
        plot = hv.Points(df, kdims=kdims)
        #
        if df.shape[0] > PlotOptions.DATASHADER_THRESHOLD:
            _plot_opts = self._clean_plot_options(_plot_opts)
            plot = rasterize(plot, dynamic=False)
        #
        return plot.opts(cmap=self._get_cmap_sp(), xlim=lims[0], ylim=lims[1], **_plot_opts)

    def _render_scatter_color_large(
        self,
        df: DataFrame,
        kdims: list[hv.Dimension],
        vdims: list[hv.Dimension],
        plot_opts: dict[str, Any],
    ) -> hv.Element:
        """Render a scatter plot with color grouping for large datasets."""
        cmap = self._get_cmap_sp(df, check_as_dict=True)
        #
        plots = {}
        color_key = {}
        colors = sorted(self.colorby_groups)
        #
        for color in colors:
            df1 = df.loc[df["color"] == color]
            plots[color] = hv.Points(df1, kdims)
            color_key[color] = hv.Points([(0, 0)], label=str(color)).opts(
                color=cmap[color], size=0
            )
        #
        if len(plots) > 1:
            dynplot = dynspread(
                datashade(
                    hv.NdOverlay(plots, kdims=["color"]),
                    aggregator=ds.by("color", ds.count()),
                    color_key=cmap,
                    min_alpha=75,
                    dynamic=False,
                ),
                threshold=0.95,
            )
        elif len(plots) == 1:
            dynplot = rasterize(hv.NdOverlay(plots, kdims=["color"]), dynamic=False).opts(
                cmap=[cmap[colors[0]]]
            )
        else:
            internal_error = (
                "Internal error, please report this issue. "
                "No data available for the selected color groups."
            )
            raise ValueError(internal_error)
        #
        plot_opts = self._clean_plot_options(plot_opts, ["colorbar", "colorbar_opts"])
        #
        return dynplot * hv.NdOverlay(color_key, kdims=vdims).opts(**plot_opts)

    def _render_scatter_color(self) -> hv.Element:
        """Render a scatter plot with color grouping."""
        df = self._get_data_df()
        kdims, _ = self._get_dims(df)
        #
        vdims = [hv.Dimension("color", label=_get_std_title(self.colorby))]
        #
        _plot_opts = self.plot_options.copy()
        #
        if df.shape[0] > PlotOptions.DATASHADER_THRESHOLD and not _is_discrete(
            df["color"], 20
        ):
            #
            _plot_opts = self._clean_plot_options(_plot_opts)
            # pylint: disable = no-member
            return rasterize(
                hv.Points(df, kdims, vdims),
                aggregator=ds.mean("color"),
                dynamic=False,
            ).opts(cmap=self._get_cmap_sp(df), **_plot_opts)
        #
        if df.shape[0] > PlotOptions.DATASHADER_THRESHOLD:
            return self._render_scatter_color_large(df, kdims, vdims, _plot_opts)
        #
        if "count" in df.columns:
            size_scaling = _plot_opts.pop("size", 10)
            _plot_opts["size"] = hv.dim("count").norm() * size_scaling
            vdims.append(hv.Dimension("count"))
            _plot_opts.setdefault("alpha", 0.5)
        _plot_opts.update({"color": hv.dim("color"), "cmap": self._get_cmap_sp(df)})
        #
        return hv.Points(df, kdims=kdims, vdims=vdims).opts(**_plot_opts)

    @param.depends("_nrenders", watch=False)
    def render_graph(self) -> hv.Element:
        """Collect the data and render the heatmap when any settings change."""
        if self.colorby == "None":
            return self._render_scatter_no_color()
        return self._render_scatter_color()

    def render_layout(self) -> hv.Layout:
        """Render a layout with multiple columns or groups."""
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
                self._on_table_name_change()
            for colorby in self.colorbys:
                if colorby is not None:
                    self.colorby = colorby
                    self._on_colorby_change()
                for i, dims in enumerate(self.x_dimensions):
                    if dims is not None:
                        self.dimensions = [dims, self.y_dimensions[i]]
                    layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


@_docstring.interpd
class ScatterPlot(ScatterPlotBase, HVRenderBase):
    """Class for plotting scatter plots as a HoloViews panel.

    Args:
        %{HVSDataPlotBase:args}s
    """

    @property
    def widgets(self) -> pn.Column:
        """Return the widgets for the metrics panel grid."""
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
    def default_basis_opts(self) -> list[str]:
        """The default basis options for the scatter plot."""
        return ["var", "var_columns"]

    @property
    def colorby_opts(self) -> list[str]:
        """Collect available ``colorby`` options for selection."""
        if self.basis == "var_columns":
            return ["None", *self.adata.var.columns.tolist()]
        return [
            "None",
            *self.adata.obs.columns.tolist(),
            *self._update_var_column_options(),
        ]

    def _on_colorby_change(self) -> None:
        """Update available ``colorby`` options for selection."""
        self._sync_group_options("colorby", option_type="continuous")

    def _get_default_basis_data(self) -> Any:
        """Get data method for the default basis options."""
        return self._get_data(element=self.basis, column=self.dimensions)
