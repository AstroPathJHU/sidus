"""Scatter plots of table data."""

from abc import abstractmethod
from typing import Any

import datashader as ds
import holoviews as hv
import numpy as np
import panel as pn
import param
from holoviews.operation.datashader import datashade, dynspread, rasterize
from pandas import DataFrame, Series

from sidus.plotting._hvplots.hv_base import HVRenderBase, HVSDataPlotBase
from sidus.shared._constants.plotconst import PlotOptions, ScatterWidgets
from sidus.shared._docs import PlotDocs, _docstring
from sidus.utils._utils import _get_std_title, _is_discrete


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
        self.dimensions = [self.x_dimension, self.dimensions[1]]

    def _on_y_dimension_change(self) -> None:
        self.dimensions = [self.dimensions[0], self.y_dimension]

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
                f"Expected color data to be a Series or DataFrame, got {type(color)}. This "
                "is an internal error, please report this issue."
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
            df = df.set_axis(["x", "y"], axis=1)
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
            options_to_remove = ["legend_offset", "legend_opts", "legend_position"]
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
            colors = self._get_colors_from_cmap(cmap, self.colorby_groups)
            return dict(zip(self.colorby_groups, colors, strict=True))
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
            dynplot = rasterize(plots[colors[0]], dynamic=False).opts(cmap=[cmap[colors[0]]])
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
                hv.Points(df, kdims, vdims), aggregator=ds.mean("color"), dynamic=False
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
