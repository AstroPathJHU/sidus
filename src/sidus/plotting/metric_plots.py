"""plot some metrics"""

from dataclasses import dataclass
from typing import Union, Optional

from anndata import AnnData
import holoviews as hv
from holoviews import opts
import numpy as np
import pandas as pd
import panel as pn
import param
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from spatialdata import SpatialData

from ..tools._math import get_histogram, get_histogram_parameters
from ..tools.sdata_utils import get_obs_types

hv.extension("bokeh")


@dataclass
class PlotOptions:
    """
    dataclass for the PCA Heatmap defaults
    """

    OVERLAY = {"width": 800, "height": 600}

    BASE_OPTIONS = {"cmap": "Category10", "framewise": True}

    HISTOGRAM = BASE_OPTIONS.copy()
    HISTOGRAM.update({"alpha": 0.5})
    VIOLIN = BASE_OPTIONS.copy()
    VIOLIN.update({"violin_fill_alpha": 0.5, "inner": None})
    BAR = BASE_OPTIONS.copy()
    BAR.update({"alpha": 0.5})


class MetricsPlot(param.Parameterized):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
    """

    sample = param.ClassSelector(class_=SpatialData, doc="SpatialData object")
    table_name = param.ObjectSelector(default=None, objects=[])
    column = param.ObjectSelector(default=None, objects=[])
    colorby = param.ObjectSelector(default=None, objects=[])
    groupby = param.ObjectSelector(default=None, objects=[])
    kind = param.ObjectSelector(
        default="histogram", objects=["histogram", "violin", "bar"]
    )
    kde = param.ObjectSelector(default=True, objects=[True, False])

    def __init__(self, sample: SpatialData, plot_options=None, **params):
        if not sample.tables:
            raise ValueError(
                "SpatialData object must contain at least one table."
            )
        super().__init__(sample=sample, **params)
        self.update_plot_options(plot_options)
        self.update_sample(sample)

    @property
    def adata(self) -> AnnData:
        """Returns the AnnData object for the currently selected table."""
        return self.__adata

    @adata.setter
    def adata(self, value: list[str]):
        adata = self.sample[self.table_name]
        if value is None:
            self.__adata = adata
        else:
            self.__adata = adata[adata.obs[value[0]] == value[1]]

    def update_plot_options(self, plot_options):
        """
        Update the plot options based on the plot `kind`
        """
        self.plot_options = getattr(PlotOptions, self.kind.upper()).copy()
        if plot_options:
            self.plot_options.update(plot_options)
        self.cmap = self.plot_options.pop("cmap")

    def update_sample(self, new_sample: SpatialData):
        """
        Dynamically update the SpatialData object and refresh table options.
        """
        self.sample = new_sample
        self.param.table_name.objects = list(new_sample.tables.keys())
        if (
            not self.table_name
            or self.table_name not in self.param.table_name.objects
        ):
            self.table_name = self.param.table_name.objects[0]
        self.adata = None
        self.update_column_options()

    def update_column_options(self):
        """Update available columns for selection."""
        obs_cols_numeric = []
        obs_cols_cat = []
        obs_cols_numeric, obs_cols_cat = get_obs_types(self.adata)
        #
        var_names = list(self.adata.var_names)
        self.param.column.objects = obs_cols_numeric + var_names
        self.param.colorby.objects = ["None"] + obs_cols_cat
        self.param.groupby.objects = ["None"] + obs_cols_cat
        #
        if not self.column or self.column not in self.param.column.objects:
            self.column = self.param.column.objects[0]
        if not self.colorby or self.colorby not in self.param.colorby.objects:
            self.colorby = self.param.colorby.objects[0]
        if not self.groupby or self.groupby not in self.param.groupby.objects:
            self.groupby = self.param.groupby.objects[0]

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        self.adata = None
        self.update_column_options()

    def _get_column_data(self):
        if self.column in self.adata.obs.columns:
            return self.adata.obs.loc[:, self.column]
        if self.column in self.adata.var_names:
            x = self.adata[:, self.column].X
            if isspmatrix_coo(x):
                x = csr_matrix(x)  # COO not subscriptable
            if issparse(x):
                x.eliminate_zeros()
                x = x.todense()
            return np.ravel(x)
        raise ValueError(f"{self.column} is not a valid column name")

    def _get_data_df(self):
        #
        df = pd.DataFrame(
            {"value": self._get_column_data()}, index=self.adata.obs.index
        )
        #
        if self.colorby != "None" and self.colorby in self.adata.obs:
            df["color"] = self.adata.obs.loc[:, self.colorby].astype(str)
        else:
            df["color"] = "All"
        #
        if self.groupby != "None" and self.groupby in self.adata.obs:
            df["group"] = self.adata.obs.loc[:, self.groupby].astype(str)
        else:
            df["group"] = "All"
        return df

    def _render_histogram_overlay(self, df):
        #
        unique_colors = df["color"].unique()
        _step_size, bounds = get_histogram_parameters(df["value"].values)
        kdim = hv.Dimension("Values", range=bounds)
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
                    kdims=kdim,
                    vdims=vdim,
                    label=color,
                )
            )
        overlay = hv.Overlay(overlays, kdims=self.colorby, group=self.column)
        return overlay.opts(
            opts.Area(color=hv.Cycle(self.cmap), **self.plot_options),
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

    def _get_kdim(self):
        kdims = []
        if self.groupby != "None":
            kdims.append(hv.Dimension("group", label=self.groupby))
        if self.colorby != "None":
            kdims.append(hv.Dimension("color", label=self.colorby))
        return kdims

    def _render_violin(self, df):
        #
        violin = hv.Violin(
            df,
            kdims=self._get_kdim(),
            vdims=hv.Dimension("value", label=self.column),
            group=self.column,
        ).sort()
        #
        return violin.opts(
            opts.Violin(
                violin_color=hv.dim("color").str(),
                violin_cmap=self.cmap,
                **self.plot_options,
            ),
        )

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
                kdims=self._get_kdim(),
                vdims=hv.Dimension("value", label=self.column),
                group=self.column,
            )
            .aggregate(function=agg_func)
            .sort()
        )
        #
        return bars.opts(
            opts.Bars(
                cmap=self.cmap,
                **self.plot_options,
            ),
        )

    @param.depends("table_name", "column", "colorby")
    def render_graph(self):
        """
        Render the graph for the plot type.
        """
        df = self._get_data_df()
        return getattr(self, f"_render_{self.kind}")(df)


class MetricsLayout(MetricsPlot):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
    """

    def __init__(self, *args, columns, **params):
        super().__init__(*args, **params)
        self.columns = columns

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        if self.groupby != "None":
            cols = len(self.adata.obs[self.groupby].unique())
        else:
            cols = len(self.columns)
        #
        layouts = []
        for column in self.columns:
            self.column = column
            layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


def metrics_plot(
    sample: SpatialData,
    table_name: str = None,
    column: Union[str, list[str]] = None,
    colorby: Optional[str] = None,
    groupby: Optional[str] = None,
    kind: Optional[str] = "histogram",
    kde: Optional[bool] = True,
    **kwargs,
):
    """
    Creates a visualization of a table in SpatialData.

    Parameters:
        sample: The SpatialData object containing tables.
        table_name: The table from the SpatialData object to use.
        column: A column or list of columns to plot from obs or a var_name.
            Each column will be rendered on its own plot.
        groupby: Separate plots for this group.
        kind: The kind of plot to make, options are 'histogram', 'bar', and
            'violin'. More may be added.
        kde: When plotting a histogram, whether or not to plot the density or
            frequency of observations.
        **kwargs: Custom Holoviews options for the plot kind.

    Returns:
        A Panel layout with widgets and the interactive plot or if rendering
        multiple plots a holoview layout.
    """
    if isinstance(column, list) or (
        kind == "histogram" and groupby is not None
    ):
        columns = [column] if isinstance(column, str) else column
        return MetricsLayout(
            sample=sample,
            table_name=table_name,
            columns=columns,
            groupby=groupby,
            colorby=colorby,
            kind=kind,
            kde=kde,
            plot_options=kwargs,
        ).render_layout()

    _plot = MetricsPlot(
        sample=sample,
        table_name=table_name,
        column=column,
        colorby=colorby,
        groupby=groupby,
        kind=kind,
        kde=kde,
        plot_options=kwargs,
    )
    #
    if kind == "histogram":
        visible_widgets = ["table_name", "column", "colorby", "kde"]
    else:
        visible_widgets = ["table_name", "column", "colorby", "groupby"]
    widgets = pn.WidgetBox(
        pn.Param(
            _plot,
            name="Plot Settings",
            parameters=visible_widgets,
        )
    )
    return pn.Row(hv.DynamicMap(_plot.render_graph), widgets)
