"""plot some metrics"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import holoviews as hv
from holoviews import opts
import numpy as np
import pandas as pd

from .vizbase import MetricsVizBase

hv.extension("bokeh", width=400)


def get_hist(
    d: np.ndarray,
    _step_size: float = 0.05,
    bounds: tuple = None,
) -> tuple:
    """
    Calculate histogram data based on the input data.

    Args:
        d: Input data for which the histogram is calculated.
        _step_size: Step size for the histogram bins. Default is 0.05.
        min_bound: Minimum boundary for the histogram range. Default is None.
        max_bound: Maximum boundary for the histogram range. Default is None.

    Returns:
        tuple: A tuple containing midpoints of bins, normalized density values,
        and raw counts.
    """
    if bounds is None:
        bounds = (np.min(d), np.max(d))
    limits = np.array([bounds[0], bounds[1]])
    bins = np.floor((limits[1] - limits[0] + 1) / _step_size).astype("int32")
    counts, edges = np.histogram(d, bins=bins, range=limits, density=False)
    ediff = abs(edges[1] - edges[0]) / 2
    new_edges = edges[:-1] + ediff
    return new_edges, counts / counts.sum(), counts


class HistPlot(MetricsVizBase):
    """
    Class for generating histogram plots with support for grouping & coloring.

    This class provides methods for collecting data, building layouts, and
    displaying histograms using Holoviews. The histograms can be grouped and
    colored based on the provided handlers.
    """

    def __init__(
        self,
        *args,
        step_size: float = 0.05,
        bounds=None,
        log: bool = False,
        kind: str = "density",
        epsilon: float = 0,
        include_negative: bool = False,
        col: int = None,
        layout_kwargs: Mapping[str, Any] = MappingProxyType({}),
        area_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._hist_args = [step_size, bounds]
        self._log = log
        self._kind = kind
        self._epsilon = epsilon
        self._include_negative = include_negative
        self._layout_kwargs = self._set_layout_kwargs(layout_kwargs, col)
        self._area_kwargs = self._set_area_kwargs(area_kwargs)

    def _set_layout_kwargs(self, layout_kwargs, col):
        layout_kwargs = dict(layout_kwargs)
        layout_kwargs.setdefault("shared_axes", False)
        if col:
            self._col = col
        elif len(self.dhandler.groupby[1]) > 1:
            self._col = len(self.dhandler.groupby[1])
        else:
            self._col = len(self.dhandler.column)
        return layout_kwargs

    def _set_area_kwargs(self, area_kwargs):
        area_kwargs = dict(area_kwargs)
        area_kwargs.setdefault("alpha", 0.5)
        area_kwargs.setdefault("width", 600)
        area_kwargs.setdefault("height", 300)
        return area_kwargs

    def _collect_data(self):
        """
        Collect and prepare histogram data for plotting.

        Iterates over the specified columns, groups, and colors to calculate
        histograms and compile the results into a single DataFrame.

        Returns:
            pandas.DataFrame: A DataFrame containing histogram data,
            including midpoints, density, counts, and labels for columns,
            groups, and colors.
        """
        hist_data = []

        for col in self.dhandler.column:
            for group in self.dhandler.groupby[1]:
                for color in self.dhandler.colorby[1]:
                    data = self.dhandler.subset_data_on_column(
                        col, group, color
                    )
                    if self._log:
                        data = np.log(data + self._epsilon)
                    hist = get_hist(data, *self._hist_args)
                    df = pd.DataFrame(
                        np.stack(hist, axis=1),
                        columns=["midpoints", "density", "counts"],
                    )
                    df["label"] = str(col)
                    df["group"] = str(group) if group else "All"
                    df["color"] = str(color) if color else "All"
                    hist_data.append(df)

        return pd.concat(hist_data)

    def _build_layout(self, df: pd.DataFrame):
        """
        Build a Holoviews layout for the histogram plots.

        Constructs a layout of overlays for each column and group combination,
        where each overlay represents the data colored by the specified
        categories.

        Parameters:
            df: The DataFrame containing histogram data.

        Returns:
            holoviews `Layout`: A layout object containing the
            histogram plots.
        """
        layout = []
        _base_color_label = "" if len(self.dhandler.colorby[1]) == 1 else "All"
        _base_group_label = "" if len(self.dhandler.groupby[1]) == 1 else "All"
        #
        for column in self.dhandler.column:
            for group in set(self.dhandler.groupby[1]):
                #
                group_id = str(group) if group else "All"
                idx = (df["label"] == column) & (df["group"] == group_id)
                df_s1 = df.loc[idx]
                #
                overlays = []
                #
                for color in self.dhandler.colorby[1]:
                    #
                    color_id = str(color) if color else "All"
                    df_s2 = df_s1.loc[df_s1["color"] == color_id]
                    #
                    dims = {
                        "kdims": ("midpoints", column),
                        "vdims": self._kind,
                        "group": column.replace("_", " ").title(),
                    }
                    #
                    _label = (
                        _base_color_label
                        if color_id == "All"
                        else f"{color_id}"
                    )
                    overlays.append(hv.Area(df_s2, label=_label, **dims))
                #
                _label = (
                    _base_group_label if group_id == "All" else f"{group_id} - "
                )
                layout.append(hv.Overlay(overlays, label=_label))

        return hv.Layout(layout)

    def show(self):
        """
        Generate and display the histogram layout.

        This method collects the histogram data, builds the layout, and applies
        visualization options before returning the layout for display.

        Returns:
            holoviews `Layout`: The final layout of histogram plots.
        """
        df = self._collect_data()
        layout = self._build_layout(df)
        layout.opts(opts.Area(**self._area_kwargs))
        layout.opts(**self._layout_kwargs).cols(self._col)
        return layout
