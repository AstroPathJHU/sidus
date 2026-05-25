"""
Utility functions and classes for spatial plotting.
"""

from collections.abc import Callable

from dataclasses import dataclass
from typing import Any

import datashader as ds
from geopandas import GeoDataFrame
import numpy as np
from matplotlib.typing import ColorType
from pandas import CategoricalDtype

from sidus.plotting._spatial._base_styles import ShapeStyle


@dataclass
class DataShadeSpread:
    """
    Style for spreading shaded data in spatial plots.
    """

    spread: int = 1
    """
    Number of pixels to spread shaded data values.
    """
    spread_shape: str = "circle"
    """
    Shape to use for spreading data values.

    Options include 'circle' and 'square'.
    """
    spread_how: str | None = None
    """
    Method for spreading data values.

    Options include 'eq_hist' for equal histogram bins.
    """
    spread_mask: Any | None = None
    """
    Optional mask to apply when spreading data values,
    to limit spreading to certain areas.
    """


@dataclass
class DataShadeDynSpreadStyle:
    """
    Style for dynamic spreading of shaded data in spatial plots.
    """

    dynspread: float = 0.5
    """
    Threshold for dynamic spreading. Values below this threshold will be spread.
    """
    dynspread_max_px: int = 3
    """
    Maximum number of pixels to spread values when using dynamic spreading.
    """
    dynspread_shape: str = "circle"
    """
    Shape to use for dynamic spreading. Options include 'circle' and 'square'.
    """
    dynspread_how: str | None = None
    """
    Method for determining how to spread values when using dynamic spreading.

    Options include 'eq_hist' for equal histogram bins.
    """


@dataclass
class DataShadeStyle(ShapeStyle):
    """
    Style for data shading in spatial plots.
    """

    how: str = "eq_hist"
    """
    Method for data shading. Options include 'eq_hist' for equal histogram bins.
    """
    alpha: int = 255
    """
    Maximum alpha (opacity) value for shaded data.
    """
    min_alpha: int = 40
    """
    Minimum alpha (opacity) value for shaded data.
    """
    span: tuple[float, float] | None = None
    """
    Span (min, max) for data values to shade. If None, uses data range.
    """
    name: str | None = None
    """
    Name for the shaded data, used in legends.
    """
    color_baseline: ColorType | None = None
    """
    Baseline color for shading, used when data values are at the minimum.
    """
    rescale_discrete_levels: bool = False
    """
    Whether to rescale discrete levels to the alpha range when shading.
    """
    agg: str | Callable | None = None
    """
    Aggregation method for datashader when shading data.

    Options include 'mean', 'sum', 'count', or a custom callable.
    """
    canvas_scaling: float = 128
    """
    Scale factor to dynamically compute the canvas size

    Uses the spatial bounds of the data and this scale
    factor to determine the number of pixels in the x and
    y dimensions of the datashader canvas.
    """

    def __post_init__(self):
        """
        Validate 'agg' setting and set default if needed.
        """
        valid_aggs = {"mean", "sum", "count"}
        #
        if self.agg is not None:
            if isinstance(self.agg, str):
                if self.agg not in valid_aggs:
                    raise ValueError(
                        f"Invalid agg method '{self.agg}'. "
                        f"Valid options are: {valid_aggs} or a callable."
                    )
            elif not callable(self.agg):
                raise ValueError(
                    f"'agg' must be a string or a callable, "
                    f"got {type(self.agg)}."
                )
        #
        if self.alpha < 1.0:
            self.alpha = int(self.alpha * 255)

    def compute_canvas_size(
        self, ganno: GeoDataFrame
    ) -> tuple[int, int, tuple[float, float, float, float]]:
        """
        Dynamically compute the canvas size for Datashader plots.

        Based on the spatial bounds of the data and the scale factor.

        Returns:
            tuple: Plot width, height, and original bounds of the data.
        """
        bounds = ganno.total_bounds  # (minx, miny, maxx, maxy)
        width = int((bounds[2] - bounds[0]))
        height = int((bounds[3] - bounds[1]))
        # limits = np.squeeze(
        #    np.array([spatial_width, spatial_height]) / canvas_scale
        # )
        # bins = (
        #    (np.floor(limits / (canvas_scale / 2)) + 1) * (canvas_scale / 2)
        # ).astype("int32")
        limits = np.ceil(
            np.array([width, height]) / self.canvas_scaling
        ).astype("int32")
        #
        return limits[1].astype("int32"), limits[0].astype("int32"), bounds

    def get_agg_func(
        self, ganno: GeoDataFrame, column: str | None = None
    ) -> Callable:
        """
        Get the aggregation function for datashader based on the 'agg' setting.
        """
        if column:
            return ganno.get("agg", ds.mean(column))
        return ds.count()


@dataclass
class DiscreteDataShadeStyle(DataShadeStyle):
    """
    Style for data shading of discrete data in spatial plots.
    """

    rescale_discrete_levels: bool = True
    """
    Whether to rescale discrete levels to the alpha range.
    """
    color_baseline: ColorType = 0
    """
    Baseline color for shading discrete data.

    Used when data values are at the minimum.
    """
    min_alpha: int = 125
    """
    Minimum alpha (opacity) value for shaded discrete data.
    """

    def get_agg_func(
        self, ganno: GeoDataFrame, column: str | None = None
    ) -> Callable:
        """
        Get the aggregation function for datashader when shading discrete data.
        """
        if not column:
            raise ValueError(
                "Column name must be provided for discrete data shading."
            )
        #
        column_data = ganno[column]
        #
        if not isinstance(column_data.dtype, CategoricalDtype):
            ganno = column_data.astype("category")
        return ganno.get("agg", ds.by(column, ds.count()))
