"""Utility functions and classes for spatial plotting."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import datashader as ds
import numpy as np
from geopandas import GeoDataFrame
from matplotlib.typing import ColorType
from pandas import CategoricalDtype

from sidus.plotting._spatial._base_styles import ShapeStyle


@dataclass
class DataShadeSpread:
    """Style for spreading shaded data in spatial plots."""

    px: int = 1
    """
    Number of pixels to spread shaded data values.
    """
    shape: str = "circle"
    """
    Shape to use for spreading data values.

    Options include 'circle' and 'square'.
    """
    how: str | None = None
    """
    Method for spreading data values.

    Options include 'eq_hist' for equal histogram bins.
    """
    mask: Any | None = None
    """
    Optional mask to apply when spreading data values,
    to limit spreading to certain areas.
    """


@dataclass
class DataShadeDynSpreadStyle:
    """Style for dynamic spreading of shaded data in spatial plots."""

    threshold: float = 0.5
    """
    Threshold for dynamic spreading. Values below this threshold will be spread.
    """
    max_px: int = 3
    """
    Maximum number of pixels to spread values when using dynamic spreading.
    """
    shape: str = "circle"
    """
    Shape to use for dynamic spreading. Options include 'circle' and 'square'.
    """
    how: str | None = None
    """
    Method for determining how to spread values when using dynamic spreading.

    Options include 'eq_hist' for equal histogram bins.
    """


@dataclass(repr=False)
class DataShadeStyle(ShapeStyle):
    """Style for data shading in spatial plots."""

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
    color_key: str | None = None
    """
    Optional key to use for coloring shaded data when 'column' is provided.
    """
    spread: int | DataShadeSpread | dict[str, str | int] | None = None
    dynspread: float | DataShadeDynSpreadStyle | dict[str, str | int] | None = (
        None
    )
    """
    Optional styles for spreading shaded data values to improve visibility.
    """
    cat_type: bool = False
    """
    Whether the data to shade is categorical/discrete.
    """
    valid_agg_functions: ClassVar[set[str]] = {"mean", "sum", "count"}

    def __post_init__(self, *args, **kwargs):
        """Validate 'agg', 'spread', and 'dynspread' settings."""
        super().__post_init__(*args, **kwargs)
        #
        self._validate_agg_function()
        self.spread = self._validate_spread(
            self.spread, DataShadeSpread, "spread"
        )
        self.dynspread = self._validate_spread(
            self.dynspread, DataShadeDynSpreadStyle, "dynspread"
        )
        #
        if self.alpha < 1.0:
            self.alpha = int(self.alpha * 255)

    def _validate_agg_function(self):
        """Validate the 'agg' parameter to ensure it's valid."""
        if self.agg is None or callable(self.agg):
            return
        if not isinstance(self.agg, str):
            agg_error_msg = (
                f"'agg' must be a string or a callable, got {type(self.agg)}."
            )
            raise TypeError(agg_error_msg)
        if self.agg not in self.valid_agg_functions:
            agg_error_msg = (
                f"Invalid agg method '{self.agg}'. Valid options are: "
                f"{self.valid_agg_functions} or a callable."
            )
            raise ValueError(agg_error_msg)

    def _validate_spread(self, val, cls, name):
        if val is None or isinstance(val, cls):
            return val
        if isinstance(val, (int, float)):
            return cls(val)
        if isinstance(val, Mapping):
            return cls(**val)
        spread_error_msg = (
            f"'{name}' must be an int, float, {cls.__name__} "
            f"instance, or a dict, got {type(val)}."
        )
        raise ValueError(spread_error_msg)

    def compute_canvas_size(
        self, ganno: GeoDataFrame
    ) -> tuple[int, int, tuple[float, float, float, float]]:
        """Dynamically compute the canvas size for Datashader plots.

        Based on the spatial bounds of the data and the scale factor.

        Returns:
            tuple: Plot width, height, and original bounds of the data.
        """
        bounds = ganno.total_bounds  # (minx, miny, maxx, maxy)
        width = int(bounds[2] - bounds[0])
        height = int(bounds[3] - bounds[1])
        limits = np.ceil(
            np.array([width, height]) / self.canvas_scaling
        ).astype("int32")
        #
        return limits[1].astype("int32"), limits[0].astype("int32"), bounds

    def get_agg_func(
        self, ganno: GeoDataFrame, column: str | None = None
    ) -> Callable:
        """Get the continuous aggregation function for datashader."""
        if "agg" in ganno:
            return ganno.get("agg")
        #
        if self.agg is None and column is None:
            return ds.count()
        #
        if self.agg is None:
            return ds.mean(column)
        #
        if callable(self.agg):
            return self.agg(column) if column is not None else self.agg()
        #
        if self.agg == "count":
            return ds.count()
        #
        if column is None:
            missing_column_error_msg = (
                f"agg='{self.agg}' requires a column for datashader "
                "aggregation, but no column was provided."
            )
            raise ValueError(missing_column_error_msg)
        #
        if self.agg == "mean":
            return ds.mean(column)
        if self.agg == "sum":
            return ds.sum(column)
        #
        agg_function_error_msg = (
            f"Unsupported validated agg method {self.agg!r}."
        )
        raise RuntimeError(agg_function_error_msg)

    def to_kwargs(self) -> dict[str, Any]:
        """Convert the DataShadeStyle to a dictionary of keyword arguments."""
        return {
            "how": self.how,
            "alpha": self.alpha,
            "min_alpha": self.min_alpha,
            "span": self.span,
            "name": self.name,
            "color_baseline": self.color_baseline,
            "rescale_discrete_levels": self.rescale_discrete_levels,
            "color_key": self.color_key,
            "cmap": self.cmap,
        }


@dataclass(repr=False)
class DiscreteDataShadeStyle(DataShadeStyle):
    """Style for data shading of discrete data in spatial plots."""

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
    cat_type: bool = True
    """
    Whether the data to shade is categorical/discrete.
    """
    valid_agg_functions: ClassVar[set[str]] = {"count"}

    def get_agg_func(
        self, ganno: GeoDataFrame, column: str | None = None
    ) -> Callable:
        """Get the discrete aggregation function for datashader."""
        if "agg" in ganno:
            return ganno.get("agg")
        #
        column_data = ganno[column]
        #
        if not isinstance(column_data.dtype, CategoricalDtype):
            ganno[column] = column_data.astype("category")
        #
        if self.agg is None:
            return ds.by(column, ds.count())
        #
        if callable(self.agg):
            out = self.agg(column)
            if out is None:
                agg_return_error_msg = (
                    "Custom agg callable must return a datashader reduction, "
                    "but it returned None."
                )
                raise ValueError(agg_return_error_msg)
            return out
        #
        if self.agg == "count":
            return ds.by(column, ds.count())
        #
        agg_function_error_msg = (
            f"Unsupported validated agg method {self.agg!r} for discrete data."
        )
        raise RuntimeError(agg_function_error_msg)
