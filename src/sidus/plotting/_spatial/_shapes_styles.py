"""Shapes plotting styles and style resolution for spatial plotting."""

import warnings
from collections.abc import Callable, Mapping
from dataclasses import InitVar, asdict, dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Literal

import datashader as ds
from geopandas import GeoDataFrame
from matplotlib.colors import Colormap
from matplotlib.typing import ColorType
from pandas import CategoricalDtype

from sidus.logging.warnings import WARN, sidus_warning
from sidus.plotting._spatial._base_styles import LegendStyle, SpatialStyleBase
from sidus.shared._constants.plotconst import SpatialPlotDefaults
from sidus.shared._features import Annotation, Cell, SpatialFeature, Spot
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.query._expr import Predicate, Projection, Where
from sidus.tools.query._query import Query
from sidus.tools.spatial import _geom_to_point, _is_point
from sidus.utils._math import estimate_2d_grid_size
from sidus.utils._spatial import bbox_from_points_model
from sidus.utils._utils import _get_std_title


@dataclass(repr=False)
class SpatialObjectStyle(SpatialStyleBase):
    """Base Style for spatial objects like shapes and points.

    This class can be extended to include common attributes and methods for
    styling spatial objects in plots.
    """

    resolved_column: str | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    backend: Literal["geopandas", "datashader", "auto"] = "auto"
    """
    Backend to use for plotting shapes.

    Options include 'geopandas', 'datashader', and 'auto'.
    """
    categorical: bool | None = None
    """
    Whether to treat shape elements as categorical for coloring.
    """
    cmap: str | Colormap | None = None
    """
    Colormap for coloring shape elements.

    Valid Colormaps:

        - a list of colors
        - a valid color map
        - the name of a valid ``matplotlib`` colormap
        - a mapping with keys for ``column`` categories and values
            specifying the colors
        - a :class:`~pandas.DataFrame` with a color column and a column
            the same name as ``column`` input for the categories.

    """
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = field(
        default=None
    )
    """
    Optional column name to use for coloring shape elements.
    """
    where: str | Predicate | Mapping[str, Any] | list | tuple | None = field(default=None)
    """
    Optional set of where filters to apply to the shape data.

    Keys are column names and values are Query instances defining
    the filter values.
    """
    query: Query = field(default_factory=Query)
    """A Query object representing the resolved column and where filters."""
    color: ColorType | None = None
    """
    Color for shape elements. Used when 'column' is not provided.
    """
    datashader_threshold: int = 5_000
    """
    Threshold for number of geometries to switch to datashader
    """

    def __post_init__(self) -> None:
        if not self.query:
            self.query = Query(column=self.column, where=self.where)
        self.resolve_column()

    def _get_filter_label(self, where: Where) -> str:
        """Get a label for a filter based on its column."""
        column = ", ".join(Query(where=where).get_labels("where")) or None
        sub_values = where.value
        #
        if sub_values is None:
            return column
        #
        if isinstance(sub_values, (list, tuple)):
            values_str = ", ".join(map(str, sub_values))
        else:
            values_str = str(sub_values)
        #
        return f"{column}: {values_str}"

    def plot_title(
        self, elements: list[ShapesElement], samples: list[str] | None = None
    ) -> str:
        """The title for a plot based on the elements being plotted.

        Uses the input values to create a descriptive title based on input
        values.

        Args:
            elements: List of elements being plotted.
            samples: Optional list of sample IDs being plotted.

        Returns:
            A string title for the plot.
        """
        #
        plot_name = []
        #
        for element in elements:
            #
            column = element.query.labels
            where = element.query.map.where
            #
            ganno_label = _get_std_title(element.element_id)
            #
            if column and column is not None:
                column_label = _get_std_title(", ".join(map(str, column)))
                ganno_label += f" -\n color by: {column_label}"
            #
            if where is not None:
                ganno_label += "; filtered on: "
                filter_labels = [
                    self._get_filter_label(group_set)
                    for group_set in where.walk_filtered(Where)
                ]
                ganno_label += _get_std_title("; ".join(filter_labels))
            #
            plot_name.append(ganno_label)
        #
        if not plot_name and samples is not None:
            plot_name.append(f"Sample ID: {samples}")
        #
        return "\n".join(plot_name) if plot_name else None

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        return {
            "categorical": self.categorical,
            "cmap": self.cmap,
            "column": self.resolved_column,
            "color": self.color,
            **self.kwargs,
        }

    def resolve_column(self) -> None:
        """Resolve the column name for coloring shape elements."""
        # parsed initially by style._merge_dicts in style.from_element
        column_filter = self.query.labels
        self.resolved_column = column_filter[0] if column_filter else None


@dataclass(repr=False)
class PointsStyle(SpatialObjectStyle):
    """Style for point display in spatial plots."""

    backend: str = "datashader"


@dataclass(repr=False)
class DiscreteGeomLegend(LegendStyle):
    """Style for legends of discrete geometry elements in spatial plots.

    Note that the geopandas legend can be in the kwargs as legend_kds,
    but these are the default values for the legend style.

    e.g. `self._geom_kwargs["legend_kwds"] = legend_kwargs`
    """

    ncols: int = 1
    """Number of columns in the legend."""
    loc: str = "center left"
    """Location of the legend on the plot."""
    bbox_to_anchor: tuple[float, float] = (1, 0.5)
    """Bounding box anchor for the legend."""
    framealpha: float = 0.9
    """Alpha value for the legend frame."""
    fancybox: bool = True
    """Whether to use a fancy box for the legend."""
    markerscale: float = 0.6
    """Scale factor for legend markers."""
    fontsize: str | float = "xx-small"
    """Font size for legend text."""


@dataclass(repr=False)
class ContinuousGeomLegend(LegendStyle):
    """Style for legends of continuous geometry elements in spatial plots."""

    fraction: float = 0.1
    """Fraction of the colorbar to use for the legend."""
    shrink: float = 0.6
    """Shrink factor for the colorbar."""


@dataclass(repr=False)
class ShapeStyle(SpatialObjectStyle):
    """Style for shape display in spatial plots."""

    TAG: ClassVar[type] = SpatialFeature

    as_datashader: InitVar[bool] = False
    """
    Deprecated use `backend` instead.
    """
    as_geopandas: InitVar[bool] = False
    """
    Deprecated use `backend` instead.
    """

    def __post_init__(
        self,
        as_datashader: bool = False,  # noqa: RUF033
        as_geopandas: bool = False,  # noqa: RUF033
    ) -> None:
        #
        super().__post_init__()
        #
        for name, val in [
            ("datashader", as_datashader),
            ("geopandas", as_geopandas),
        ]:
            if val:
                with sidus_warning():
                    warnings.warn(
                        WARN.DEPRECATION % (f"as_{name}", "backend"),
                        DeprecationWarning,
                        stacklevel=2,
                    )
                self.backend = name


@dataclass(repr=False)
class GeomStyle(ShapeStyle):
    """Style for shape display in spatial plots.

    See the :meth:`geopandas.GeoDataFrame.plot` documentation for
    details on available keyword arguments for shape plotting.
    """

    alpha: float = 0.75
    """
    Alpha (transparency) for shape elements.
    """
    lw: float = 1.0
    """
    Line width for shape elements.
    """
    edgecolor: ColorType = None
    """
    Edge color for cell point elements.
    """
    edgealpha: float = 0.7
    """
    Alpha (transparency) for edges of cell polygon elements.
    """
    scheme: str | None = None
    """
    Optional scheme for coloring shape elements.

    Used when a 'color' column is not present.
    """
    legend: bool = False
    """
    Whether to include a legend for the shape elements.

    only works with geopandas.
    """
    legend_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional arguments passed to :meth:`~matplotlib.axes.Axes.legend`.

    These are the arguments passed to the legend kwargs argument.
    """
    legend_kwds: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for legend display related to shapes.

    These are the arguments passed to the legend_kwds argument
    inside the shapes_kwargs argument which is how geopandas receives
    legend kwargs.
    """
    legend_cls: type[ContinuousGeomLegend] | type[DiscreteGeomLegend] = ContinuousGeomLegend
    """
    class for legend styling when using geopandas plotting.
    """

    # pylint: disable=arguments-differ
    def __post_init__(
        self,
        as_datashader: bool,
        as_geopandas: bool,
        legend_kwargs: Mapping[str, Any],
    ) -> None:
        super().__post_init__(as_datashader, as_geopandas)
        legend_kwds = {**legend_kwargs, **self.legend_kwds}
        #
        self.legend_kwds = (
            asdict(self.legend_cls(**legend_kwargs)) if self.legend else legend_kwds
        )
        #
        if self.edgealpha is None:
            self.edgealpha = self.alpha

    def set_markersize(self) -> None:
        """Hook for point-like geometry styles to resolve marker sizes."""

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        kwargs = super().to_kwargs()
        kwargs.update(
            {
                "alpha": self.alpha,
                "lw": self.lw,
                "scheme": self.scheme,
                "legend_kwds": self.legend_kwds,
            }
        )
        return kwargs


@dataclass(repr=False)
class AnnoGeomsStyle(ShapeStyle):
    """Style for annotation display in spatial plots.

    See the :meth:`geopandas.GeoDataFrame.plot` documentation for
    details on available keyword arguments for shape plotting.
    """

    TAG: ClassVar[type] = Annotation

    alpha: float = 0.15
    """
    Alpha (transparency) for annotation polygon elements.
    """
    lw: float = 1.25
    """
    Line width for annotation polygon elements.
    """
    edgealpha: float = 0.75
    """
    Alpha (transparency) for edges of annotation polygon elements.
    """


@dataclass(repr=False)
class CellsPolygonGeomStyle(GeomStyle):
    """Style for cell polygon display in spatial plots."""

    TAG: ClassVar[SpatialFeature] = Cell

    alpha: float = 0.25
    """
    Alpha (transparency) for cell polygon elements.
    """
    lw: float = 0.45
    """
    Line width for cell polygon elements.
    """
    edgealpha: float = 0.7
    """
    Alpha (transparency) for edges of cell polygon elements.
    """


@dataclass(repr=False)
class PointsGeomStyle(GeomStyle):
    """Shared style for point-like geometry display in spatial plots."""

    RADIUS: ClassVar[str] = "radius"
    TAG: ClassVar[str] = "points"

    lw: float = 0.25
    """
    Line width for point-like geometry elements.
    """
    markersize: float | None = None
    """
    Marker size for point-like geometry elements.

    If ``None`` and a radius column is present, geometries are buffered by the
    scaled radius rather than passing a marker size to geopandas.
    """
    markerscaling: float = 1.0
    """
    Scaling factor for point-like geometry radius or marker size values.
    """
    use_radius: bool = True
    """
    Whether to use the radius column for point-like geometry elements.

    If ``True`` and a radius column is present, geometries are buffered by the
    scaled radius rather than passing a marker size to geopandas. If ``False``,
    the radius column is scaled by the markerscaling factor instead. Setting as
    ``False`` will plot as points vs polygons, this improves performance but
    the size will not scale with the coordinate system.
    """

    def _set_markersize_from_radius(self) -> None:
        if self.use_radius:
            self.data["geometry"] = self.data["geometry"].buffer(
                self.data.loc[:, "radius"] * self.markerscaling
            )
        else:
            self.markersize = self.data.loc[:, "radius"] * self.markerscaling

    def set_markersize(self) -> None:
        """Buffer geometries by scaled radius when no marker size is set."""
        if self.markersize is not None:
            return
        #
        if "radius" in self.data.columns:
            self._set_markersize_from_radius()

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        kwargs = super().to_kwargs()
        kwargs.update({"edgecolor": self.edgecolor, "markersize": self.markersize})
        return kwargs


@dataclass(repr=False)
class CellsPointsGeomStyle(PointsGeomStyle):
    """Style for cell point display in spatial plots."""

    TAG: ClassVar[type] = Cell

    edgecolor: ColorType = "none"
    """
    Edge color for cell point elements.
    """
    use_radius: bool = False
    """
    Whether to use the radius column for cell point elements.

    If ``True`` and a radius column is present, geometries are buffered by the
    scaled radius rather than passing a marker size to geopandas. If ``False``,
    the radius column is scaled by the markerscaling factor instead. Setting as
    ``False`` will plot as points vs polygons, this improves performance but
    the size will not scale with the coordinate system.
    """

    def set_markersize(self) -> None:
        """Resolve large-cell plotting as centroid points with marker sizes.

        Cell collections at or below the cell-as-points threshold are left as
        their original geometries. Larger non-point collections are converted
        to centroid points before using an explicit marker size, radius-scaled
        marker sizes, or a bounded count-based fallback size.
        """
        # if > 5000 points plot the centroids
        is_point = _is_point(self.data)
        #
        if not is_point and (
            len(self.data.index) <= SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD
        ):
            return
        #
        if not is_point:
            self.data = _geom_to_point(self.data)
        #
        if self.markersize is not None:
            return
        #
        if "radius" in self.data.columns:
            self._set_markersize_from_radius()
        else:
            # otherwise, set based on number of geometries
            # 5 * markerscaling
            self.markersize = max(
                0.5,
                min(10.0, 100.0 / len(self.data.index) * self.markerscaling),
            )


@dataclass(repr=False)
class SpotsGeomStyle(PointsGeomStyle):
    """Style for spot geometry display in spatial plots.

    Inherits from :class:`.PointsGeomStyle` and adds additional styling
    options specific to spot geometries.
    """

    TAG: ClassVar[type] = Spot

    edgecolor: ColorType = "none"
    """
    Edge color for spot elements.
    """
    markerscaling: float = 1.25
    """
    Scaling factor for marker size of spot elements.
    """


DEFAULT_GEOM_STYLES = {}


@dataclass
class DatashaderSpread:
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
class DatashaderDynSpreadStyle:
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
class DatashaderStyle(ShapeStyle):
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
    canvas_scaling_method: str = "power"
    """
    Method to use for estimating grid size.

    Options include 'constant', 'power', 'log', 'sqrt'.
    """
    resolution: float = 1.0
    """
    Base resolution for estimating grid size for datashader.
    """
    canvas_exponent: float = 0.1
    """
    Exponent to use for the 'power' method when estimating grid size.
    """
    max_points: int = 500
    """
    Maximum number of points per bin when estimating grid size.
    """
    maintain_aspect: bool = True
    """
    Whether to maintain aspect ratio of bins when estimating grid size.
    """
    color_key: str | None = None
    """
    Optional key to use for coloring shaded data when 'column' is provided.
    """
    spread: int | DatashaderSpread | dict[str, str | int] | None = None
    dynspread: float | DatashaderDynSpreadStyle | dict[str, str | int] | None = None
    """
    Optional styles for spreading shaded data values to improve visibility.
    """
    cat_type: bool = False
    """
    Whether the data to shade is categorical/discrete.
    """
    valid_agg_functions: ClassVar[set[str]] = {"mean", "sum", "count"}

    def __post_init__(self, *args, **kwargs) -> None:
        """Validate 'agg', 'spread', and 'dynspread' settings."""
        super().__post_init__(*args, **kwargs)
        #
        self._validate_agg_function()
        self.spread = self._validate_spread(self.spread, DatashaderSpread, "spread")
        self.dynspread = self._validate_spread(
            self.dynspread, DatashaderDynSpreadStyle, "dynspread"
        )
        #
        if self.alpha < 1.0:
            self.alpha = int(self.alpha * 255)

    def _validate_agg_function(self) -> None:
        """Validate the 'agg' parameter to ensure it's valid."""
        if self.agg is None or callable(self.agg):
            return
        if not isinstance(self.agg, str):
            agg_error_msg = f"'agg' must be a string or a callable, got {type(self.agg)}."
            raise TypeError(agg_error_msg)
        if self.agg not in self.valid_agg_functions:
            agg_error_msg = (
                f"Invalid agg method '{self.agg}'. Valid options are: "
                f"{self.valid_agg_functions} or a callable."
            )
            raise ValueError(agg_error_msg)

    def _validate_spread(
        self,
        val: float | DatashaderSpread | dict[str, str | int] | None,
        cls: type[DatashaderSpread],
        name: str,
    ) -> None:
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
        self, bounds: tuple[float, float, float, float] | None = None
    ) -> tuple[tuple[int, int], tuple[float, float, float, float]]:
        """Dynamically compute the canvas size for Datashader plots.

        Based on the spatial bounds of the data and the scale factor.

        Args:
            bounds: Optional ``(xmin, ymin, xmax, ymax)`` total bounds. When ``None`` the
                bounds are taken from the data. The bounds are passed during repr pretty
                to avoid computing the bounds during print.

        Returns:
            tuple of plot width and height and the bounds as ``(xmin, xmax, ymin, ymax)``.
        """
        if isinstance(self.data, GeoDataFrame):
            if bounds is None:
                bounds = self.data.total_bounds
            n_points = len(self.data.index)
        else:
            if bounds is None:
                bbox = bbox_from_points_model(self.data)
                bounds = (bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
            partition_sizes = self.data.map_partitions(len).compute()
            n_points = partition_sizes.sum()

        return estimate_2d_grid_size(
            n_points=n_points,
            total_bounds=bounds,
            method=self.canvas_scaling_method,
            resolution=self.resolution,
            exponent=self.canvas_exponent,
            max_count=self.max_points,
            maintain_aspect=self.maintain_aspect,
        ), (bounds[0], bounds[2], bounds[1], bounds[3])

    def get_agg_func(self, ganno: GeoDataFrame) -> Callable:
        """Get the continuous aggregation function for datashader."""
        if "agg" in ganno:
            return ganno.get("agg")
        #
        if self.agg is None and self.resolved_column is None:
            return ds.count()
        #
        if self.agg is None:
            return ds.mean(self.resolved_column)
        #
        if callable(self.agg):
            return (
                self.agg(self.resolved_column)
                if self.resolved_column is not None
                else self.agg()
            )
        #
        if self.agg == "count":
            return ds.count()
        #
        if self.resolved_column is None:
            missing_column_error_msg = (
                f"agg='{self.agg}' requires a column for datashader "
                "aggregation, but no column was provided."
            )
            raise ValueError(missing_column_error_msg)
        #
        if self.agg == "mean":
            return ds.mean(self.resolved_column)
        if self.agg == "sum":
            return ds.sum(self.resolved_column)
        #
        agg_function_error_msg = f"Unsupported validated agg method {self.agg!r}."
        raise RuntimeError(agg_function_error_msg)

    def to_kwargs(self) -> dict[str, Any]:
        """Convert the DatashaderStyle to a dictionary of keyword arguments."""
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
class DiscreteDatashaderStyle(DatashaderStyle):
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

    def get_agg_func(self, ganno: GeoDataFrame) -> Callable:
        """Get the discrete aggregation function for datashader."""
        if "agg" in ganno:
            return ganno.get("agg")
        #
        column_data = ganno[self.resolved_column]
        #
        if not isinstance(column_data.dtype, CategoricalDtype):
            ganno[self.resolved_column] = column_data.astype("category")
        #
        if self.agg is None:
            return ds.by(self.resolved_column, ds.count())
        #
        if callable(self.agg):
            out = self.agg(self.resolved_column)
            if out is None:
                agg_return_error_msg = (
                    "Custom agg callable must return a "
                    "datashader reduction, but it returned None."
                )
                raise ValueError(agg_return_error_msg)
            return out
        #
        if self.agg == "count":
            return ds.by(self.resolved_column, ds.count())
        #
        agg_function_error_msg = (
            f"Unsupported validated agg method {self.agg!r} for discrete data."
        )
        raise RuntimeError(agg_function_error_msg)
