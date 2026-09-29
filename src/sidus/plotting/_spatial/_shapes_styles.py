"""Shapes plotting styles and style resolution for spatial plotting."""

import warnings
from collections.abc import Callable, Mapping
from dataclasses import InitVar, dataclass, field
from numbers import Real
from types import MappingProxyType
from typing import Any, ClassVar, Literal

import dask.dataframe as dd
import datashader as ds
import mapclassify
import numpy as np
import pandas as pd
from geopandas import GeoDataFrame
from matplotlib.colors import Colormap
from matplotlib.typing import ColorType

from sidus.logging.exceptions import AlphaOrderError, AlphaRangeError, SidusTypeError
from sidus.logging.warnings import WARN, sidus_warning
from sidus.plotting._spatial._base_styles import LegendStyle, SpatialStyleBase
from sidus.shared._constants.plotconst import SpatialPlotDefaults
from sidus.shared._features import Annotation, Cell, SpatialFeature, Spot
from sidus.shared._types import ColorInputType
from sidus.tools._colors import validate_dataframe_cmap
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.query._expr import Predicate, Projection, Where
from sidus.tools.query._query import Query
from sidus.tools.query._utils import walk_filtered
from sidus.tools.spatial import _geom_to_point, _is_point
from sidus.utils._utils import _column_to_category, _get_std_title


def _digitize_and_clamp(values: np.ndarray, bin_edges: list[float]) -> np.ndarray:
    """Look `values` up against `bin_edges`, right-inclusive, clamped to the last class.

    Matches `mapclassify`'s own `find_bin` lookup for values within the classifier's
    fitted range: a value above the highest edge clamps to the top class rather than
    falling outside it. The clamp never alters a fitted value, because every
    classifier's own edges already reach at least the data maximum.
    """
    codes = np.digitize(values, bin_edges, right=True)
    return np.minimum(codes, len(bin_edges) - 1)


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
    scheme: str | None = None
    """
    A `mapclassify` scheme to render as a corresponding choropleth plot.

    Fitting materializes the whole colour column on the driver and classifies it
    single-threaded, so an element's size bounds the fit's cost; `"fisherjenks"` and
    `"naturalbreaks"` scale super-linearly with that size, and `mapclassify`'s sampled
    variants (for example `"fisherjenkssampled"`, `"jenkscaspallsampled"`) are
    available by name for a large element. Each element drawn on one axes fits its
    own classes, and the axes legend shows only the last element drawn. `"naturalbreaks"`
    and `"maxp"` classify through a k-means step that draws on `mapclassify`'s own
    global random state, so repeated fits of the same data can land on different
    classes between runs.
    """
    k: int | None = None
    """
    Number of classes for `scheme`.
    """
    classification_kwds: dict[str, Any] = field(default_factory=dict)
    """
    Classifier-specific keyword arguments forwarded to :func:`mapclassify.classify`

    For example, `pct` for `"percentiles"`.
    """
    scheme_labels: Literal["ranges", "classes"] = "ranges"
    """
    How a `scheme`'d column's legend labels each class.

    `"ranges"`, the default, labels every class with `range_labels`' numeric range
    text, matching what `geopandas` shows by default. `"classes"` labels every class
    with its bare class id instead. Both modes label every class, including one with
    no observations, and change legend text only: category order, codes, and the
    colour any observation receives are identical in both modes.
    """
    cmap: ColorInputType | None = None
    """
    Colormap for coloring shape elements.

    Valid Colormaps:

        - a list of colors
        - a valid color map
        - the name of a valid `matplotlib` colormap
        - a mapping with keys for `column` categories and values specifying the colors
        - a :class:`~pandas.DataFrame` with a color column and a column
            the same name as `column` input for the categories.

    """
    column: InitVar[str | Projection | Predicate | Mapping[str, Any] | list | tuple | None] = (
        field(default=None)
    )
    """
    Optional column name to use for coloring shape elements.
    """
    where: InitVar[str | Predicate | Mapping[str, Any] | list | tuple | None] = field(
        default=None
    )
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
    categories: list[str | int | float] | None = field(default=None, init=False)
    """
    Present categories in the column for coloring shape elements.

    For a plain categorical column, every category with at least one row. For a
    `scheme`'d column, the bin edges (see `bin_edges`) of the classes with at
    least one row. Render-time state: `None` until a renderer resolves this
    style's values.
    """
    bin_edges: list[float] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    """
    Every `scheme` bin edge, in bin order.

    The categories of the classified colour column: one entry per class,
    whether or not the class has an observation. Fitted once by the first
    renderer to resolve this style's values with a `scheme` set; `None`
    otherwise and until then.
    """
    range_labels: list[str] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    """
    The `scheme` classifier's numeric range label for each class, in bin order.

    Each label is `mapclassify`'s own range text for that class with its outer
    bracket character stripped, matching what `geopandas` shows in its scheme
    legend by default. Fitted alongside `bin_edges` and reaches the geopandas
    legend as its `labels` keyword. `None` otherwise and until then.
    """

    def __post_init__(
        self,
        column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None,
    ) -> None:
        if column is not None or where is not None:
            self.query = Query(column=column, where=where)
        self.resolve_column()

    def _get_filter_label(self, where: Where) -> str | None:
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
        return values_str if column is None else f"{column}: {values_str}"

    def plot_title(
        self, elements: list[ShapesElement], samples: list[str] | None = None
    ) -> str | None:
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
            if column is not None:
                column_label = _get_std_title(", ".join(map(str, column)))
                ganno_label += f" -\n color by: {column_label}"
            #
            if where is not None:
                ganno_label += "; filtered on: "
                _labels = [
                    self._get_filter_label(group_set)
                    for group_set in walk_filtered(where, Where)
                ]
                ganno_label += _get_std_title(
                    "; ".join([label for label in _labels if label is not None])
                )
            #
            plot_name.append(ganno_label)
        #
        if not plot_name and samples is not None:
            plot_name.append(f"Sample ID: {samples}")
        #
        return "\n".join(plot_name) if plot_name else None

    def resolve_cmap(
        self, anno: GeoDataFrame | dd.DataFrame, backend: str
    ) -> (
        Colormap
        | Mapping[str | int | float, tuple[int, int, int]]
        | list[tuple[int, int, int]]
    ):
        """Sets up defaults for the colors of all elements.

        Returns the colormap based on the backend and the column type (categorical or
        continuous). By default, uses the 'tab10' colormap for categories and 'viridis'
        for continuous data. The colormap validation accepts a dictionary, a list of colors,
        or a valid colormap name.

        Call :meth:`~.SpatialObjectStyle.resolve_values` on the frame first; this
        method reads the column's dtype and `categories` without retyping them.
        """
        return validate_dataframe_cmap(
            data_df=anno,
            column_name=self.resolved_column,
            cmap=self.cmap,
            plotting_backend=backend,
            present_cats=self.categories,
        )

    def resolve_values(self, data: GeoDataFrame | dd.DataFrame) -> GeoDataFrame | dd.DataFrame:
        """Make the per-render frame's colour column the categorical the backend draws.

        A `scheme` fits `mapclassify.classify` on this style's first call and replaces
        the colour column in place, under its own name, with an ordered categorical
        whose categories are the classifier's bin edges in bin order (`bin_edges`);
        a later call on the same style applies those already-fitted bins without
        refitting. An in-memory `GeoDataFrame` selection classifies directly from the
        fit; a lazy `dd.DataFrame` selection (points) fits on one materialization of
        its non-null colour values and then applies the fitted bins partition-wise.
        Without a `scheme`, an already-discrete colour column is retyped instead to
        the categorical dtype :meth:`~.SpatialObjectStyle.resolve_cmap` reads.

        The fitted facts memoize onto this style, so a renderer that calls this method
        more than once, as a re-`show()` does, fits only on the first call.
        """
        if self.resolved_column is None:
            return data
        #
        if self.scheme is not None:
            return self._resolve_scheme_column(data)
        #
        if self.categorical:
            _column_to_category(data, self.resolved_column, self.categories, as_string=False)
        return data

    def _resolve_scheme_column(
        self, data: GeoDataFrame | dd.DataFrame
    ) -> GeoDataFrame | dd.DataFrame:
        """Classify the colour column in place with this style's `scheme`.

        An in-memory frame takes the class array the fit already produces, with no
        second pass. A lazy frame fits on one materialization of its non-null colour
        values, then looks each partition's values up against the memoized bin
        edges, so only the edges, never the fitted classifier, reach the dask graph.
        """
        if isinstance(data, GeoDataFrame):
            column = data[self.resolved_column]
            codes = (
                self._fit_scheme(column.to_numpy())
                if self.bin_edges is None
                else self._apply_scheme(column.to_numpy())
            )
            data[self.resolved_column] = pd.Categorical.from_codes(
                codes, categories=self.bin_edges, ordered=True
            )
            return data
        #
        if self.bin_edges is None:
            (values,) = dd.compute(data[self.resolved_column])
            self._fit_scheme(values.to_numpy())
        #
        dtype = pd.CategoricalDtype(self.bin_edges, ordered=True)
        data[self.resolved_column] = data[self.resolved_column].map_partitions(
            self._classify_partition, self.bin_edges, meta=(self.resolved_column, dtype)
        )
        return data

    @staticmethod
    def _classify_partition(values: pd.Series, bin_edges: list[float]) -> pd.Series:
        """Classify one dask partition's values against the given bin edges.

        Calls the module-level :func:`~._digitize_and_clamp`, matching
        :meth:`~.SpatialObjectStyle._apply_scheme`'s in-memory lookup. A
        `staticmethod` so a partition task carries only the plain bin edges into
        the dask graph, never the fitted classifier or the rest of this style.
        """
        codes = _digitize_and_clamp(values.to_numpy(), bin_edges)
        return pd.Series(
            pd.Categorical.from_codes(codes, categories=bin_edges, ordered=True),
            index=values.index,
        )

    def _fit_scheme(self, values: np.ndarray) -> np.ndarray:
        """Fit `scheme` on `values` once, memoizing its bin edges and legend facts.

        Zero-inflated or constant data can make `mapclassify` repeat a bin edge; a
        repeated edge's class is always empty, so this keeps only the first
        occurrence of each edge, drops the repeats together with their range
        labels, and remaps the fitted class codes through that same collapse
        rather than re-digitizing `values`.
        """
        classifier_kwds = {"k": self.k, **self.classification_kwds}
        classifier_kwds = {name: v for name, v in classifier_kwds.items() if v is not None}
        classifier = mapclassify.classify(values, self.scheme, **classifier_kwds)
        #
        bin_edges = list(classifier.bins)
        range_labels = [label[1:-1] for label in classifier.get_legend_classes()]
        #
        unique_edges: list[float] = []
        old_to_new: list[int] = []
        kept_labels: list[str] = []
        for edge, label in zip(bin_edges, range_labels, strict=True):
            if not unique_edges or edge != unique_edges[-1]:
                unique_edges.append(edge)
                kept_labels.append(label)
            old_to_new.append(len(unique_edges) - 1)
        #
        counts = np.zeros(len(unique_edges), dtype=int)
        for old_index, count in enumerate(classifier.counts):
            counts[old_to_new[old_index]] += count
        #
        self.bin_edges = unique_edges
        self.range_labels = kept_labels
        self.categories = [
            edge for edge, count in zip(unique_edges, counts, strict=True) if count
        ]
        return np.asarray(old_to_new)[classifier.yb]

    def _apply_scheme(self, values: np.ndarray) -> np.ndarray:
        """Bin `values` against the already-fitted `bin_edges`, without refitting.

        Calls the module-level :func:`~._digitize_and_clamp` for the
        right-inclusive lookup.
        """
        return _digitize_and_clamp(values, self.bin_edges)

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        return {
            "categorical": self.categorical,
            "column": self.resolved_column,
            "color": self.color,
            **self.kwargs,
        }

    def resolve_column(self) -> None:
        """Resolve the column name for coloring shape elements."""
        # parsed initially by style._merge_dicts in style.from_element
        self.resolved_column = self.query.labels[0] if self.query.labels else None


@dataclass(repr=False)
class PointsStyle(SpatialObjectStyle):
    """Style for point display in spatial plots."""

    backend: Literal["geopandas", "datashader", "auto"] = "datashader"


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
        column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None,
        as_datashader: bool = False,  # noqa: RUF033
        as_geopandas: bool = False,  # noqa: RUF033
    ) -> None:
        super().__post_init__(column, where)
        #
        for name, val in [("datashader", as_datashader), ("geopandas", as_geopandas)]:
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

    See the :meth:`geopandas.GeoDataFrame.plot` documentation for details on available
    keyword arguments for shape plotting.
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
    vmin: float | None = None
    """
    Lower bound of the color scale when coloring shapes by a continuous column.

    When `None`, the scale starts at the column's minimum value. Fills and
    their boundary outlines share the same limits.
    """
    vmax: float | None = None
    """
    Upper bound of the color scale when coloring shapes by a continuous column.

    When `None`, the scale ends at the column's maximum value. Fills and
    their boundary outlines share the same limits.
    """

    # pylint: disable=arguments-differ
    def __post_init__(
        self,
        column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None,
        as_datashader: bool,
        as_geopandas: bool,
        legend_kwargs: Mapping[str, Any],
    ) -> None:
        super().__post_init__(column, where, as_datashader, as_geopandas)
        legend_kwds = {"legend": self.legend, **legend_kwargs, **self.legend_kwds}
        kwargs = self.legend_cls.from_inputs(**legend_kwds)
        self.legend_kwds = kwargs.to_legend_kwds()
        self.legend = kwargs.legend
        if self.edgealpha is None:
            self.edgealpha = self.alpha

    def resolve_geometries(self, data: GeoDataFrame) -> GeoDataFrame:
        """Hook for point-like geometry styles to resolve marker sizes.

        Returns the frame unchanged; point-like subclasses return a shallow
        copy carrying resolved geometry instead of mutating `data`.
        """
        return data

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        kwargs = super().to_kwargs()
        legend_kwds = self.legend_kwds
        if self.range_labels is not None:
            labels = (
                self.range_labels
                if self.scheme_labels == "ranges"
                else [str(class_id) for class_id in range(len(self.range_labels))]
            )
            legend_kwds = {**legend_kwds, "labels": labels}
        kwargs.update(
            {
                "alpha": self.alpha,
                "lw": self.lw,
                "legend": self.legend,
                "legend_kwds": legend_kwds,
                "vmin": self.vmin,
                "vmax": self.vmax,
            }
        )
        return kwargs

    def to_edge_kwargs(self, cmap: Colormap | None) -> dict[str, Any]:
        """Update the edge kwargs and dump them to a dictionary for downstream."""
        edge_kwargs = {"alpha": self.edgealpha, "lw": self.lw}
        #
        if self.color is not None:
            edge_kwargs["color"] = self.color
            return edge_kwargs
        #
        edge_kwargs["cmap"] = cmap
        return edge_kwargs


@dataclass(repr=False)
class AnnoGeomsStyle(GeomStyle):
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

    If `None` and a radius column is present, geometries are buffered by the
    scaled radius rather than passing a marker size to geopandas.
    """
    markerscaling: float = 1.0
    """
    Scaling factor for point-like geometry radius or marker size values.
    """
    use_radius: bool = True
    """
    Whether to use the radius column for point-like geometry elements.

    If `True` and a radius column is present, geometries are buffered by the
    scaled radius rather than passing a marker size to geopandas. If `False`,
    the radius column is scaled by the markerscaling factor instead. Setting as
    `False` will plot as points vs polygons, this improves performance but
    the size will not scale with the coordinate system.
    """

    def _set_markersize_from_radius(self, data: GeoDataFrame) -> GeoDataFrame:
        if self.use_radius:
            return data.set_geometry(
                data["geometry"].buffer(data.loc[:, self.RADIUS] * self.markerscaling)
            )
        self.markersize = data.loc[:, self.RADIUS] * self.markerscaling
        return data

    def resolve_geometries(self, data: GeoDataFrame) -> GeoDataFrame:
        """Buffer geometries by scaled radius when no marker size is set."""
        if self.markersize is not None or self.RADIUS not in data.columns:
            return data
        return self._set_markersize_from_radius(data)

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

    If `True` and a radius column is present, geometries are buffered by the
    scaled radius rather than passing a marker size to geopandas. If `False`,
    the radius column is scaled by the markerscaling factor instead. Setting as
    `False` will plot as points vs polygons, this improves performance but
    the size will not scale with the coordinate system.
    """

    def _set_markersize(self, data: GeoDataFrame) -> None:
        """Set the marker size for cell point elements based on the number of points."""
        self.markersize = max(0.5, min(10.0, 100.0 / len(data.index) * self.markerscaling))

    def _resolve_from_size(self, data: GeoDataFrame) -> GeoDataFrame:
        """Resolve large-cell plotting as centroid points with marker sizes."""
        # if > 5000 points plot the centroids
        as_cells = not _is_point(data) and (
            len(data.index) <= SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD
        )
        return data if as_cells else _geom_to_point(data)

    def resolve_geometries(self, data: GeoDataFrame) -> GeoDataFrame:
        """Resolve large-cell plotting as centroid points with marker sizes."""
        data = self._resolve_from_size(data)
        if self.markersize is not None or not _is_point(data):
            return data
        if self.RADIUS not in data.columns:
            self._set_markersize(data)
            return data
        return self._set_markersize_from_radius(data)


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
    alpha: float = 255
    """
    Maximum opacity for shaded data.

    A value up to `1.0` is an opacity fraction and scales onto datashader's
    `0`-`255` range, so `1` is fully opaque and `0.5` is half. A value
    above `1` is a datashader opacity and is cast to an integer. Values
    outside `[0, 255]` raise :class:`~.AlphaRangeError`; a non-numeric
    value raises :class:`~.SidusTypeError`.
    """
    min_alpha: float = 40
    """
    Minimum opacity for shaded data.

    Takes the same dual-unit values as :attr:`~.DatashaderStyle.alpha` and
    must not exceed it once both are on datashader's scale; a larger value
    raises :class:`~.AlphaOrderError`.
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
    valid_agg_functions: ClassVar[set[str]] = {"mean", "sum", "count"}
    MAX_ALPHA: ClassVar[int] = 255
    """
    Fully opaque on datashader's opacity scale, and the top of its domain.
    """

    def __post_init__(self, *args, **kwargs) -> None:
        """Validate 'agg', 'spread', 'dynspread', and opacity settings."""
        super().__post_init__(*args, **kwargs)
        #
        self._validate_agg_function()
        self.spread = self._validate_spread(self.spread, DatashaderSpread, "spread")
        self.dynspread = self._validate_spread(
            self.dynspread, DatashaderDynSpreadStyle, "dynspread"
        )
        #
        self.alpha = self._to_datashader_alpha("alpha", self.alpha)
        self.min_alpha = self._to_datashader_alpha("min_alpha", self.min_alpha)
        #
        if self.min_alpha > self.alpha:
            raise AlphaOrderError(self.min_alpha, self.alpha)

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
        val: float | DatashaderSpread | DatashaderDynSpreadStyle | dict[str, str | int] | None,
        cls: type[DatashaderSpread] | type[DatashaderDynSpreadStyle],
        name: str,
    ) -> DatashaderSpread | DatashaderDynSpreadStyle | None:
        """Coerce a spread input into its style dataclass, raising for other types."""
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

    def _to_datashader_alpha(self, name: str, value: float) -> int:
        """Read one opacity input in the unit its own value implies.

        The unit follows the value, so an `int` and a `float` of the same
        magnitude mean the same opacity. Datashader's raw `1` is unreachable
        as a result; it is indistinguishable from a fully opaque fraction. A
        non-numeric value is rejected before its range is read.
        """
        if not isinstance(value, Real):
            raise SidusTypeError(name, "a number", value)
        if not 0 <= value <= self.MAX_ALPHA:
            raise AlphaRangeError(name, value)
        #
        return int(value * self.MAX_ALPHA) if value <= 1 else int(value)

    def get_agg_func(self, ganno: dd.DataFrame | GeoDataFrame) -> Callable:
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
    min_alpha: float = 125
    """
    Minimum opacity for shaded discrete data.

    Takes the same dual-unit values as :attr:`~.DatashaderStyle.alpha` and
    must not exceed it. The default sits just under half opacity, so an
    `alpha` below `0.5` needs a lower `min_alpha` alongside it.
    """
    cat_type: bool = True
    """
    Whether the data to shade is categorical/discrete.
    """
    valid_agg_functions: ClassVar[set[str]] = {"count"}

    def get_agg_func(self, ganno: dd.DataFrame | GeoDataFrame) -> Callable:
        """Get the discrete aggregation function for datashader."""
        if "agg" in ganno:
            return ganno.get("agg")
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
