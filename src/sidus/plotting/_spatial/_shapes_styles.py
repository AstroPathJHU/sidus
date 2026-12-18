"""Shapes plotting styles and style resolution for spatial plotting."""

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from numbers import Real
from types import MappingProxyType
from typing import Any, ClassVar, Literal

import dask.dataframe as dd
import datashader as ds
import mapclassify
import numpy as np
import pandas as pd
from dask import is_dask_collection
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
from sidus.tools._query._expr import Predicate, Projection, Where
from sidus.tools._query._query import Query
from sidus.tools._query._utils import walk_filtered
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.spatial import _is_point, _polygons_to_points
from sidus.utils._utils import _column_to_category, _get_std_title, _safe_compute


def _digitize_and_clamp(values: np.ndarray, bin_edges: list[float]) -> np.ndarray:
    """Look ``values`` up against ``bin_edges``, right-inclusive, clamped to the last class.

    Matches ``mapclassify``'s own ``find_bin`` lookup for values within the classifier's
    fitted range: a value above the highest edge clamps to the top class. The clamp
    never alters a fitted value, because every classifier's own edges already reach at
    least the data maximum.
    """
    codes = np.digitize(values, bin_edges, right=True)
    return np.minimum(codes, len(bin_edges) - 1)


@dataclass(repr=False)
class SpatialObjectStyle(SpatialStyleBase):
    """Base style for shape and point elements.

    Holds the options shared by the shapes and points backends, including the ``column``
    and ``where`` selection that resolves to a color column, the ``backend`` choice, an
    optional ``scheme`` classification of a numeric color column, and the colormap.
    Backend-specific options live on :class:`~.GeomStyle` and :class:`~.DatashaderStyle`.
    """

    resolved_column: str | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    """
    The color column name resolved from ``column``; ``None`` without one.
    """
    backend: Literal["geopandas", "datashader", "auto"] = "auto"
    """
    Backend that draws the element, one of ``"geopandas"``, ``"datashader"``, or ``"auto"``.

    ``"auto"`` draws a shapes element with datashader from
    :attr:`~.SpatialObjectStyle.datashader_threshold` rows and with geopandas below it.
    Datashader draws each shape at its centroid. Points draw with datashader under
    ``"datashader"`` or ``"auto"``, and ``"geopandas"`` raises for them; to draw points with
    geopandas, pass them as a shapes element. A key the drawing backend does not take
    raises, so set ``backend`` when passing a key one backend takes, such as ``lw`` or
    ``how``.
    """
    categorical: bool | None = None
    """
    Whether the color column is colored by category.

    ``None`` infers it from the column, which is categorical when its dtype is categorical
    or string, or when it holds fewer than 50 distinct values. ``True`` gives each category
    its own color, and ``False`` maps the values onto a continuous colormap. A ``scheme``
    makes the column categorical, and ``False`` beside it warns.
    """
    scheme: str | None = None
    """
    A ``mapclassify`` classifier name that colors a numeric column as a choropleth.

    The classes color the column on either backend. On a large element prefer a sampled
    variant, such as ``"fisherjenkssampled"``; ``"fisherjenks"`` and ``"naturalbreaks"``
    slow sharply as the element grows. Repeated fits of the same data can land on
    different classes under ``"naturalbreaks"`` and ``"maxp"``. Each element on one axes
    gets its own classes, and the legend shows those of the last element drawn. A column
    that is not numeric raises.
    """
    k: int | None = None
    """
    Number of classes for ``scheme``; ``None`` uses the classifier's own default.
    """
    classification_kwds: dict[str, Any] = field(default_factory=dict)
    """
    Classifier-specific keyword arguments forwarded to ``mapclassify.classify``.

    For example, ``pct`` for ``"percentiles"``.
    """
    scheme_labels: Literal["ranges", "classes"] = "ranges"
    """
    Legend text for each class of a ``scheme``'d column; geopandas backend only.

    ``"ranges"`` shows each class's numeric range, as geopandas does by default;
    ``"classes"`` shows the class id.
    """
    cmap: ColorInputType | None = None
    """
    Colormap for the color column.

    Takes a matplotlib or colorcet colormap name, a :class:`~matplotlib.colors.Colormap`,
    a list of colors, a mapping of each category of ``column`` to its color, or a
    :class:`~pandas.DataFrame` with a ``color`` column and a column named like ``column``
    that holds the categories. A mapping or a frame needs a ``column`` and a color for
    each category present. ``None`` uses ``"tab10"`` for a categorical column and
    ``"viridis"`` for a continuous one. On datashader, a set
    :attr:`~.DatashaderStyle.color_key` colors a categorical column in its place.
    """
    column: InitVar[str | Projection | Predicate | Mapping[str, Any] | list | tuple | None] = (
        field(default=None)
    )
    """
    Column whose values color the element.

    Takes a field name, a mapping that locates the field (for example by ``table_key`` or
    ``layer_name``), a list of those forms, or a column expression such as :func:`~.col`.
    Fields resolve against the element and the table annotating it, and the first column
    colors the element. A set :attr:`~.SpatialObjectStyle.color` takes precedence over
    it. With neither, annotation shapes are colored by their layer name.
    """
    where: InitVar[str | Predicate | Mapping[str, Any] | list | tuple | None] = field(
        default=None
    )
    """
    Filter selecting the rows of the element that are drawn.

    Takes a field name, a mapping of fields to the values they must match, a mapping keyed
    by ``and``, ``or``, or ``not`` that combines its contents, a list of those forms (a row
    is kept when any item matches), or a predicate such as :func:`~.where` or
    :func:`~.and_`. ``None`` draws every row.
    """
    query: Query = field(
        default_factory=Query, metadata={SpatialPlotDefaults.INTERNAL_FIELD_KEY: True}
    )
    """A Query object representing the resolved column and where filters."""
    color: ColorType | None = None
    """
    One color for every geometry of the element, in any matplotlib color form.

    A set ``color`` takes precedence over :attr:`~.SpatialObjectStyle.column`. Geopandas
    draws the color; datashader, which draws no single color, shades the element by count
    through ``cmap``.
    """
    datashader_threshold: int = 5_000
    """
    Row count from which ``backend="auto"`` draws a shapes element with datashader.

    An element with fewer rows draws with geopandas. Points draw with datashader at any
    row count.
    """
    zorder: float = SpatialPlotDefaults.SHAPES_ZORDER
    """
    Paint order of the element; a higher value paints over a lower one.

    Shapes paint at ``0.5`` by default on either backend, over images and label images,
    and points at ``0.75``, over shapes. A geopandas outline shares its fill's ``zorder``
    and paints over the fill. Keep it below ``1`` to stay under the axes' own artists,
    such as spines and legends.
    """
    categories: list[str | int | float] | None = field(default=None, init=False)
    """
    Present categories in the column for coloring shape elements.

    For a categorical column, every category with at least one row. For a
    ``scheme``'d column, the bin edges of the classes with at least one row.
    ``None`` until the elements are drawn.
    """
    bin_edges: list[float] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    """
    Every ``scheme`` bin edge, in bin order.

    One per class, whether or not the class has a row. ``None`` until the elements
    are drawn.
    """
    range_labels: list[str] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    """
    The numeric range label of each ``scheme`` class, in bin order.

    Each label is ``mapclassify``'s range text with its outer bracket stripped, as
    geopandas shows by default. ``None`` until the elements are drawn.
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
        """Build a plot title from the elements' ids, color columns, and filters.

        Args:
            elements: Elements being plotted.
            samples: Sample ids shown when no element contributes a title.

        Returns:
            The title, or ``None`` when nothing contributes one.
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
            if column:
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
        """Return the backend colormap for the resolved color column."""
        return validate_dataframe_cmap(
            data_df=anno,
            column_name=self.resolved_column,
            cmap=self.cmap,
            plotting_backend=backend,
            present_cats=self.categories,
        )

    def _fit_scheme(self, values: np.ndarray) -> None:
        """Fit ``scheme`` on ``values``, memoizing its bin edges, labels, and categories.

        Zero-inflated or constant data can make ``mapclassify`` repeat a bin edge, whose
        class is always empty; repeats collapse into the first occurrence of that edge,
        leaving ``categories`` with the classes holding an observation.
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

    @staticmethod
    def _classify_series(values: pd.Series, bin_edges: list[float]) -> pd.Series:
        """Classify one in-memory series against the fitted bin edges.

        Static, so a partition task carries only the plain bin edges into the dask graph.
        """
        codes = _digitize_and_clamp(values.to_numpy(), bin_edges)
        return pd.Series(
            pd.Categorical.from_codes(codes, categories=bin_edges, ordered=True),
            index=values.index,
        )

    def resolve_values(self, data: GeoDataFrame | dd.DataFrame) -> GeoDataFrame | dd.DataFrame:
        """Make the color column the categorical the backend draws.

        Runs per render; the ``scheme`` classes are fitted on the first call and reused.
        """
        if self.resolved_column is None:
            return data
        #
        if self.scheme is None:
            if self.categorical:
                _column_to_category(
                    data, self.resolved_column, self.categories, as_string=False
                )
            return data
        #
        if self.bin_edges is None:
            self._fit_scheme(_safe_compute(data[self.resolved_column]).to_numpy())
        #
        if is_dask_collection(data[self.resolved_column]):
            dtype = pd.CategoricalDtype(self.bin_edges, ordered=True)
            classified = data[self.resolved_column].map_partitions(
                self._classify_series, self.bin_edges, meta=(self.resolved_column, dtype)
            )
        else:
            classified = self._classify_series(data[self.resolved_column], self.bin_edges)
        data[self.resolved_column] = classified
        return data

    def to_kwargs(self) -> dict[str, Any]:
        """Return the keys the style does not declare, for the drawing backend."""
        return {**self.kwargs}

    def resolve_column(self) -> None:
        """Resolve the color column name from ``query``."""
        # parsed initially by style._merge_dicts in style.from_element
        self.resolved_column = self.query.labels[0] if self.query.labels else None


@dataclass(repr=False)
class PointsStyle(SpatialObjectStyle):
    """Style for point elements, drawn with datashader by default."""

    backend: Literal["datashader", "auto"] = "datashader"
    """
    Backend to use for plotting points.

    Points draw with datashader under either option. ``"geopandas"`` raises; to draw
    points with geopandas, pass them as a shapes element.
    """
    zorder: float = SpatialPlotDefaults.POINTS_ZORDER
    """
    Paint order of the points; see :attr:`~.SpatialObjectStyle.zorder`.

    Points paint at ``0.75`` by default, over images, label images, and shapes.
    """


@dataclass(repr=False)
class DiscreteGeomLegend(LegendStyle):
    """Legend defaults for a categorical column when plotting with geopandas."""

    APPLIES_WHEN: ClassVar[str] = "geopandas backend, categorical column"

    ncols: int = 1
    """
    Number of legend columns.
    """
    loc: str = "center left"
    """
    Legend location on the axes.
    """
    bbox_to_anchor: tuple[float, float] = (1, 0.5)
    """
    Anchor point of the legend box in axes coordinates.
    """
    framealpha: float = 0.9
    """
    Opacity of the legend frame.
    """
    fancybox: bool = True
    """
    Whether the legend frame has rounded corners.
    """
    markerscale: float = 0.6
    """
    Legend marker size relative to the plotted markers.
    """
    fontsize: str | float = "xx-small"
    """
    Legend text size.
    """


@dataclass(repr=False)
class ContinuousGeomLegend(LegendStyle):
    """Colorbar defaults for a continuous column when plotting with geopandas."""

    APPLIES_WHEN: ClassVar[str] = "geopandas backend, continuous column"

    fraction: float = 0.1
    """
    Fraction of the axes the colorbar occupies.
    """
    shrink: float = 0.6
    """
    Colorbar length relative to the axes.
    """


@dataclass(repr=False)
class ShapeStyle(SpatialObjectStyle):
    """Style for shape elements, shared by the geopandas and datashader backends."""

    TAG: ClassVar[type] = SpatialFeature

    as_datashader: InitVar[bool] = field(
        default=False, metadata={SpatialPlotDefaults.INTERNAL_FIELD_KEY: True}
    )
    """
    Deprecated; use ``backend="datashader"``.
    """
    as_geopandas: InitVar[bool] = field(
        default=False, metadata={SpatialPlotDefaults.INTERNAL_FIELD_KEY: True}
    )
    """
    Deprecated; use ``backend="geopandas"``.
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
    """Style for shape elements drawn by the geopandas backend.

    See :meth:`~geopandas.GeoDataFrame.plot` for the keyword arguments the backend
    accepts through ``kwargs``.
    """

    APPLIES_WHEN: ClassVar[str] = "geopandas backend"

    alpha: float = 0.75
    """
    Fill opacity for shape elements.

    Takes a value from ``0``, transparent, to ``1``, opaque; matplotlib raises on a value
    outside that range. A set value replaces the defaults of the cell and annotation
    styles. An ``alpha`` set on the shapes layer reaches every element the layer draws,
    those added later with :meth:`~.SpatialPlot.add_shapes` included. The datashader
    backend reads the same value on its own scale; see its :attr:`~.DatashaderStyle.alpha`.
    """
    lw: float = 1.0
    """
    Line width, in points, of polygon outlines and of point-marker edges.
    """
    edgecolor: ColorType | None = None
    """
    Edge color for shape elements, drawn at the fill opacity ``alpha``.

    Takes any matplotlib color; ``"none"`` draws no edge. ``None`` draws polygon outlines
    colored like their fill at :attr:`~.GeomStyle.edgealpha`.
    """
    edgealpha: float | None = 0.7
    """
    Opacity, from ``0`` to ``1``, of the polygon outlines drawn while ``edgecolor`` is unset.

    ``None`` follows :attr:`~.GeomStyle.alpha`.
    """
    legend: bool = False
    """
    Whether to draw a legend for the color column; geopandas backend only.

    A categorical column gets a legend and a continuous one a colorbar. Datashader draws
    no legend, and a legend request on an element it draws passes without an error.
    ``legend`` in the plot's ``legend_kwargs`` sets it too.
    """
    legend_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Options for the legend or colorbar; geopandas backend only.

    Takes ``legend``, the keys of :class:`~.DiscreteGeomLegend` for a categorical column
    or of :class:`~.ContinuousGeomLegend` for a continuous one, and any keyword of
    matplotlib's :meth:`~matplotlib.axes.Axes.legend` or
    :meth:`~matplotlib.figure.Figure.colorbar` to match. The plot's ``legend_kwargs`` reach
    it too.
    """
    legend_kwds: dict[str, Any] = field(
        default_factory=dict, metadata={SpatialPlotDefaults.INTERNAL_FIELD_KEY: True}
    )
    """
    Keyword arguments passed in the ``geopandas`` form as ``legend_kwds``.
    """
    legend_cls: type[ContinuousGeomLegend] | type[DiscreteGeomLegend] = field(
        default=ContinuousGeomLegend, metadata={SpatialPlotDefaults.INTERNAL_FIELD_KEY: True}
    )
    """
    Legend style for geopandas plotting, derived from the categorical label.
    """
    vmin: float | None = None
    """
    Lower bound of the color scale for a continuous column; ``None`` uses its minimum.
    """
    vmax: float | None = None
    """
    Upper bound of the color scale for a continuous column; ``None`` uses its maximum.
    """

    def __post_init__(
        self,
        column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None,
        as_datashader: bool = False,  # noqa: RUF033
        as_geopandas: bool = False,  # noqa: RUF033
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),  # noqa: RUF033
    ) -> None:
        super().__post_init__(column, where, as_datashader, as_geopandas)
        legend_kwds = {"legend": self.legend, **legend_kwargs, **self.legend_kwds}
        kwargs = self.legend_cls.from_inputs(**legend_kwds)
        self.legend_kwds = kwargs.to_legend_kwds()
        self.legend = kwargs.legend
        if self.edgealpha is None:
            self.edgealpha = self.alpha

    def resolve_geometries(self, data: GeoDataFrame) -> GeoDataFrame:
        """Return the frame to draw.

        This base returns ``data`` unchanged; point-like subclasses return a shallow
        copy carrying resolved geometry and marker sizes.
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
                "categorical": self.categorical,
                "column": self.resolved_column,
                "color": self.color,
                "alpha": self.alpha,
                "lw": self.lw,
                "legend": self.legend,
                "legend_kwds": legend_kwds,
                "vmin": self.vmin,
                "vmax": self.vmax,
                "zorder": self.zorder,
            }
        )
        if self.edgecolor is not None:
            kwargs["edgecolor"] = self.edgecolor
        return kwargs

    def to_edge_kwargs(self, cmap: Colormap | None) -> dict[str, Any]:
        """Keyword arguments for drawing outlines."""
        edge_kwargs = {"alpha": self.edgealpha, "lw": self.lw, "zorder": self.zorder}
        #
        if self.color is not None:
            edge_kwargs["color"] = self.color
            return edge_kwargs
        #
        edge_kwargs["cmap"] = cmap
        return edge_kwargs


@dataclass(repr=False)
class AnnoGeomsStyle(GeomStyle):
    """Geopandas style for annotation polygons, with annotation defaults."""

    TAG: ClassVar[type] = Annotation
    APPLIES_WHEN: ClassVar[str] = "geopandas backend, annotation shapes"

    alpha: float = 0.15
    """
    Fill opacity for annotation polygons; see :attr:`~.GeomStyle.alpha`.
    """
    lw: float = 1.25
    """
    Outline width for annotation polygons; see :attr:`~.GeomStyle.lw`.
    """
    edgealpha: float | None = 0.75
    """
    Outline opacity for annotation polygons; see :attr:`~.GeomStyle.edgealpha`.
    """


@dataclass(repr=False)
class CellsPolygonGeomStyle(GeomStyle):
    """Geopandas style for cell polygons, with cell defaults."""

    TAG: ClassVar[type] = Cell
    APPLIES_WHEN: ClassVar[str] = "geopandas backend, cell polygons"

    alpha: float = 0.25
    """
    Fill opacity for cell polygons; see :attr:`~.GeomStyle.alpha`.
    """
    lw: float = 0.45
    """
    Outline width for cell polygons; see :attr:`~.GeomStyle.lw`.
    """
    edgealpha: float | None = 0.7
    """
    Outline opacity for cell polygons; see :attr:`~.GeomStyle.edgealpha`.
    """


@dataclass(repr=False)
class PointsGeomStyle(GeomStyle):
    """Geopandas style shared by point-like geometries.

    Markers are sized from a radius column when the element has one and no
    ``markersize`` is set; ``use_radius`` chooses how that size is drawn.
    """

    RADIUS: ClassVar[str] = "radius"
    """
    Name of the radius column.
    """
    TAG: ClassVar[str] = "points"
    APPLIES_WHEN: ClassVar[str] = "geopandas backend, point geometries"

    lw: float = 0.25
    """
    Outline width for point-like geometries; see :attr:`~.GeomStyle.lw`.
    """
    markersize: float | None = None
    """
    Marker area, in points squared, for point geometries.

    ``None`` sizes markers from the radius column, scaled by
    :attr:`~.PointsGeomStyle.markerscaling`, when the element has one. Cells draw at their
    centroids when the element holds point geometries or more than
    :attr:`~.SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD` cells; with no radius column,
    ``None`` sizes those markers from the cell count as ``100 / n_cells`` times
    ``markerscaling``, kept within ``[0.5, 10]``.
    """
    markerscaling: float = 1.0
    """
    Multiplier on the radius column, and on the cell-count marker size of cells as points.
    """
    use_radius: bool = True
    """
    Whether a point with a radius draws as a circle of its scaled radius.

    ``True`` buffers each point into a polygon that scales with the coordinate system;
    ``False`` draws a marker sized from the scaled radius, which is faster and keeps its
    size on screen. Applies while :attr:`~.PointsGeomStyle.markersize` is ``None`` and the
    element has a radius column.
    """

    def _set_markersize_from_radius(self, data: GeoDataFrame) -> GeoDataFrame:
        """Buffer geometries by the scaled radius, or size markers from it."""
        if self.use_radius:
            return data.set_geometry(
                data["geometry"].buffer(data.loc[:, self.RADIUS] * self.markerscaling)
            )
        self.markersize = data.loc[:, self.RADIUS] * self.markerscaling
        return data

    def resolve_geometries(self, data: GeoDataFrame) -> GeoDataFrame:
        """Size markers from the radius column when no marker size is set."""
        if self.markersize is not None or self.RADIUS not in data.columns:
            return data
        return self._set_markersize_from_radius(data)

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        kwargs = super().to_kwargs()
        kwargs.update({"markersize": self.markersize})
        return kwargs


@dataclass(repr=False)
class CellsPointsGeomStyle(PointsGeomStyle):
    """Geopandas style for cells drawn as points, with cell defaults.

    Cells draw as their centroids when the element holds point geometries or more than
    :attr:`~.SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD` cells.
    """

    TAG: ClassVar[type] = Cell
    APPLIES_WHEN: ClassVar[str] = "geopandas backend, cells drawn as points"

    edgecolor: ColorType | None = "none"
    """
    Marker outline color for cell points, none by default; see :attr:`~.GeomStyle.edgecolor`.
    """
    use_radius: bool = False
    """
    Whether to buffer cell points by their radius; see :attr:`~.PointsGeomStyle.use_radius`.
    """

    def _set_markersize(self, data: GeoDataFrame) -> None:
        """Size markers as ``100 / n_cells * markerscaling``, clamped to ``[0.5, 10]``."""
        self.markersize = max(0.5, min(10.0, 100.0 / len(data.index) * self.markerscaling))

    def _resolve_from_size(self, data: GeoDataFrame) -> GeoDataFrame:
        """Draw a cell set above the centroid threshold as its centroid points."""
        # if > 5000 points plot the centroids
        as_cells = not _is_point(data) and (
            len(data.index) <= SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD
        )
        return data if as_cells else _polygons_to_points(data)

    def resolve_geometries(self, data: GeoDataFrame) -> GeoDataFrame:
        """Resolve cell geometries and marker sizes.

        Large cell sets draw as centroids; centroid markers size from the radius
        column when present and from the cell count otherwise.
        """
        data = self._resolve_from_size(data)
        if self.markersize is not None or not _is_point(data):
            return data
        if self.RADIUS not in data.columns:
            self._set_markersize(data)
            return data
        return self._set_markersize_from_radius(data)


@dataclass(repr=False)
class SpotsGeomStyle(PointsGeomStyle):
    """Geopandas style for spots, with spot defaults for the point-like options."""

    TAG: ClassVar[type] = Spot
    APPLIES_WHEN: ClassVar[str] = "geopandas backend, spots"

    edgecolor: ColorType | None = "none"
    """Marker outline color for spots; see :attr:`~.GeomStyle.edgecolor`."""
    markerscaling: float = 1.25
    """
    Radius multiplier for spots; see :attr:`~.PointsGeomStyle.markerscaling`.
    """


@dataclass
class DatashaderSpread:
    """Options for :func:`~datashader.transfer_functions.spread`."""

    px: int = 1
    """Pixels to spread on every side."""
    shape: Literal["circle", "square"] = "circle"
    """Footprint of the spread."""
    how: str | None = None
    """
    Compositing operator combining spread pixels, such as ``"over"`` or ``"add"``.
    """
    mask: np.ndarray | None = None
    """
    Square, odd-sized boolean array used as the footprint in place of ``px`` and ``shape``.
    """


@dataclass
class DatashaderDynSpreadStyle:
    """Options for :func:`~datashader.transfer_functions.dynspread`."""

    threshold: float = 0.5
    """Tuning value in ``[0, 1]``; higher values spread more."""
    max_px: int = 3
    """Maximum pixels to spread on every side."""
    shape: Literal["circle", "square"] = "circle"
    """Footprint of the spread."""
    how: str | None = None
    """
    Compositing operator combining spread pixels, such as ``"over"`` or ``"add"``.
    """


@dataclass(repr=False)
class DatashaderStyle(ShapeStyle):
    """Style for shape and point elements plotted with datashader.

    Each shape is aggregated at its centroid onto a canvas sized from the element. Shading
    options follow :func:`~datashader.transfer_functions.shade`, which also takes
    the keys passed through ``kwargs``; ``legend`` and ``legend_kwargs`` are dropped, as
    datashader draws no legend.
    """

    APPLIES_WHEN: ClassVar[str] = "datashader backend"

    how: str = "eq_hist"
    """
    Scaling from pixel values to colors, or to opacity for a categorical column.

    ``"eq_hist"`` equalizes the histogram of the values, and ``"cbrt"``, ``"log"``, and
    ``"linear"`` apply that function. A callable takes the array of pixel values and a
    mask of the empty pixels and returns the scaled values.
    """
    alpha: float = 255
    """
    Maximum opacity for shaded data.

    A value up to ``1.0`` is an opacity fraction and scales onto datashader's
    ``0``-``255`` range, so ``1`` is fully opaque and ``0.5`` is half. A value above
    ``1`` is a datashader opacity and is cast to an integer. Values outside
    ``[0, 255]`` or a non-numeric value raise. Pixels with data take this opacity; where
    opacity shows the data value, as it does for a categorical column, it tops the range
    that starts at :attr:`~.DatashaderStyle.min_alpha`.

    An ``alpha`` set on the shapes or points layer reaches every element the layer draws,
    those added later included. Geopandas reads the same value as a fraction and raises
    on a value above ``1``, so keep a fraction on a layer that both backends draw.
    """
    min_alpha: float | None = None
    """
    Minimum opacity for shaded data.

    Sets the opacity of the faintest pixel with data where opacity shows the data value,
    as it does for a categorical column. Takes the same dual-unit values as
    :attr:`~.DatashaderStyle.alpha`. ``None`` resolves to 40/255 of the resolved
    :attr:`~.DatashaderStyle.alpha`, or 125/255 for a categorical column, rounded. A set
    value larger than :attr:`~.DatashaderStyle.alpha` raises :class:`~.AlphaOrderError`.
    """
    span: tuple[float, float] | None = None
    """
    ``(min, max)`` data range for colormapping; ``None`` uses the data range.

    For a categorical column it is the range the opacity spans.
    """
    name: str | None = None
    """
    Name datashader gives the shaded image; it does not appear on the plot.
    """
    color_baseline: float | None = None
    """
    Baseline for mixing category colors within a pixel, for a categorical column.

    Each category's color weighs by how far its value lies above the baseline. ``None``
    uses the minimum of the whole aggregate; a categorical column defaults to ``0``, which
    suits counts.
    """
    rescale_discrete_levels: bool = False
    """
    With ``how="eq_hist"`` and few distinct values, draws values toward the top of the cmap.

    It keeps the lowest values visible and has no effect under another ``how``. A
    categorical column defaults to ``True``.
    """
    agg: str | Callable | None = None
    """
    Datashader reduction to use as ``"mean"``, ``"sum"``, ``"count"``, or a callable.

    ``None`` resolves to the ``"mean"`` of the color column, or ``"count"`` without one.
    ``"mean"`` and ``"sum"`` need a color column. A callable takes the color column name,
    or no argument without a column, and returns a datashader reduction. A categorical
    column takes ``"count"``, which counts each category, or a callable. Another value
    raises.
    """
    canvas_scaling_method: str = "power"
    """
    How the target number of geometries per canvas pixel grows with the geometry count.

    The datashader canvas is sized from the element, apart from the figure size. Its
    pixels cover the element's extent so that each holds about the target count. With
    ``n`` geometries, the target is :attr:`~.DatashaderStyle.resolution` under
    ``"constant"``, and ``resolution`` times ``n ** canvas_exponent`` under ``"power"``,
    ``log10(n)`` under ``"log"``, or ``sqrt(n)`` under ``"sqrt"``, kept between ``1`` and
    :attr:`~.DatashaderStyle.max_points`. Another name raises when the element draws.
    """
    resolution: float = 1.0
    """
    Base target number of geometries per canvas pixel; a larger value draws a coarser canvas.

    :attr:`~.DatashaderStyle.canvas_scaling_method` grows it with the geometry count.
    """
    canvas_exponent: float = 0.1
    """
    Exponent of the geometry count under the ``"power"`` canvas scaling method.

    See :attr:`~.DatashaderStyle.canvas_scaling_method`.
    """
    max_points: int = 500
    """
    Upper bound on the target number of geometries per canvas pixel.

    It caps how coarse the canvas gets; see :attr:`~.DatashaderStyle.canvas_scaling_method`.
    """
    maintain_aspect: bool = True
    """
    Whether each canvas pixel covers a square of the element's extent.

    ``False`` stretches the pixels with the extent's aspect ratio, so the canvas has about
    as many columns as rows.
    """
    color_key: Mapping[str | int | float, ColorType] | Sequence[ColorType] | None = None
    """
    Category colors for a categorical column; ``None`` uses ``cmap``.

    Takes a mapping of each category to its color or a sequence of colors in category
    order.
    """
    spread: int | DatashaderSpread | dict[str, str | int] | None = None
    """
    Spreading that grows each shaded pixel to improve visibility.

    An ``int`` is the number of pixels to spread on every side; a mapping or
    :class:`~.DatashaderSpread` gives the full options. ``None`` spreads nothing.
    Spreading applies before :attr:`~.DatashaderStyle.dynspread`.
    """
    dynspread: float | DatashaderDynSpreadStyle | dict[str, str | int] | None = None
    """
    Spreading that grows shaded pixels as far as the pixel density allows.

    A ``float`` is the threshold, from ``0`` to ``1``, where higher values spread more; a
    mapping or :class:`~.DatashaderDynSpreadStyle` gives the full options. ``None``
    spreads nothing.
    """
    valid_agg_functions: ClassVar[set[str]] = {"mean", "sum", "count"}
    """
    Reduction names ``agg`` accepts.
    """
    MAX_ALPHA: ClassVar[int] = 255
    """
    Fully opaque on datashader's opacity scale, and the top of its domain.
    """
    MIN_ALPHA_SHARE: ClassVar[float] = 40 / 255
    """
    Share of the resolved ``alpha`` an unset ``min_alpha`` resolves to.
    """

    def __post_init__(self, *args, **kwargs) -> None:
        """Validate ``agg``, ``spread``, ``dynspread``, and the opacity settings."""
        super().__post_init__(*args, **kwargs)
        #
        self._validate_agg_function()
        self.spread = self._validate_spread(self.spread, DatashaderSpread, "spread")
        self.dynspread = self._validate_spread(
            self.dynspread, DatashaderDynSpreadStyle, "dynspread"
        )
        #
        self.alpha = self._to_datashader_alpha("alpha", self.alpha)
        self.min_alpha = (
            round(self.alpha * self.MIN_ALPHA_SHARE)
            if self.min_alpha is None
            else self._to_datashader_alpha("min_alpha", self.min_alpha)
        )
        #
        if self.min_alpha > self.alpha:
            raise AlphaOrderError(self.min_alpha, self.alpha)

    def _validate_agg_function(self) -> None:
        """Require ``agg`` to be a callable or a name in ``valid_agg_functions``."""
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
        """Read one opacity input in the unit its own value implies."""
        if not isinstance(value, Real):
            raise SidusTypeError(name, "a number", value)
        if not 0 <= value <= self.MAX_ALPHA:
            raise AlphaRangeError(AlphaRangeError.DUAL_SCALE_RANGE, name, value)
        #
        return int(value * self.MAX_ALPHA) if value <= 1 else int(value)

    def get_agg_func(self, ganno: dd.DataFrame | GeoDataFrame) -> Callable:
        """Return the datashader reduction for the resolved color column."""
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
        """Convert to keyword arguments for :func:`~datashader.transfer_functions.shade`."""
        kwargs = super().to_kwargs()
        kwargs.pop("legend", None)
        kwargs.pop("legend_kwargs", None)
        kwargs.update(
            {
                "how": self.how,
                "alpha": self.alpha,
                "min_alpha": self.min_alpha,
                "span": self.span,
                "name": self.name,
                "color_baseline": self.color_baseline,
                "rescale_discrete_levels": self.rescale_discrete_levels,
            }
        )
        return kwargs


@dataclass(repr=False)
class DiscreteDatashaderStyle(DatashaderStyle):
    """Datashader style for a discrete color column, counting geometries per category."""

    APPLIES_WHEN: ClassVar[str] = "datashader backend, categorical column"

    rescale_discrete_levels: bool = True
    """
    Whether to rescale discrete levels to the alpha range.
    """
    color_baseline: float | None = 0
    """
    Baseline color for shading discrete data for the minimum alpha level.
    """
    min_alpha: float | None = None
    """
    Minimum opacity for shaded discrete data; see :attr:`~.DatashaderStyle.min_alpha`.

    ``None`` resolves to 125/255 of the resolved :attr:`~.DatashaderStyle.alpha`, rounded.
    """
    valid_agg_functions: ClassVar[set[str]] = {"count"}
    """
    Reduction names ``agg`` accepts; see :attr:`~.DatashaderStyle.valid_agg_functions`.
    """
    MIN_ALPHA_SHARE: ClassVar[float] = 125 / 255
    """
    Share of the resolved ``alpha`` an unset ``min_alpha`` resolves to.
    """

    def get_agg_func(self, ganno: dd.DataFrame | GeoDataFrame) -> Callable:
        """Return the per-category datashader reduction for the resolved color column."""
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
