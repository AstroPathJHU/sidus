"""Classes for rendering shapes in spatial plots."""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict
from typing import Any, ClassVar

import dask.dataframe as dd
import datashader as ds
import datashader.transfer_functions as tf
import mapclassify
import numpy as np
import pandas as pd
from datashader.utils import uint32_to_uint8
from geopandas import GeoDataFrame
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap, Normalize
from pandas import CategoricalDtype, isna
from pandas.api.types import is_numeric_dtype

from sidus.logging.exceptions import SchemeNonNumericColumnError
from sidus.logging.warnings import WARN, sidus_warning
from sidus.plotting._spatial._base_render import SpatialPlotRenderer
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._shapes_styles import (
    AnnoGeomsStyle,
    CellsPointsGeomStyle,
    CellsPolygonGeomStyle,
    ContinuousGeomLegend,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    DiscreteGeomLegend,
    GeomStyle,
    PointsGeomStyle,
    PointsStyle,
    ShapeStyle,
    SpatialObjectStyle,
    SpotsGeomStyle,
)
from sidus.shared._constants import plotconst
from sidus.shared._enums import PlotBackend
from sidus.shared._features import Annotation, Cell, SpatialFeatureType, Spot
from sidus.tools.apply_transforms import (
    apply_transforms_to_dask_dataframe,
    apply_transforms_to_geodataframe,
)
from sidus.tools.elements._elements import (
    BaseElement,
    ElementRequest,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.spatial import _geom_to_point, _is_point
from sidus.utils._math import estimate_2d_grid_size
from sidus.utils._spatial import (
    BBox,
    bbox_from_points_model,
    bbox_from_shapes_model,
)
from sidus.utils._utils import (
    _get_index_name,
    _is_discrete,
    _safe_compute,
    _unique_categories,
)


class GeometryRenderer(SpatialPlotRenderer[GeoDataFrame, GeomStyle]):
    """Class for plotting the shapes as geometries."""

    BACKEND: ClassVar[str] = "geopandas"

    def resolve_data_values(self) -> GeoDataFrame:
        """Apply coordinate transformation to data values for geopandas."""
        data = (
            self.data.dropna(subset=[self.style.resolved_column])
            if self.style.resolved_column
            else self.data
        )
        #
        return apply_transforms_to_geodataframe(
            self.style.resolve_geometries(data),
            self.plot_context.context.coordinate_system,
        )

    def _column_values_and_span(self, data: GeoDataFrame) -> tuple[Any, tuple[Any, Any]]:
        """Return the column's color values and the span the fill normalizes over.

        Discrete columns are categorical by the time the renderer resolves, so
        their codes and full ``0..n_categories - 1`` span are the coding the
        fill is drawn with; continuous columns span the whole column. Missing
        values come back as ``NaN`` from either branch, marking the geometries
        the fill leaves undrawn. Explicit ``vmin``/``vmax`` kwargs reach the
        fill, so they override the column's own span here too.
        """
        column = data[self.style.resolved_column]
        if isinstance(column.dtype, CategoricalDtype):
            codes = column.cat.codes
            values, (vmin, vmax) = codes.where(codes >= 0), (0, len(column.cat.categories) - 1)
        else:
            values, (vmin, vmax) = column, (column.min(), column.max())
        #
        vmin = vmin if self.style.vmin is None else self.style.vmin
        vmax = vmax if self.style.vmax is None else self.style.vmax
        return values, (vmin, vmax)

    def _plot_boundaries_from_column(self, data: GeoDataFrame, cmap: Colormap) -> None:
        """Plot boundaries colored by the same coding the fills use.

        Each boundary line takes its own geometry's color value, normalized
        over the full column, so an outline always matches its fill even when
        the category order is not lexicographic or a category has no
        boundary-bearing geometry. Geometries the fill skips for a missing
        color value are left unoutlined rather than drawn at the low end of
        the scale, and a missing geometry draws no outline.
        """
        groups, span = self._column_values_and_span(data)
        #
        lines = []
        colors = []
        #
        for geom, group in zip(data.geometry, groups, strict=True):
            if geom is None or isna(group) or geom.boundary.is_empty:
                continue
            if hasattr(geom.boundary, "geoms"):
                for line in geom.boundary.geoms:
                    lines.append(list(line.coords))
                    colors.append(group)
            else:
                lines.append(list(geom.boundary.coords))
                colors.append(group)
        #
        if not lines:
            return
        #
        line_collection = LineCollection(
            lines,
            cmap=cmap,
            norm=Normalize(*span),
            linewidth=self.style.lw,
            zorder=0,
            alpha=self.style.edgealpha,
        )
        line_collection.set_array(np.array(colors))
        #
        self.plot_context.ax.add_collection(line_collection)

    def render(self) -> None:
        """Plot the geometries on the axis."""
        data = self.resolve_data_values()
        if data.empty:
            return
        #
        cmap = self.style.resolve_cmap(data, self.BACKEND)
        # plot the geometries
        data.plot(ax=self.plot_context.ax, cmap=cmap, **self.style.to_kwargs())
        # skip boundaries if edgecolor is provided or geom is POINT data type
        if self.style.edgecolor or _is_point(data):
            return
        # plot boundaries
        if self.style.resolved_column:
            self._plot_boundaries_from_column(data, cmap=cmap)
        else:
            data.boundary.plot(ax=self.plot_context.ax, **self.style.to_edge_kwargs(cmap=cmap))


class DatashaderRenderer(SpatialPlotRenderer[dd.DataFrame | GeoDataFrame, DatashaderStyle]):
    """class for plotting the shapes using datashader."""

    _cache_keys: dict[str, Any] | None = None

    BACKEND: ClassVar[str] = "datashader"

    TRANSFORMER: ClassVar[
        dict[
            type[GeoDataFrame | dd.DataFrame],
            Callable[[GeoDataFrame | dd.DataFrame], GeoDataFrame | dd.DataFrame],
        ]
    ] = {
        GeoDataFrame: apply_transforms_to_geodataframe,
        dd.DataFrame: apply_transforms_to_dask_dataframe,
    }
    BBOXFUNC: ClassVar[
        dict[
            type[GeoDataFrame] | type[dd.DataFrame],
            Callable[[GeoDataFrame | dd.DataFrame], tuple[BBox, int]],
        ]
    ] = {
        GeoDataFrame: bbox_from_shapes_model,
        dd.DataFrame: bbox_from_points_model,
    }

    def _repr_details(self) -> Iterator[tuple[str, Any]]:
        yield (
            "canvas_size",
            (
                "Data Extent"
                if self.n_points is None or self.n_points == 0
                else self._canvas_size
            ),
        )

    @property
    def n_points(self) -> int | None:
        """Get the number of points in the data.

        Returns:
            The number of points in the data or None if the cache is not set.
        """
        return None if self._cache_keys is None else self._cache_keys["n_points"]

    @property
    def _canvas_extent(self) -> BBox | None:
        """The cached extent, widened so neither span is degenerate.

        A single point, or a selection collapsed onto one axis, has a zero-width
        extent that datashader cannot scale onto a canvas. Such an axis is
        expanded around its own value so the element still draws; the cached
        extent itself stays the element's own bounds.

        Returns:
            The cached extent of the canvas or None if the cache is not set.
        """
        return None if self._cache_keys is None else self._cache_keys["canvas_extent"]

    @property
    def _canvas_size(self) -> tuple[int, int]:
        """Compute the canvas size from the drawn frame's extent and density.

        Reads the facts cached at first render, so a size only exists once the
        renderer has resolved its data; callers check for a drawn frame before
        asking. The extent it sizes from is the expanded one, so a degenerate
        span still yields a canvas.

        Returns:
            Tuple of plot width and height.
        """
        return estimate_2d_grid_size(
            n_points=self.n_points,
            total_bounds=(
                self._canvas_extent.xmin,
                self._canvas_extent.ymin,
                self._canvas_extent.xmax,
                self._canvas_extent.ymax,
            ),
            method=self.style.canvas_scaling_method,
            resolution=self.style.resolution,
            exponent=self.style.canvas_exponent,
            max_count=self.style.max_points,
            maintain_aspect=self.style.maintain_aspect,
        )

    def resolve_data_values(self) -> dd.DataFrame | GeoDataFrame:
        """Apply coordinate transformation to data values for datashader."""
        data = _geom_to_point(self.data) if isinstance(self.data, GeoDataFrame) else self.data
        #
        if self.style.resolved_column:
            attrs = data.attrs
            data = data.dropna(subset=[self.style.resolved_column])
            data.attrs = attrs
        #
        return self.TRANSFORMER[type(data)](data, self.plot_context.context.coordinate_system)

    @staticmethod
    def _expand_degenerate(
        vmin: float | None, vmax: float | None
    ) -> tuple[float | None, float | None]:
        """Widen a zero-width span around its own value.

        Follows the convention matplotlib uses for degenerate axis limits: expand by a fixed
        fraction of the value's magnitude, or by the fraction itself when the value is zero.
        An absent span — the bounds an empty selection reports — is passed through unchanged.
        """
        if vmin is vmax is None or vmax > vmin:
            return vmin, vmax
        expansion = plotconst.SpatialPlotDefaults.DEGENERATE_EXTENT_EXPANDER
        pad = expansion * abs(vmin) or expansion
        return vmin - pad, vmax + pad

    def _resolve_cache_keys(self, data: GeoDataFrame | dd.DataFrame) -> None:
        """Get the keys for caching the number of points and bounds."""
        if self._cache_keys is not None:
            return
        bounds, counts = self.BBOXFUNC[type(data)](data, with_counts=True)
        #
        xmin, xmax = self._expand_degenerate(bounds.xmin, bounds.xmax)
        ymin, ymax = self._expand_degenerate(bounds.ymin, bounds.ymax)
        canvas_extent = bounds._replace(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        #
        self._cache_keys = {
            "n_points": counts,
            "data_extent": bounds,
            "canvas_extent": canvas_extent,
        }

    def _get_canvas(self) -> ds.Canvas:
        """Create a Datashader canvas based on bounding box.

        The canvas always aggregates over ascending ranges (row 0 at ``ymin``);
        the extent maps that raster onto the axes for the configured origin.
        """
        width, height = self._canvas_size
        return ds.Canvas(
            plot_width=width,
            plot_height=height,
            x_range=(self._canvas_extent.xmin, self._canvas_extent.xmax),
            y_range=(self._canvas_extent.ymin, self._canvas_extent.ymax),
        )

    def _validate_span_for_colorize(
        self,
        agg: Any,
        cmap: (
            Colormap
            | Mapping[str | int | float, tuple[int, int, int]]
            | list[tuple[int, int, int]]
        ),
    ) -> None:
        """Raise when a continuous colormap would shade a zero-width span of values.

        Empty pixels are masked by datashader's own rule: zero for boolean and
        unsigned-integer aggregates such as ``count``, ``NaN`` otherwise. A canvas with
        no shaded pixel is left to datashader, which draws it transparent; a constant
        span would instead shade every pixel transparent behind a runtime warning.
        """
        if not isinstance(cmap, Colormap):
            return
        #
        data = agg.data
        empty = data == 0 if data.dtype.kind in "bu" else np.isnan(data)
        values = data[~empty]
        span = (float(values.min()), float(values.max())) if values.size else None
        #
        if span is None or span[0] != span[1]:
            return
        #
        span_error_msg = (
            f"The span of ds.agg was zero ({span=}), cannot "
            "apply cmap. Use a larger scale, listed cmap, or "
            "backend='geopandas' to plot as geoms."
        )
        raise ValueError(span_error_msg)

    def _render_to_canvas(self, data: dd.DataFrame | GeoDataFrame) -> Any:
        """Aggregate the data onto the canvas."""
        cmap = self.style.resolve_cmap(data, self.BACKEND)
        #
        agg_function = self.style.get_agg_func(data)
        # Create Datashader canvas and apply aggregation
        canvas = self._get_canvas()
        #
        if isinstance(data, GeoDataFrame):
            agg = canvas.points(data, geometry="geometry", agg=agg_function)
        else:
            agg = canvas.points(data, x="x", y="y", agg=agg_function)
        #
        if self.style.spread is not None:
            agg = tf.spread(agg, **asdict(self.style.spread))
        if self.style.dynspread is not None:
            agg = tf.dynspread(agg, **asdict(self.style.dynspread))
        if cmap is not None:
            self._validate_span_for_colorize(agg, cmap)
        #
        kwargs = self.style.to_kwargs()
        kwargs.setdefault("color_key", self.style.color_key or cmap)
        #
        return uint32_to_uint8(tf.shade(agg, cmap=cmap, **kwargs).data)

    def render(self) -> None:
        """Render the Datashader plot and overlay it on the Matplotlib axis."""
        data = self.resolve_data_values()
        self._resolve_cache_keys(data)
        #
        if self.n_points is None or self.n_points == 0:
            return
        #
        rgba = self._render_to_canvas(data)
        extent = self.plot_context.axes_style.bounds_to_extent(self._canvas_extent)
        origin = self.plot_context.axes_style.origin
        #
        self.plot_context.ax.imshow(rgba, alpha=1, extent=extent, origin=origin)
        # handles = [plt.Line2D([0], [0], marker='o', color=color,
        #    linestyle='None', markersize=10)
        #    for color in color_list]
        # labels = groups_list  # Use phenotype labels directly # noqa: ERA001
        # ax.legend(handles, labels, loc='upper right') # noqa: ERA001


class AnnotatedRendererFactory(ABC):
    """Factory for resolving style kwargs for shapes plotting.

    Args:
        handler: Handler instance to access elements or element request.
        plot_context: PlotContext instance with global plotting settings.
        style: Initial style to use as a base for resolving styles.
    """

    def __init__(
        self,
        handler: ShapesHandler | PointsHandler | ElementRequest,
        plot_context: PlotContext,
        style: SpatialObjectStyle,
    ) -> None:

        self.handler = handler
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    def _get_anno_key(
        self, anno: GeoDataFrame | dd.DataFrame
    ) -> tuple[str | None, SpatialFeatureType | None]:
        """Checks if annotations fall into a category which has default settings saved.

        Cells are identified by having a "cellid" or "cell_id" column,
        annotations by having a "lname" or "layer_name" column, or spots data by
        having a "spotid" or "spot_id" column. All other annotations fallback to the
        defualt settings. This is a case sensitive check.
        """
        data_keys = [*_get_index_name(anno), *anno.columns]
        for default_type in (Annotation, Cell, Spot):
            for key in default_type.instance_ids:
                if key in data_keys:
                    return key, default_type.feature_type
        return None, None

    def _update_style(
        self, element_type: DataElementType, element_id: str, shape_type: str | None = None
    ) -> None:
        """Update style and optionally re-resolve image properties."""
        #

        if isinstance(self.handler, ElementRequest):
            data_element = BaseElement.from_inputs(
                element_type=element_type,
                element_id=element_id,
                sampleid=self.handler.sampleid,
                name=self.handler.name,
                **self.handler.kwargs,
            )
        else:
            data_element = self.handler.get_element(element_id, as_object=False)
        #
        style_cls = ShapeStyle if element_type == DataElementType.SHAPES else PointsStyle
        sub_key = None if shape_type is None else f"{shape_type}_kwargs"
        self.style = style_cls.from_element(data_element, self._init_style, sub_key=sub_key)

    def _resolve_column(
        self, shape_key: str | None, shape_type: SpatialFeatureType | None
    ) -> None:
        """Resolve column for shapes based on shape type."""
        self.style.resolve_column()
        #
        if (
            shape_type == Annotation.feature_type
            and self.style.color is None
            and self.style.resolved_column is None
        ):
            self.style.resolved_column = shape_key
        elif self.style.color is not None:
            self.style.resolved_column = None

    def _validate_column(self, anno: GeoDataFrame | dd.DataFrame) -> bool:
        """Determine if the column is discrete, get possible categories, and check for null."""
        if self.style.resolved_column is None:
            self.style.categorical = False
            return True
        #
        if self.style.categorical is None:
            self.style.categorical, self.style.categories = _is_discrete(
                anno, col=self.style.resolved_column, return_categories=True, dropna=True
            )
            return not self.style.categorical or bool(self.style.categories)
        #
        values = anno[self.style.resolved_column]
        #
        if not self.style.categorical:
            return _safe_compute(values.notnull().any())
        #
        self.style.categories = _unique_categories(
            anno, self.style.resolved_column, dropna=True
        )
        return bool(self.style.categories)

    @abstractmethod
    def _resolve_backend(
        self, anno: GeoDataFrame | dd.DataFrame, anno_type: SpatialFeatureType | None
    ) -> tuple[
        type[GeomStyle] | type[DatashaderStyle],
        type[GeometryRenderer] | type[DatashaderRenderer],
    ]:
        """Resolve backend for shapes plotting."""

    def _resolve_datashader_style(self) -> type[DatashaderStyle]:
        """Resolve style for datashader plotting."""
        return DiscreteDatashaderStyle if self.style.categorical else DatashaderStyle

    def _classify_column(self, ganno: GeoDataFrame) -> GeoDataFrame:
        """Classify the resolved colour column with ``style.scheme``, if requested.

        Runs `mapclassify.classify` on the resolved colour column setting a new
        `resolved_column`, as an ordered categorical by bin edges.
        """
        if self.style.scheme is None or self.style.resolved_column is None:
            return ganno
        #
        if self.style.categorical is False:
            with sidus_warning():
                warnings.warn(
                    WARN.SCHEME_CATEGORICAL_CONFLICT % self.style.resolved_column,
                    UserWarning,
                    stacklevel=2,
                )
        self.style.categorical = True
        #
        column = ganno[self.style.resolved_column]
        if not is_numeric_dtype(column):
            raise SchemeNonNumericColumnError(self.style.resolved_column, self.style.scheme)
        #
        notna = column.notna().to_numpy()
        if not notna:
            return ganno
        #
        classifier_kwds = {"k": self.style.k, **self.style.classification_kwds}
        classifier_kwds = {k: v for k, v in classifier_kwds.items() if v is not None}
        classifier = mapclassify.classify(
            column.to_numpy()[notna], self.style.scheme, **classifier_kwds
        )
        #
        codes = np.full(len(column), -1, dtype="int64")
        codes[notna] = classifier.yb
        derived = pd.Categorical.from_codes(codes, categories=classifier.bins, ordered=True)
        #
        derived_column = (
            f"{plotconst.SpatialPlotDefaults.SCHEME_COLUMN_PREFIX}{self.style.resolved_column}"
        )
        ganno[derived_column] = derived
        self.style.resolved_column = derived_column
        #
        legend_kwds = self.style.kwargs.setdefault("legend_kwds", {})
        legend_kwds.setdefault("labels", classifier.get_legend_classes())
        return ganno

    def _resolve_renderer(
        self, element_type: DataElementType, element_id: str, anno: GeoDataFrame | dd.DataFrame
    ) -> GeometryRenderer | DatashaderRenderer | None:
        """Resolve the renderer for the given element type and ID."""
        anno_key, anno_type = self._get_anno_key(anno)
        #
        self._update_style(element_type, element_id, anno_type)
        self._resolve_column(anno_key, anno_type)
        #
        if not self._validate_column(anno):
            return None
        #
        style_cls, render_cls = self._resolve_backend(anno, anno_type)
        #
        style = style_cls.from_inputs(**self.style.style_update_kwargs())
        #
        style.resolved_column = self.style.resolved_column
        style.categories = self.style.categories
        #
        return render_cls(anno, style, self.plot_context)


class ShapesRendererFactory(AnnotatedRendererFactory):
    """Factory for resolving style kwargs for shapes plotting.

    Args:
        shapes: ShapesHandler instance to access shape elements.
        plot_context: PlotContext instance with global plotting settings.
        style: Initial ShapeStyle to use as a base for resolving styles.
    """

    def _resolve_geopandas_style(
        self, ganno: GeoDataFrame, shape_type: SpatialFeatureType | None
    ) -> type[GeomStyle]:
        """Resolve style for geopandas plotting."""
        self.style.kwargs["legend_cls"] = (
            DiscreteGeomLegend if self.style.categorical else ContinuousGeomLegend
        )
        if shape_type == Cell.feature_type and (
            _is_point(ganno)
            or len(ganno.index) > plotconst.SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD
        ):
            return CellsPointsGeomStyle
        if shape_type == Cell.feature_type:
            return CellsPolygonGeomStyle
        if shape_type == Spot.feature_type:
            return SpotsGeomStyle
        if shape_type == Annotation.feature_type:
            return AnnoGeomsStyle
        if _is_point(ganno):
            return PointsGeomStyle
        return GeomStyle

    def _resolve_backend(
        self, ganno: GeoDataFrame, shape_type: SpatialFeatureType | None
    ) -> tuple[
        type[GeomStyle] | type[DatashaderStyle],
        type[GeometryRenderer] | type[DatashaderRenderer],
    ]:
        """Resolve backend for shapes plotting."""
        if self.style.backend not in (PlotBackend.GEOPANDAS, PlotBackend.DATASHADER, "auto"):
            msg = f"Unsupported backend '{self.style.backend}' for shapes plotting."
            raise ValueError(msg)
        #
        if self.style.backend == PlotBackend.DATASHADER or (
            self.style.backend == "auto"
            and len(ganno.index) >= self.style.datashader_threshold
            and self.style.scheme is None
        ):
            return self._resolve_datashader_style(), DatashaderRenderer
        #
        return self._resolve_geopandas_style(ganno, shape_type), GeometryRenderer

    def resolve_renderer(
        self, element_id: str, ganno: GeoDataFrame
    ) -> GeometryRenderer | DatashaderRenderer | None:
        """Resolve shape key, style, and merged kwargs for one element."""
        return self._resolve_renderer(DataElementType.SHAPES, element_id, ganno)


class PointsRendererFactory(AnnotatedRendererFactory):
    """Factory for resolving style kwargs for point shapes plotting."""

    def _resolve_backend(
        self, _anno: dd.DataFrame, _anno_type: SpatialFeatureType | None
    ) -> tuple[type[DatashaderStyle], type[DatashaderRenderer]]:
        """Resolve backend for points plotting."""
        return self._resolve_datashader_style(), DatashaderRenderer

    def resolve_renderer(
        self, element_id: str, panno: dd.DataFrame
    ) -> DatashaderRenderer | None:
        """Resolve style and merged kwargs for point geometries."""
        return self._resolve_renderer(DataElementType.POINTS, element_id, panno)
