"""Classes for rendering shapes in spatial plots."""

import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict
from typing import Any, ClassVar

import dask.dataframe as dd
import datashader as ds
import datashader.transfer_functions as tf
import mapclassify
import numpy as np
import pandas as pd
from dask import is_dask_collection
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
from sidus.shared._features import Annotation, Cell, SpatialFeatureType, Spot
from sidus.tools._colors import validate_dataframe_cmap
from sidus.tools.apply_transforms import (
    apply_transforms_to_dask_dataframe,
    apply_transforms_to_geodataframe,
)
from sidus.tools.elements._elements import ElementRequest, PointsElement, ShapesElement
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.spatial import _geom_to_point, _is_point
from sidus.utils._math import estimate_2d_grid_size
from sidus.utils._spatial import (
    BBox,
    bbox_from_points_model,
    bbox_from_shapes_model,
)
from sidus.utils._utils import _column_to_category, _is_discrete


class GeometryRenderer(SpatialPlotRenderer[GeoDataFrame, GeomStyle]):
    """Class for plotting the shapes as geometries."""

    def resolve_data_values(self) -> GeoDataFrame:
        """Apply coordinate transformation to data values for geopandas."""
        return apply_transforms_to_geodataframe(
            self.style.resolve_geometries(self.data),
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

    def _column_boundaries(
        self, data: GeoDataFrame, groups: Any, span: tuple[Any, Any]
    ) -> None:
        """Plot boundaries colored by the same coding the fills use.

        Each boundary line takes its own geometry's color value, normalized
        over the full column, so an outline always matches its fill even when
        the category order is not lexicographic or a category has no
        boundary-bearing geometry. Geometries the fill skips for a missing
        color value are left unoutlined rather than drawn at the low end of
        the scale.
        """
        lines = []
        colors = []
        for geom, group in zip(data.geometry, groups, strict=True):
            if isna(group) or geom.boundary.is_empty:
                continue
            #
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
            cmap=self.style.cmap,
            norm=Normalize(*span),
            linewidth=self.style.lw,
            zorder=0,
            alpha=self.style.edgealpha,
        )
        line_collection.set_array(np.array(colors))
        #
        self.plot_context.ax.add_collection(line_collection)

    def _plot_boundaries(self, data: GeoDataFrame) -> None:
        """Replot the edges to enhance.

        skip if edgecolor is provided or geom is POINT data type
        """
        if self.style.edgecolor or _is_point(data):
            return
        #
        if self.style.resolved_column:
            groups, span = self._column_values_and_span(data)
            self._column_boundaries(data, groups, span)
            return
        #
        data.boundary.plot(ax=self.plot_context.ax, **self.style.to_edge_kwargs())

    def render(self) -> None:
        """Plot the geometries on the axis."""
        data = self.resolve_data_values()
        if data.empty:
            return
        # plot the geometries
        data.plot(ax=self.plot_context.ax, **self.style.to_kwargs())
        self._plot_boundaries(data)


class DatashaderRenderer(SpatialPlotRenderer[dd.DataFrame | GeoDataFrame, DatashaderStyle]):
    """class for plotting the shapes using datashader."""

    _cache_keys: dict[str, Any] | None = None

    TRANSFORMER: ClassVar[dict[type, Callable]] = {
        GeoDataFrame: apply_transforms_to_geodataframe,
        dd.DataFrame: apply_transforms_to_dask_dataframe,
    }
    BBOXFUNC: ClassVar[dict[type, Callable]] = {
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

    @staticmethod
    def _expand_degenerate(
        vmin: float | None, vmax: float | None
    ) -> tuple[float | None, float | None]:
        """Widen a zero-width span around its own value.

        Follows the convention matplotlib uses for degenerate axis limits:
        expand by a fixed fraction of the value's magnitude, or by that
        fraction absolutely when the value is zero. An absent span — the bounds
        an empty selection reports — is passed through unchanged.
        """
        if vmin is vmax is None or vmax > vmin:
            return vmin, vmax
        expander = plotconst.SpatialPlotDefaults.DEGENERATE_EXTENT_EXPANDER
        pad = expander * abs(vmin) or expander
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

    @property
    def n_points(self) -> int | None:
        """Get the number of points in the data.

        Returns:
            The number of points in the data or None if the cache is not set.
        """
        return None if self._cache_keys is None else self._cache_keys["n_points"]

    @property
    def _data_extent(self) -> BBox | None:
        """Get the cached bounds of the data.

        Returns:
            The cached bounds of the data or None if the cache is not set.
        """
        return None if self._cache_keys is None else self._cache_keys["data_extent"]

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
        extent = self._canvas_extent
        return estimate_2d_grid_size(
            n_points=self.n_points,
            total_bounds=(extent.xmin, extent.ymin, extent.xmax, extent.ymax),
            method=self.style.canvas_scaling_method,
            resolution=self.style.resolution,
            exponent=self.style.canvas_exponent,
            max_count=self.style.max_points,
            maintain_aspect=self.style.maintain_aspect,
        )

    def _validate_span_for_colorize(self, agg: Any) -> None:
        """Handle colors and check the data span for datashader."""
        if self.style.cmap is None:
            return
        cmap = self.style.cmap
        if isinstance(cmap, Colormap):
            masked_data = np.where(~(agg.data == 0), agg.data, np.nan)
            span = np.nanmin(masked_data), np.nanmax(masked_data)
            if span[0] == span[1]:
                span_error_msg = (
                    f"The span of ds.agg was zero ({span=}), cannot "
                    "apply cmap. Use a larger scale, listed cmap, or "
                    "backend='geopandas' to plot as geoms."
                )
                raise ValueError(span_error_msg)
        self.style.cmap = cmap
        self.style.color_key = cmap

    def resolve_data_values(self) -> dd.DataFrame | GeoDataFrame:
        """Apply coordinate transformation to data values for datashader."""
        data = _geom_to_point(self.data) if isinstance(self.data, GeoDataFrame) else self.data
        data = self.TRANSFORMER[type(data)](data, self.plot_context.context.coordinate_system)
        if self.style.resolved_column:
            data = data.dropna(subset=[self.style.resolved_column])
        self._resolve_cache_keys(data)
        return data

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

    def _render_to_canvas(
        self, data: dd.DataFrame | GeoDataFrame, canvas: ds.Canvas, agg_function: Callable
    ) -> Any:
        """Aggregate the data onto the canvas."""
        if isinstance(data, GeoDataFrame):
            return canvas.points(data, geometry="geometry", agg=agg_function)
        return canvas.points(data, x="x", y="y", agg=agg_function)

    def render(self) -> None:
        """Render the Datashader plot and overlay it on the Matplotlib axis."""
        data = self.resolve_data_values()
        if self.n_points is None or self.n_points == 0:
            return
        agg_function = self.style.get_agg_func(data)
        # Create Datashader canvas and apply aggregation
        canvas = self._get_canvas()
        agg = self._render_to_canvas(data, canvas, agg_function)
        if self.style.spread is not None:
            agg = tf.spread(agg, **asdict(self.style.spread))
        if self.style.dynspread is not None:
            agg = tf.dynspread(agg, **asdict(self.style.dynspread))
        #
        self._validate_span_for_colorize(agg)
        #
        shaded = tf.shade(agg, **self.style.to_kwargs())
        rgba = uint32_to_uint8(shaded.data)
        #
        extent = self.plot_context.axes_style.bounds_to_extent(self._canvas_extent)
        self.plot_context.ax.imshow(
            rgba, alpha=1, extent=extent, origin=self.plot_context.axes_style.origin
        )
        # handles = [plt.Line2D([0], [0], marker='o', color=color,
        #    linestyle='None', markersize=10)
        #    for color in color_list]
        # labels = groups_list  # Use phenotype labels directly # noqa: ERA001
        # ax.legend(handles, labels, loc='upper right') # noqa: ERA001


class AnnotatedRendererFactory:
    """Factory for resolving style kwargs for shapes plotting.

    Args:
        handler: Handler instance to access elements or element request.
        plot_context: PlotContext instance with global plotting settings.
        style: Initial style to use as a base for resolving styles.
    """

    def __init__(
        self,
        handler: ShapesHandler | ElementRequest,
        plot_context: PlotContext,
        style: SpatialObjectStyle,
    ) -> None:

        self.handler = handler
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    def _classify_column(self, ganno: GeoDataFrame) -> GeoDataFrame:
        """Classify the resolved colour column with ``style.scheme``, if requested.

        Runs mapclassify's functional ``classify`` interface on the resolved
        colour column and swaps ``resolved_column`` to the per-observation
        class ids, materialized as an ordered categorical whose category
        order is bin order. Categories are the classifier's own bin edges,
        which mapclassify guarantees unique; the range text a legend shows
        travels separately as a default ``legend_kwds["labels"]``, following
        geopandas' own split between plotted values and legend text, so
        classes whose ranges format identically at the display precision
        cannot collide into one category. Missing values classify to a
        missing category, matching how the source column already renders.
        The classification always wins over the discreteness decision that
        follows, even against an explicit ``categorical=False``. A no-op
        when no scheme is set or no column is resolved, so an explicit
        colour already superseding the column stays inert. Assigns the
        derived column onto ``ganno`` directly, relying on the caller
        already handing over a per-render copy rather than the handler's
        own frame.

        Returns:
            ``ganno``, unchanged or carrying the derived column.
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

    def _is_discrete(
        self, ganno: GeoDataFrame | dd.DataFrame, *, return_n: bool = False
    ) -> bool | tuple[bool, int]:
        #
        if self.style.resolved_column is None:
            return (False, None) if return_n else False
        #
        if self.style.categorical is True:
            return self.style.categorical, None if return_n else True
        #
        if self.style.categorical is False:
            if not return_n:
                return self.style.categorical
            n_unique = ganno[self.style.resolved_column].nunique()
            if is_dask_collection(n_unique):
                n_unique = n_unique.compute()
            return self.style.categorical, n_unique
        #
        return _is_discrete(ganno[self.style.resolved_column], return_n=return_n)

    def _resolve_cmap(
        self, ganno: GeoDataFrame | dd.DataFrame, backend: str, *, discrete: bool = True
    ) -> None:
        """Sets up defaults for the colors of all elements.

        Either color or column can be used, color supercedes.

        If 'color' input is passed, will plot colors normally.
        Otherwise use 'tab10' colormap, also enables use of a list of colors.
        """
        if backend == plotconst.PlotBackend.GEOPANDAS and self.style.color is not None:
            return
        #
        self.style.cmap = validate_dataframe_cmap(
            cmap=self.style.cmap,
            column=self.style.resolved_column,
            data_df=ganno,
            plotting_backend=backend,
            categorical=discrete,
        )

    def _resolve_datashader_style(
        self, *, discrete: bool
    ) -> DatashaderStyle | DiscreteDatashaderStyle:
        """Resolve style for datashader plotting."""
        return DiscreteDatashaderStyle if discrete else DatashaderStyle


class ShapesRendererFactory(AnnotatedRendererFactory):
    """Factory for resolving style kwargs for shapes plotting.

    Args:
        shapes: ShapesHandler instance to access shape elements.
        plot_context: PlotContext instance with global plotting settings.
        style: Initial ShapeStyle to use as a base for resolving styles.
    """

    def __init__(
        self,
        shapes: ShapesHandler | ElementRequest,
        plot_context: PlotContext,
        style: ShapeStyle,
    ) -> None:
        super().__init__(shapes, plot_context, style)

    def _get_shape_key(self, ganno: GeoDataFrame) -> tuple[GeoDataFrame, str]:
        """Checks if geometries fall into a category which has default settings saved.

        Cell geometeries are identified by having a "cellid" or "cell_id" column,
        annotations by having a "lname" or "layer_name" column, or spots data by
        having a "spotid" or "spot_id" column. All other shapes fallback to the
        defualt settings. This is a case sensitive check.
        """
        gcols = ganno.columns
        for default_type in (Annotation, Cell, Spot):
            for key in default_type.instance_ids:
                if key in gcols:
                    return ganno[ganno[key].notna()].copy(), default_type.feature_type
        return ganno.copy(), None

    def _update_shapes_style(self, element_id: str, shape_type: str) -> None:
        """Update style and optionally re-resolve image properties."""
        #
        if isinstance(self.handler, ElementRequest):
            shape_element = ShapesElement.from_inputs(
                element_type=DataElementType.SHAPES,
                element_id=element_id,
                sampleid=self.handler.sampleid,
                name=self.handler.name,
                **self.handler.kwargs,
            )
        else:
            shape_element = self.handler.get_element(element_id, as_object=False)
        self.style = ShapeStyle.from_element(
            shape_element, self._init_style, f"{shape_type}_kwargs"
        )

    def _resolve_column_for_shapes(
        self, ganno: GeoDataFrame, shape_type: SpatialFeatureType
    ) -> None:
        """Resolve column for shapes based on shape type."""
        self.style.resolve_column()
        column = self.style.resolved_column if self.style.color is None else None
        #
        if (
            shape_type == Annotation.feature_type
            and self.style.color is None
            and column is None
        ):
            for key in Annotation.instance_ids:
                if key in ganno.columns:
                    column = key
        #
        self.style.resolved_column = column

    def _resolve_geopandas_style(
        self, ganno: GeoDataFrame, shape_type: str
    ) -> (
        GeomStyle
        | AnnoGeomsStyle
        | CellsPolygonGeomStyle
        | PointsGeomStyle
        | CellsPointsGeomStyle
        | SpotsGeomStyle
    ):
        """Resolve style for geopandas plotting."""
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

    def resolve_renderer(
        self, element_id: str, ganno: GeoDataFrame
    ) -> GeometryRenderer | DatashaderRenderer | None:
        """Resolve shape key, style, and merged kwargs for one element."""
        shape_clone, shape_type = self._get_shape_key(ganno)
        #
        self._update_shapes_style(element_id, shape_type)
        self._resolve_column_for_shapes(shape_clone, shape_type)
        #
        if (
            self.style.resolved_column is not None
            and shape_clone[self.style.resolved_column].isnull().all()
        ):
            return None
        #
        shape_clone = self._classify_column(shape_clone)
        #
        if self.style.backend == "auto":
            if (
                len(shape_clone.index) >= self.style.datashader_threshold
                and self.style.scheme is None
            ):
                self.style.backend = plotconst.PlotBackend.DATASHADER
            else:
                self.style.backend = plotconst.PlotBackend.GEOPANDAS
        #
        discrete = self._is_discrete(shape_clone)
        #
        if self.style.backend == plotconst.PlotBackend.GEOPANDAS:
            if discrete:
                _column_to_category(shape_clone, self.style.resolved_column)
            self._resolve_cmap(shape_clone, self.style.backend, discrete=discrete)
            #
            style_cls = self._resolve_geopandas_style(shape_clone, shape_type)
            render_cls = GeometryRenderer
            self.style.kwargs["legend_cls"] = (
                DiscreteGeomLegend if discrete else ContinuousGeomLegend
            )
        elif self.style.backend == plotconst.PlotBackend.DATASHADER:
            #
            style_cls = self._resolve_datashader_style(discrete=discrete)
            render_cls = DatashaderRenderer
            self._resolve_cmap(shape_clone, self.style.backend, discrete=discrete)
            #
        else:
            msg = f"Unsupported backend '{self.style.backend}' for shapes plotting."
            raise ValueError(msg)
        #
        style = style_cls.from_inputs(**self.style.style_update_kwargs())
        style.resolved_column = self.style.resolved_column
        return render_cls(shape_clone, style, self.plot_context)


class PointsRendererFactory(AnnotatedRendererFactory):
    """Factory for resolving style kwargs for point shapes plotting."""

    def __init__(
        self,
        points: PointsHandler | ElementRequest,
        plot_context: PlotContext,
        style: PointsStyle,
    ) -> None:
        super().__init__(points, plot_context, style)

    def _update_points_style(self, element_id: str) -> None:
        """Update style and optionally re-resolve image properties."""
        #
        if isinstance(self.handler, ElementRequest):
            points_element = PointsElement.from_inputs(
                element_type=DataElementType.POINTS,
                element_id=element_id,
                sampleid=self.handler.sampleid,
                name=self.handler.name,
                **self.handler.kwargs,
            )
        else:
            points_element = self.handler.get_element(element_id, as_object=False)
        self.style = PointsStyle.from_element(points_element, self._init_style)

    def resolve_renderer(
        self, element_id: str, panno: dd.DataFrame
    ) -> DatashaderRenderer | None:
        """Resolve style and merged kwargs for point geometries."""
        #
        self._update_points_style(element_id)
        self.style.resolve_column()
        #
        discrete, n = self._is_discrete(panno, return_n=True)
        series = panno[self.style.resolved_column] if discrete else None
        #
        if not discrete:
            if n == 0:
                return None
        elif isinstance(series.dtype, CategoricalDtype) and series.cat.known:
            if series.isnull().all().compute():
                return None
        else:
            categories = sorted(series.dropna().unique().compute().tolist())
            if not categories:
                return None
            retyped = panno.copy()
            retyped[self.style.resolved_column] = series.astype(CategoricalDtype(categories))
            panno = retyped

        #
        self._resolve_cmap(panno, plotconst.PlotBackend.DATASHADER, discrete=discrete)
        #
        style_cls = self._resolve_datashader_style(discrete=discrete)
        style = style_cls.from_inputs(**self.style.style_update_kwargs())
        return DatashaderRenderer(panno, style, self.plot_context)
