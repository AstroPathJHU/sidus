"""Classes for rendering shapes in spatial plots."""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

import dask.dataframe as dd
import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
from datashader.utils import uint32_to_uint8
from geopandas import GeoDataFrame
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap

from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._shapes_styles import (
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
from sidus.shared._constants import SpatialPlotDefaults
from sidus.shared.utils._utils import _column_to_category, _is_discrete
from sidus.tools._colors import validate_dataframe_cmap
from sidus.tools.apply_transforms import (
    apply_transforms_to_dask_dataframe,
    apply_transforms_to_geodataframe,
)
from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    PointsElement,
    ShapesElement,
)
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.spatial import _geom_to_point, _is_point


class ShapesGeomRender:
    """Class for plotting the shapes as geometries."""

    def __init__(
        self,
        style: (
            GeomStyle
            | CellsPolygonGeomStyle
            | PointsGeomStyle
            | CellsPointsGeomStyle
            | SpotsGeomStyle
        ),
        shape_key: str,
        plot_context: PlotContext,
    ):
        self.style = style
        self.shape_key = shape_key
        self.plot_context = plot_context

    def _repr_pretty_(self, p, cycle):
        """Return a detailed string representation of this element."""
        #
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        p.text(f"{self.__class__.__name__}:")
        #
        with p.indent(4):
            p.breakable()
            p.text("|- ")
            p.pretty(self.style)

    def resolve_geometries(self):
        """Apply coordinate transformation to geometries for plotting."""
        self.style.set_markersize()
        # scale the geometry if needed
        self.style.data = apply_transforms_to_geodataframe(
            self.style.data, self.plot_context.context.coordinate_system
        )

    def _column_boundaries(self):
        """Plot boundaries colored by column values.

        list of colors for groups
        Prepare boundary lines with their corresponding colors
        """
        lines = []
        colors = []
        for geom, group in zip(
            self.style.data.geometry,
            self.style.data[self.style.column],
            strict=True,
        ):
            if geom.boundary.is_empty:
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
        if isinstance(colors[0], str):
            unique_groups = sorted(set(colors))
            group_mapping = {
                group: idx for idx, group in enumerate(unique_groups)
            }
            colors = [group_mapping[group] for group in colors]
        #
        line_collection = LineCollection(
            lines,
            cmap=self.style.cmap,
            linewidth=self.style.lw,
            zorder=0,
            alpha=self.style.edgealpha + 0.1,
        )
        line_collection.set_array(np.array(colors))
        #
        self.plot_context.ax.add_collection(line_collection)

    def _plot_boundaries(self):
        """Replot the edges to enhance.

        skip if edgecolor is provided or geom is POINT data type
        """
        if self.style.edgecolor or _is_point(self.style.data):
            return
        #
        if self.style.column:
            self._column_boundaries()
            return
        #
        edge_kwargs = {"alpha": self.style.edgealpha, "lw": self.style.lw}
        #
        if self.style.color is not None:
            edge_kwargs["color"] = self.style.color
        else:
            edge_kwargs["cmap"] = self.style.cmap
        #
        self.style.data.boundary.plot(ax=self.plot_context.ax, **edge_kwargs)

    def render(self) -> None:
        """Plot the geometries on the axis."""
        self.resolve_geometries()
        # plot the geometries
        self.style.data.plot(ax=self.plot_context.ax, **self.style.to_kwargs())
        self._plot_boundaries()


class DatashaderRender:
    """class for plotting the shapes using datashader."""

    def __init__(
        self,
        style: DatashaderStyle | DiscreteDatashaderStyle,
        shape_key: str,
        plot_context: PlotContext,
    ):
        self.style = style
        self.shape_key = shape_key
        self.plot_context = plot_context
        self._transformed_points = None

    def _repr_pretty_(self, p, cycle):
        """Return a detailed string representation of this element."""
        #
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        p.text(f"{self.__class__.__name__}:")
        #
        with p.indent(4):
            p.breakable()
            p.text("|- ")
            p.pretty(self.style)
            #
            bbox = self.plot_context.context.bbox
            canvas = self.style.compute_canvas_size(
                (bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
            )
            #
            p.breakable()
            p.text("|- canvas_size: ")
            p.pretty(canvas)

    def _validate_span_for_colorize(self, agg):
        """Handle colors and check the data span for datashader."""
        if self.style.cmap is not None:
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

    def resolve_data_values(self):
        """Apply coordinate transformation to data values for datashader."""
        if self.style.column:
            self.style.data.dropna(subset=[self.style.column], inplace=True)
        if isinstance(self.style.data, GeoDataFrame):
            self.style.data = _geom_to_point(self.style.data)
            #
            self.style.data = apply_transforms_to_geodataframe(
                self.style.data, self.plot_context.context.coordinate_system
            )
        else:
            #
            self._transformed_points = apply_transforms_to_dask_dataframe(
                self.style.data, self.plot_context.context.coordinate_system
            )

    def _get_canvas(
        self,
    ) -> tuple[ds.Canvas, tuple[float, float, float, float]]:
        """Create a Datashader canvas based on bounding box."""
        bbox = self.plot_context.context.bbox
        extent = (bbox.xmin, bbox.xmax, bbox.ymax, bbox.ymin)
        #
        width, height = self.style.compute_canvas_size()
        return (
            ds.Canvas(
                plot_width=width,
                plot_height=height,
                x_range=(bbox.xmin, bbox.xmax),
                y_range=(bbox.ymin, bbox.ymax),
            ),
            extent,
        )

    def _render_to_canvas(self, canvas, agg_function) -> Any:
        """Aggregate the data onto the canvas."""
        if isinstance(self.style.data, GeoDataFrame):
            return canvas.points(
                self.style.data, geometry="geometry", agg=agg_function
            )
        return canvas.points(self.style.data, x="x", y="y", agg=agg_function)

    def render(self) -> None:
        """Render the Datashader plot and overlay it on the Matplotlib axis."""
        self.resolve_data_values()
        #
        agg_function = self.style.get_agg_func(self.style.data)
        # Create Datashader canvas and apply aggregation
        canvas, extent = self._get_canvas()
        #
        agg = self._render_to_canvas(canvas, agg_function)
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
        self.plot_context.ax.imshow(
            rgba, alpha=1, extent=extent, origin="upper"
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
    ):

        self.handler = handler
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

    def _resolve_column(self) -> None:
        # parsed initially by style._merge_dicts in style.from_element
        column = None
        column_filter = self.style.column
        #
        if column_filter:
            if isinstance(column_filter, Mapping):
                column = next(iter(column_filter.keys()))
            elif isinstance(column_filter, str):
                column = column_filter
            else:
                msg = (
                    f"Unsupported column filter type: {type(column_filter)}. "
                    f"for column filter - {column_filter}"
                )
                raise ValueError(msg)
        #
        return column, column_filter

    def _is_discrete(self, ganno: GeoDataFrame) -> bool:
        #
        if self.style.column is None:
            return False
        #
        if self.style.categorical is not None:
            return self.style.categorical
        #
        return (
            hasattr(self.style, "scheme") and self.style.scheme == "quantiles"
        ) or _is_discrete(ganno[self.style.column])

    def _resolve_cmap(
        self, ganno: GeoDataFrame, backend: str, *, discrete=True
    ) -> None:
        """Sets up defaults for the colors of all elements.

        If 'color' input is passed, will plot colors normally.
        Otherwise use 'tab10' colormap, also enables use of a list of colors.
        """
        #
        # either color or column can be used, color supercedes
        #
        if backend == "geopandas" and self.style.color is not None:
            return
        #
        self.style.cmap = validate_dataframe_cmap(
            cmap=self.style.cmap,
            column=self.style.column,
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
    ):
        super().__init__(shapes, plot_context, style)

    def _get_shape_key(self, ganno: GeoDataFrame) -> tuple[GeoDataFrame, str]:
        """Separates cells and annotation geometries.

        Cell geometeries are identified by having a "cellid" column and
        annotations by having a "lname" column.
        """
        if "lname" in ganno.columns:
            return ganno[ganno["lname"].notna()].copy(), "annos"
        if "cellid" in ganno.columns:
            return ganno[ganno["cellid"].notna()].copy(), "cells"
        if "cell_id" in ganno.columns:
            return ganno[ganno["cell_id"].notna()].copy(), "cells"
        if "spot_id" in ganno.columns:
            return ganno[ganno["spot_id"].notna()].copy(), "spots"
        return ganno.copy(), "shapes"

    def _update_shapes_style(
        self, element_id: str, ganno: GeoDataFrame, shape_type: str
    ):
        """Update style and optionally re-resolve image properties."""
        #
        if isinstance(self.handler, ElementRequest):
            shape_element = ShapesElement.from_inputs(
                element_type=DataElementType.IMAGES,
                element_id=element_id,
                sampleid=self.handler.sampleid,
                name=self.handler.name,
                **self.handler.kwargs,
            )
        else:
            shape_element = self.handler.get_element(
                element_id, as_object=False
            )
        self.style = ShapeStyle.from_element(
            ganno, shape_element, self._init_style, f"{shape_type}_kwargs"
        )

    def _resolve_column_for_shapes(self, shape_type: str) -> None:
        """Resolve column for shapes based on shape type."""
        column, column_filter = self._resolve_column()
        if self.style.color is not None or (
            column_filter and column in ("cellid", "cell_id", "spot_id")
        ):
            column = None
        #
        if (
            shape_type == "annos"
            and self.style.color is None
            and column is None
        ):
            column = "lname"
        #
        self.style.column = column

    def _resolve_geopandas_style(
        self, ganno: GeoDataFrame, shape_type: str
    ) -> (
        GeomStyle
        | CellsPolygonGeomStyle
        | PointsGeomStyle
        | CellsPointsGeomStyle
        | SpotsGeomStyle
    ):
        """Resolve style for geopandas plotting."""
        if shape_type == "cells" and (
            _is_point(ganno)
            or len(ganno.index) > SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD
        ):
            return CellsPointsGeomStyle
        if shape_type == "cells":
            return CellsPolygonGeomStyle
        if shape_type == "spots":
            return SpotsGeomStyle
        if _is_point(ganno):
            return PointsGeomStyle
        return GeomStyle

    def _resolve_geopandas_legend(
        self, *, discrete: bool
    ) -> type[ContinuousGeomLegend] | type[DiscreteGeomLegend]:
        """Resolve legend style."""
        return DiscreteGeomLegend if discrete else ContinuousGeomLegend

    def resolve_renderer(
        self, element_id: str, ganno: GeoDataFrame
    ) -> ShapesGeomRender | DatashaderRender | None:
        """Resolve shape key, style, and merged kwargs for one element."""
        shape_clone, shape_type = self._get_shape_key(ganno)
        #
        self._update_shapes_style(element_id, shape_clone, shape_type)
        self._resolve_column_for_shapes(shape_type)
        #
        if (
            self.style.column is not None
            and ganno[self.style.column].isnull().all()
        ):
            return None
        #
        if self.style.backend == "auto":
            if len(ganno.index) >= self.style.datashader_threshold:
                self.style.backend = "datashader"
            else:
                self.style.backend = "geopandas"
        #
        discrete = self._is_discrete(ganno)
        self._resolve_cmap(ganno, self.style.backend, discrete=discrete)
        #
        if self.style.backend == "geopandas":
            #
            style_cls = self._resolve_geopandas_style(ganno, shape_type)
            render_cls = ShapesGeomRender
            self.style.kwargs["legend_cls"] = self._resolve_geopandas_legend(
                discrete=discrete
            )
            #
            if discrete:
                _column_to_category(ganno, self.style.column)
            #
        elif self.style.backend == "datashader":
            #
            style_cls = self._resolve_datashader_style(discrete=discrete)
            render_cls = DatashaderRender
            #
        else:
            msg = (
                f"Unsupported backend '{self.style.backend}' for shapes "
                "plotting."
            )
            raise ValueError(msg)
        #
        style = style_cls.from_inputs(**asdict(self.style))
        return render_cls(style, shape_type, self.plot_context)


class PointsRendererFactory(AnnotatedRendererFactory):
    """Factory for resolving style kwargs for point shapes plotting."""

    def __init__(
        self,
        points: PointsHandler | ElementRequest,
        plot_context: PlotContext,
        style: ShapeStyle,
    ):
        super().__init__(points, plot_context, style)

    def _update_points_style(
        self, element_id: str, panno: dd.DataFrame
    ) -> None:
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
            points_element = self.handler.get_element(
                element_id, as_object=False
            )
        self.style = PointsStyle.from_element(
            panno, points_element, self._init_style
        )

    def resolve_renderer(
        self, element_id: str, panno: dd.DataFrame
    ) -> DatashaderRender | None:
        """Resolve style and merged kwargs for point geometries."""
        #
        self._update_points_style(element_id, panno)
        self.style.column, _ = self._resolve_column()
        #
        if (
            self.style.column is not None
            and panno[self.style.column].isnull().all().compute()
        ):
            return None
        #
        discrete = self._is_discrete(panno).compute()
        self._resolve_cmap(panno, "datashader", discrete=discrete)
        #
        style_cls = self._resolve_datashader_style(discrete=discrete)
        style = style_cls.from_inputs(**asdict(self.style))
        return DatashaderRender(style, "points", self.plot_context)
