"""Classes for rendering shapes in spatial plots."""

from collections.abc import Mapping
from dataclasses import asdict

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
from datashader.reductions import Reduction
from datashader.utils import uint32_to_uint8
from geopandas import GeoDataFrame
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap
from spatialdata.transformations import get_transformation

from sidus.plotting._spatial._base_styles import PlotContext, ShapeStyle
from sidus.plotting._spatial._geoms import (
    CellsPointsGeomStyle,
    CellsPolygonGeomStyle,
    ContinuousGeomLegend,
    DiscreteGeomLegend,
    GeomStyle,
    SpotsGeomStyle,
)
from sidus.plotting._spatial._shade import (
    DataShadeStyle,
    DiscreteDataShadeStyle,
)
from sidus.shared._constants import SpatialPlotDefaults
from sidus.shared.utils._utils import _column_to_category, _is_discrete
from sidus.tools._colors import validate_cmap
from sidus.tools.handlers._shapes import ShapesHandler
from sidus.tools.spatial import (
    _geom_to_point,
    _is_point,
    apply_transform_to_geodataframe,
)


class ShapesRenderBase:
    """Base class for shared methods used when plotting datashader or geoms.

    Provides methods for handling the shape scaling and handling color map
    inputs.

    Args:
        geom_data: The data to plot.
        geom_kwargs: Plotting input arguments for the current shape.
        shape_key: The shape type that is being plotted, used to determine the
            default settings for that shape type (annos, shapes, spots, cells).
        shapes: The :class:`.ShapesHandler` object for the current plot with
            the appropriate bounding box and transforms to apply.
        ax: The axis to plot on.
    """

    def __init__(
        self,
        style: (
            GeomStyle
            | CellsPolygonGeomStyle
            | CellsPointsGeomStyle
            | SpotsGeomStyle
            | DataShadeStyle
        ),
        shape_key: str,
        plot_context: PlotContext,
    ):
        self._style = style
        self._geom_data = self._style.data
        self._shape_key = shape_key
        self.plot_context = plot_context

    def _handle_color_defaults(self, backend, *, categorical=True) -> None:
        """Sets up defaults for the colors of all elements.

        If 'color' input is passed, will plot colors normally.
        Otherwise use 'tab10' colormap, also enables use of a list of colors.
        """
        #
        # either color or column can be used, color supercedes
        #
        if self._style.color is not None:
            return
        #
        self._style.cmap = validate_cmap(
            cmap=self._style.cmap,
            column=self._style.column,
            data_df=self._geom_data,
            plotting_backend=backend,
            categorical=categorical,
        )


class ShapesGeomRender(ShapesRenderBase):
    """Class for plotting the shapes as geometries."""

    def _check_discrete(self) -> bool:
        #
        if not self._style.column:
            # no column provided, use default discrete legend
            self._handle_color_defaults("geopandas", categorical=False)
            return ContinuousGeomLegend
        #
        column_data = self._geom_data[self._style.column]
        #
        if (
            self._style.categorical is not False
            and self._style.column is not None
            and (
                self._style.scheme == "quantiles"
                or self._style.categorical
                or _is_discrete(column_data)
            )
        ):
            _column_to_category(self._geom_data, self._style.column)
            self._handle_color_defaults("geopandas")
            return DiscreteGeomLegend
        #
        self._handle_color_defaults("geopandas", categorical=False)
        return ContinuousGeomLegend

    def _legend_defaults(self):
        #
        default_legend_style = self._check_discrete()
        if not self._style.legend:
            return
        legend_kwargs = self._style.legend_kwds
        #
        # for categorical legend
        #
        self._style.legend_kwds = default_legend_style(**legend_kwargs)

    def _column_boundaries(self):
        """Plot boundaries colored by column values.

        list of colors for groups
        Prepare boundary lines with their corresponding colors
        """
        lines = []
        colors = []
        for geom, group in zip(
            self._geom_data.geometry,
            self._geom_data[self._style.column],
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
            cmap=self._style.cmap,
            linewidth=self._style.edgelw,
            zorder=0,
            alpha=self._style.edgealpha + 0.1,
        )
        line_collection.set_array(np.array(colors))
        #
        self.plot_context.ax.add_collection(line_collection)

    def _plot_boundaries(self):
        """Replot the edges to enhance.

        skip if edgecolor is provided or geom is POINT data type
        """
        if self._style.edgecolor or _is_point(self._geom_data):
            return
        #
        if self._style.column:
            self._column_boundaries()
            return
        #
        edge_kwargs = {"alpha": self._style.edgealpha, "lw": self._style.edgelw}
        #
        if self._style.color is not None:
            edge_kwargs["color"] = self._style.color
        else:
            edge_kwargs["cmap"] = self._style.cmap
        #
        self._geom_data.boundary.plot(ax=self.plot_context.ax, **edge_kwargs)

    def render(self) -> None:
        """Plot the geometries on the axis."""
        # if > 5000 points plot the centroids
        if len(
            self._geom_data
        ) > SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD and not _is_point(
            self._geom_data
        ):
            self._geom_data = _geom_to_point(self._geom_data)
        #
        self._style.set_markersize(self._geom_data)
        #
        # scale the geometry if needed
        transform = get_transformation(
            self._geom_data, self.plot_context.context.coordinate_system
        )
        self._geom_data = apply_transform_to_geodataframe(
            self._geom_data, transform
        )
        # set legend defaults
        self._legend_defaults()
        # plot the geometries
        self._geom_data.plot(ax=self.plot_context.ax, **self._style.to_kwargs())
        self._plot_boundaries()


class DataShadeShapesRender(ShapesRenderBase):
    """class for plotting the shapes using datashader."""

    def _check_colors(self, agg):
        """Handle colors and check the data span for datashader."""
        if self._style.cmap is not None:
            cmap = self._style.cmap
            if isinstance(cmap, Colormap):
                masked_data = np.where(~(agg.data == 0), agg.data, np.nan)
                span = np.nanmin(masked_data), np.nanmax(masked_data)
                if span[0] == span[1]:
                    span_error_msg = (
                        f"The span of ds.agg was zero (span: {span}), cannot "
                        "apply cmap. Use a larger scale, listed cmap, or "
                        "backend='geopandas' to plot as geoms."
                    )
                    raise ValueError(span_error_msg)
            self._style.cmap = cmap
            self._style.color_key = cmap

    def transform_geoms(self):
        """Apply coordinate transformation to geometries for datashader."""
        if self._style.column:
            self._geom_data.dropna(subset=[self._style.column], inplace=True)
        #
        self._geom_data = _geom_to_point(self._geom_data)
        #
        transform = get_transformation(
            self._geom_data, self.plot_context.context.coordinate_system
        )
        self._geom_data = apply_transform_to_geodataframe(
            self._geom_data, transform
        )

    def compute_canvas_size(self) -> tuple[int, int]:
        """Dynamically compute the canvas size for Datashader plots.

        Based on the spatial bounds of the data and the scale factor.

        Returns:
            tuple: Plot width and height.
        """
        bounds = self._geom_data.total_bounds  # (minx, miny, maxx, maxy)
        width = int(bounds[2] - bounds[0])
        height = int(bounds[3] - bounds[1])
        limits = np.ceil(
            np.array([width, height]) / self._style.canvas_scaling
        ).astype("int32")
        #
        return limits[0].astype("int32"), limits[1].astype("int32")

    def _datashader_render(self, agg_function: Reduction) -> None:
        """Render the Datashader plot and overlay it on the Matplotlib axis.

        Args:
            agg_function: A Datashader reduction.
            canvas_size: The size of the Datashader canvas to create.
        """
        bbox = self.plot_context.context.bbox
        # Create Datashader canvas and apply aggregation
        width, height = self.compute_canvas_size()
        canvas = ds.Canvas(
            plot_width=width,
            plot_height=height,
            x_range=(bbox.xmin, bbox.xmax),
            y_range=(bbox.ymin, bbox.ymax),
        )
        agg = canvas.points(
            self._geom_data, geometry="geometry", agg=agg_function
        )
        if self._style.spread is not None:
            agg = tf.spread(agg, **asdict(self._style.spread))
        if self._style.dynspread is not None:
            agg = tf.dynspread(agg, **asdict(self._style.dynspread))
        #
        self._check_colors(agg)
        #
        shaded = tf.shade(agg, **self._style.to_kwargs())
        rgba = uint32_to_uint8(shaded.data)
        extent = (bbox.xmin, bbox.xmax, bbox.ymax, bbox.ymin)
        #
        self.plot_context.ax.imshow(
            rgba, alpha=1, extent=extent, origin="upper"
        )
        # handles = [plt.Line2D([0], [0], marker='o', color=color,
        #    linestyle='None', markersize=10)
        #    for color in color_list]
        # labels = groups_list  # Use phenotype labels directly # noqa: ERA001
        # ax.legend(handles, labels, loc='upper right') # noqa: ERA001

    def render(self) -> None:
        """Handle continuous Datashader plots using numerical data."""
        self.transform_geoms()
        #
        agg_function = self._style.get_agg_func(self._geom_data)
        #
        self._handle_color_defaults(
            "datashader", categorical=self._style.cat_type
        )
        #
        self._datashader_render(agg_function)


class ShapesRendererFactory:
    """Factory for resolving style kwargs for shapes plotting.

    Args:
        shapes_handler: ShapesHandler instance to access shape elements.
        plot_context: PlotContext instance with global plotting settings.
        style: Initial ShapeStyle to use as a base for resolving styles.
    """

    def __init__(
        self,
        shapes_handler: ShapesHandler,
        plot_context: PlotContext,
        style: ShapeStyle,
    ):
        self.handler = shapes_handler
        self.plot_context = plot_context
        self._init_style = style
        self.style = style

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
        shape_element = self.handler.get_element(element_id, as_object=False)
        self.style = ShapeStyle.from_element(
            ganno, shape_element, self._init_style, f"{shape_type}_kwargs"
        )

    def _resolve_column(self, shape_type: str) -> None:
        #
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
            if column in ("cellid", "cell_id", "spot_id"):
                column = None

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
        return GeomStyle

    def _resolve_datashader_style(
        self, ganno: GeoDataFrame
    ) -> DataShadeStyle | DiscreteDataShadeStyle:
        """Resolve style for datashader plotting."""
        if not self.style.column:
            return DataShadeStyle
        #
        if self.style.categorical is False or not _is_discrete(
            ganno[self.style.column]
        ):
            return DataShadeStyle
        #
        return DiscreteDataShadeStyle

    def resolve_shape_renderer(
        self, element_id: str, ganno: GeoDataFrame
    ) -> ShapesGeomRender | DataShadeShapesRender | None:
        """Resolve shape key, style, and merged kwargs for one element."""
        shape_clone, shape_type = self._get_shape_key(ganno)
        #
        self._update_shapes_style(element_id, shape_clone, shape_type)
        self._resolve_column(shape_type)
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
        if self.style.backend == "geopandas":
            #
            style_cls = self._resolve_geopandas_style(ganno, shape_type)
            render_cls = ShapesGeomRender
            #
        elif self.style.backend == "datashader":
            #
            style_cls = self._resolve_datashader_style(ganno)
            render_cls = DataShadeShapesRender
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
