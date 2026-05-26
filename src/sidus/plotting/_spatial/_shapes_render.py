"""
Classes for rendering shapes in spatial plots.
"""

from dataclasses import asdict
from typing import Any

import datashader as ds
import datashader.transfer_functions as tf
from datashader.reductions import Reduction
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap
import numpy as np

from sidus.tools._colors import validate_cmap
from sidus.tools.spatial import (
    _is_point,
    _transform_geoms,
    _translate_geoms,
    _geom_to_point,
)
from sidus.tools._utils import _is_discrete, _column_to_category
from sidus.tools.sdata_utils import _get_scaled_bb
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._geoms import (
    ContinuousGeomLegend,
    DiscreteGeomLegend,
    GeomStyle,
    CellsPolygonGeomStyle,
    CellsPointsGeomStyle,
    SpotsGeomStyle,
)
from sidus.plotting._spatial._shade import DataShadeStyle


class ShapesRenderBase:
    """
    Base class for shared methods used when plotting as datashader or as geoms.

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
        #
        ymin, xmin, ymax, xmax = _get_scaled_bb(
            self._style.data,
            plot_context.context.bbox.as_array,
            plot_context.context.coordinate_system,
        )
        self._bb = (xmin, ymin, xmax, ymax)

    def _handle_color_defaults(self, backend, categorical=True) -> None:
        """
        Sets up defaults for the colors of all elements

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
    """
    Class for plotting the shapes as geometries
    """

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
        # if self._fontsize_dict:
        #    legend_kwargs.setdefault(
        #        "fontsize", self._fontsize_dict["xx-small"]
        #    )
        #
        # for categorical legend
        #
        self._style.legend_kwds = default_legend_style(**legend_kwargs)

    def _plot_boundaries(self):
        """
        replot the edges to enhance.

        skip if edgecolor is provided or geom is POINT data type
        """
        if self._style.edgecolor or _is_point(self._geom_data):
            return
        #
        if self._style.column:
            # list of colors for groups
            # Prepare boundary lines with their corresponding colors
            lines = []
            colors = []
            for geom, group in zip(
                self._geom_data.geometry,
                self._geom_data[self._style.column],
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
                unique_groups = sorted(list(set(colors)))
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
        """
        Plot the geometries on the axis.
        """
        # if > 5000 points plot the centroids
        if len(self._geom_data) > 5000:
            self._geom_data = _geom_to_point(self._geom_data)
        # set kwarg defaults
        #
        self._geom_data = _translate_geoms(self._geom_data, self._bb)
        # scale the geometry if needed
        self._geom_data = _transform_geoms(
            self._geom_data, self.plot_context.context.coordinate_system
        )
        # set legend defaults
        self._legend_defaults()
        # plot
        print(self._geom_data.columns)
        print(self._style.to_kwargs())
        self._geom_data.plot(ax=self.plot_context.ax, **self._style.to_kwargs())
        self._plot_boundaries()


class DatashaderShapesRender(ShapesRenderBase):
    """
    class for plotting the shapes using datashader
    """

    def _check_colors(self, agg):
        """Handle colors and check the data span for datashader."""
        if self._style.cmap is not None:
            cmap = self._style.cmap
            if isinstance(cmap, Colormap):
                masked_data = np.where(~(agg.data == 0), agg.data, np.nan)
                span = np.nanmin(masked_data), np.nanmax(masked_data)
                if span[0] == span[1]:
                    raise ValueError(
                        (
                            "The span of ds.agg was zero, cannot apply"
                            + " cmap. Use a larger scale, listed cmap, "
                            + " or as_geometry=True to plot as geoms."
                        )
                    )
            self._style.cmap = cmap
            self._style.color_key = cmap

    def _get_extent_from_canvas(
        self, canvas_size: tuple[int, int]
    ) -> tuple[float, float, float, float]:
        """
        Calculate the extent of the image based on the canvas size and bbox.
        """
        # Translate bounding box based on existing bounds
        if self._bb is not None:
            # bb = get_transformed_aabb(
            #    self._transform.to_affine_matrix(("x", "y"), ("x", "y")),
            #    self._bb,
            # )
            bb = self._bb
        else:
            bb = [0, 0]
        x_offset, y_offset = bb[:2]
        return (
            canvas_size[2][0] - x_offset,
            canvas_size[2][2] - x_offset,
            canvas_size[2][1] - y_offset,
            canvas_size[2][3] - y_offset,
        )

    def _datashader_render(
        self, agg_function: Reduction, canvas_size: tuple[Any]
    ) -> None:
        """
        Render the Datashader plot and overlay it on the Matplotlib axis.

        Args:
            agg_function: A Datashader reduction.
            shade_args: Argument mapping for Datashader `shade`.
        """

        # Create Datashader canvas and apply aggregation
        canvas = ds.Canvas(
            plot_width=canvas_size[0], plot_height=canvas_size[1]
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
        img = shaded.to_pil()
        extent = self._get_extent_from_canvas(canvas_size)
        # Render the image on the Matplotlib axis
        self.plot_context.ax.imshow(img, alpha=1, extent=extent, origin="upper")
        # handles = [plt.Line2D([0], [0], marker='o', color=color,
        #    linestyle='None', markersize=10)
        #    for color in color_list]
        # labels = groups_list  # Use phenotype labels directly
        # ax.legend(handles, labels, loc='upper right')

    def render(self) -> None:
        """
        Handle continuous Datashader plots using numerical data.
        """
        self._geom_data = _transform_geoms(
            self._geom_data, self.plot_context.context.coordinate_system
        )
        #
        column = self._style.column
        #
        if column:
            self._geom_data.dropna(subset=[column], inplace=True)
        #
        self._geom_data = _geom_to_point(self._geom_data)
        # get canvas size and bounds
        canvas_size = self._style.compute_canvas_size(self._geom_data)
        #
        agg_function = self._style.get_agg_func(self._geom_data, column)
        #

        self._handle_color_defaults(
            "datashader", categorical=self._style.cat_type
        )
        #
        self._datashader_render(agg_function, canvas_size)
