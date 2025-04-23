"""
Methods and classes for visualizing shapes
"""

from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Optional, Union, Any

import datashader as ds
import datashader.transfer_functions as tf
from datashader.reductions import Reduction
from geopandas import GeoDataFrame
from matplotlib.pyplot import get_cmap
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import numpy as np
from numpy.random import rand, seed
from pandas import DataFrame, CategoricalDtype
from pandas.api.types import is_integer_dtype, is_string_dtype
from spatialdata.transformations.transformations import Identity
from shapely.affinity import translate, scale

from ..tools.sdata_utils.accessors import ShapesHandler
from .vizimage import ShowImage
from ..shared._docs import _docstring


class ShowShapesBase:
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
        geom_data: GeoDataFrame,
        geom_kwargs: dict[str, Any],
        shape_key: str,
        shapes: ShapesHandler,
        ax,
    ):
        self._geom_data: GeoDataFrame = geom_data
        self._geom_kwargs: dict[str, Any] = geom_kwargs
        self._shape_key: str = shape_key
        self._shapes: ShapesHandler = shapes
        self.ax = ax

    def _is_point(self) -> bool:
        """
        Checks if the geometry column is "Point" or not.
        """
        return self._geom_data["geometry"].geom_type.iloc[0] == "Point"

    def _scale_geoms(self) -> None:
        """
        Applies an affine transformation from the :class:`.ShapesHandler`.

        The affine transformations should usually be applied after updating
        the bounds.
        """
        if not isinstance(self._shapes.transform, Identity):
            aff = self._shapes.transform.to_affine_matrix(
                input_axes=("x", "y"), output_axes=("x", "y")
            )
            self._geom_data["geometry"] = self._geom_data["geometry"].apply(
                lambda geom: scale(
                    geom, xfact=aff[0, 0], yfact=aff[1, 1], origin=(0, 0)
                )
            )

    def _handle_color_defaults(self) -> None:
        """
        Sets up defaults for the colors of all elements

        If 'color' input is passed, will plot colors normally.
        Otherwise use 'tab10' colormap, also enables use of a list of colors.
        """
        #
        # either color or column can be used, color supercedes
        #
        if self._geom_kwargs.get("color"):
            return
        #
        # enable passing a list of colors and converting to listed colormap
        column = self._geom_kwargs.get("column")
        #
        if column:
            self._geom_kwargs.setdefault("cmap", "tab10")
        else:
            seed(0)
            self._geom_kwargs.setdefault("cmap", rand(100, 3).tolist())
        #
        cmap = self._geom_kwargs.get("cmap")
        #
        if isinstance(cmap, (DataFrame, dict)):
            #
            if not column:
                raise ValueError("For cmap mapping column input is needed")
        #
        if isinstance(cmap, DataFrame):
            color_df = cmap.copy()
            color_df["color"] = color_df["color"].str.replace(
                r"FF$", "", regex=True
            )
            color_df = color_df.sort_values(by=column)
            color_list = color_df["color"].tolist()
            group_list = color_df[column].tolist()
            cmap = dict(zip(group_list, color_list))
        #
        self._geom_kwargs["cmap"] = cmap
        #


class ShowGeomShapes(ShowShapesBase):
    """
    Class for plotting the shapes as geometries
    """

    def _handle_color_defaults(self):
        super()._handle_color_defaults()
        # update color mappings
        cmap = self._geom_kwargs.get("cmap")
        # if dictionary, keep only relvant keys then sort them
        if isinstance(cmap, dict):
            valid_keys = [
                key
                for key in cmap.keys()
                if key
                in self._geom_data[self._geom_kwargs.get("column")].unique()
            ]
            cmap = [cmap[i] for i in sorted(valid_keys)]

        #
        if isinstance(cmap, str):
            cmap = get_cmap(self._geom_kwargs["cmap"])
            if len(self._geom_data.index) < len(cmap.colors):
                cmap = list(cmap.colors[: len(self._geom_data.index)])
        #
        if isinstance(cmap, list):
            if isinstance(cmap[0], (tuple, list)) and any(
                x >= 1 for x in cmap[0]
            ):
                cmap = [tuple(np.array(color) / 255) for color in cmap]
            self._geom_kwargs["cmap"] = ListedColormap(cmap)

    def _legend_defaults(self):
        #
        if "legend" not in self._geom_kwargs or not self._geom_kwargs["legend"]:
            return
        #
        if "legend_kwds" in self._geom_kwargs:
            legend_kwargs = dict(self._geom_kwargs["legend_kwds"])
        else:
            legend_kwargs = {}
        #
        # if self._fontsize_dict:
        #    legend_kwargs.setdefault(
        #        "fontsize", self._fontsize_dict["xx-small"]
        #    )
        #
        # for categorical legend
        #
        column_data = self._geom_data[self._geom_kwargs["column"]]
        if "column" in self._geom_kwargs and (
            isinstance(column_data.dtype, CategoricalDtype)
            or is_string_dtype(column_data)
        ):
            legend_kwargs.setdefault("ncols", 1)
            legend_kwargs.setdefault("loc", "center left")
            legend_kwargs.setdefault("bbox_to_anchor", (1, 0.5))
            legend_kwargs.setdefault("framealpha", 0.9)
            legend_kwargs.setdefault("fancybox", True)
            legend_kwargs.setdefault("markerscale", 0.6)
            legend_kwargs.setdefault("fontsize", "xx-small")
            # if (
            #    "labelcolor" not in legend_kwargs
            #    and "cmap" in self._geom_kwargs
            # ):
            #    legend_kwargs["labelcolor"] = self._geom_kwargs["cmap"].colors
        #
        # for numerical legend
        #
        else:
            legend_kwargs.setdefault("fraction", 0.1)
            legend_kwargs.setdefault("shrink", 0.6)
            # legend_kwargs.setdefault("fontsize", "xx-small")
        #
        self._geom_kwargs["legend_kwds"] = legend_kwargs

    def _cells_defaults(self) -> dict:
        """
        Sets up defaults for the cells
        """
        self._handle_color_defaults()
        #
        if self._is_point():
            self._geom_kwargs.setdefault("alpha", 0.75)
            self._geom_kwargs.setdefault("edgecolor", "none")
            self._geom_kwargs.setdefault("lw", 0.25)
            if "radius" in self._geom_data.columns:
                self._geom_kwargs.setdefault(
                    "markersize",
                    self._geom_data["radius"]
                    / self._geom_kwargs.pop("markerscaling", 1),
                )
        else:
            self._geom_kwargs.setdefault("alpha", 0.25)
            self._geom_kwargs.setdefault("lw", 0.45)

    def _spots_defaults(self) -> dict:
        """
        Sets up defaults for shapes that are not cells or annotations.
        """
        self._handle_color_defaults()
        #
        if self._is_point():
            self._geom_kwargs.setdefault("alpha", 0.75)
            self._geom_kwargs.setdefault("edgecolor", "none")
            self._geom_kwargs.setdefault("lw", 0.25)
            if "radius" in self._geom_data.columns:
                self._geom_data["geometry"] = self._geom_data[
                    "geometry"
                ].buffer(
                    self._geom_data.radius
                    * self._geom_kwargs.pop("markerscaling", 1.25)
                )

    def _shapes_defaults(self) -> dict:
        """
        Sets up defaults for shapes that are not cells or annotations.
        """
        self._handle_color_defaults()
        #
        self._geom_kwargs.setdefault("alpha", 0.05)
        self._geom_kwargs.setdefault("lw", 1)

    def _annos_defaults(self) -> dict:
        """
        Sets up defaults for annotation plotting.
        """
        self._shapes_defaults()

    def _plot_boundaries(self):
        """
        replot the edges to enhance.

        skip if edgecolor is provided or geom is POINT data type
        """
        if self._geom_kwargs.get("edgecolor") or self._is_point():
            return
        #
        if self._geom_kwargs.get("column"):
            # list of colors for groups
            # Prepare boundary lines with their corresponding colors
            lines = []
            colors = []
            for geom, group in zip(
                self._geom_data.geometry,
                self._geom_data[self._geom_kwargs.get("column")],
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
                cmap=self._geom_kwargs.get("cmap"),
                linewidth=self._geom_kwargs["lw"],
                zorder=0,
                alpha=0.8,
            )
            line_collection.set_array(np.array(colors))
            #
            self.ax.add_collection(line_collection)
            return
        #
        edge_kwargs = {"alpha": 0.7, "lw": self._geom_kwargs["lw"]}
        #
        if self._geom_kwargs.get("color"):
            edge_kwargs["color"] = self._geom_kwargs["color"]
        else:
            edge_kwargs["cmap"] = self._geom_kwargs["cmap"]
            #
        self._geom_data.boundary.plot(ax=self.ax, **edge_kwargs)

    def plot_geoms(self) -> None:
        """
        Plot the geometries on the axis.
        """
        # if > 5000 points plot the centroids
        if not self._is_point() and len(self._geom_data) > 5000:
            self._geom_data["geometry"] = self._geom_data["geometry"].centroid
        # set kwarg defaults
        getattr(self, f"_{self._shape_key}_defaults")()
        #
        if self._shapes.bb is not None:
            self._geom_data["geometry"] = self._geom_data["geometry"].apply(
                lambda geom: translate(
                    geom, xoff=-self._shapes.bb[0], yoff=-self._shapes.bb[1]
                )
            )
        # scale the geometry if needed
        self._scale_geoms()
        # set legend defaults
        self._legend_defaults()
        # plot
        self._geom_data.plot(ax=self.ax, **self._geom_kwargs)
        self._plot_boundaries()


class ShowDatashaderShapes(ShowShapesBase):
    """
    class for plotting the shapes using datashader
    """

    @staticmethod
    def __is_discrete(series):
        """
        Determine if a pandas Series contains discrete values.

        From ChatGPT
        """
        # Check if the column is of integer type or has few unique values
        # relative to the length

        # A column is considered discrete if it's categorical, integer,
        # or has a small number of unique values
        #
        if (
            isinstance(series.dtype, CategoricalDtype)
            or is_string_dtype(series)
            or is_integer_dtype(series)
            or series.nunique() < 50
        ):
            return True
        return False

    def _handle_color_defaults(self):
        super()._handle_color_defaults()
        if "cmap" in self._geom_kwargs and isinstance(
            self._geom_kwargs.get("cmap"), str
        ):
            self._geom_kwargs["cmap"] = get_cmap(self._geom_kwargs.get("cmap"))

    def _compute_canvas_size(
        self,
    ) -> tuple[int, int, tuple[float, float, float, float]]:
        """
        Dynamically compute the canvas size for Datashader plots.


        Returns:
            tuple: Plot width, height, and original bounds of the data.
        """
        canvas_scale = self._geom_kwargs.get("scale", 128)
        #
        bounds = self._geom_data.total_bounds  # [xmin, ymin, xmax, ymax]
        spatial_width = bounds[2] - bounds[0]
        spatial_height = bounds[3] - bounds[1]
        #
        limits = np.squeeze(
            np.array([spatial_width, spatial_height]) / canvas_scale
        )
        bins = (
            (np.floor(limits / (canvas_scale / 2)) + 1) * (canvas_scale / 2)
        ).astype("int32")
        return bins[1], bins[0], bounds

    def _datashader_render(
        self,
        agg_function: Reduction,
        shade_args: dict[str, Any],
        canvas_size: tuple[Any],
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

        if self._geom_kwargs.get("spread"):
            agg = tf.spread(agg, px=self._geom_kwargs["spread"])

        if self._geom_kwargs.get("dynspread"):
            agg = tf.dynspread(agg, threshold=self._geom_kwargs["dynspread"])

        # Apply shading
        shaded = tf.shade(agg, **shade_args)
        img = shaded.to_pil()

        # Translate bounding box based on existing bounds
        x_offset = self._shapes.bb[0] if self._shapes.bb else 0
        y_offset = self._shapes.bb[1] if self._shapes.bb else 0
        extent = (
            canvas_size[2][0] - x_offset,
            canvas_size[2][2] - x_offset,
            canvas_size[2][1] - y_offset,
            canvas_size[2][3] - y_offset,
        )
        # Render the image on the Matplotlib axis
        self.ax.imshow(img, alpha=1, extent=extent, origin="upper")
        # handles = [plt.Line2D([0], [0], marker='o', color=color,
        #    linestyle='None', markersize=10)
        #    for color in color_list]
        # labels = groups_list  # Use phenotype labels directly
        # ax.legend(handles, labels, loc='upper right')

    def _datashader_discrete(
        self, canvas_size: tuple[Any], column: str
    ) -> None:
        """
        Handle discrete Datashader plots using categorical data.
        """
        # self._geom_data.dropna(subset=[column], inplace=True) # redundant?
        column_data = self._geom_data[column]
        #
        if not isinstance(column_data.dtype, CategoricalDtype):
            self._geom_data[column] = column_data.astype("category")
        agg_function = self._geom_kwargs.get("agg", ds.by(column, ds.count()))
        #
        cmap = self._geom_kwargs.get("cmap")
        if isinstance(cmap, ListedColormap):
            cmap = [tuple(255 * np.array(color)) for color in cmap.colors]
        if isinstance(cmap, list) and isinstance(cmap[0], list):
            if all(x <= 1 for x in cmap[0]):
                cmap = [tuple(255 * np.array(color)) for color in cmap]
            else:
                cmap = [tuple(color) for color in cmap]
        #
        shade_args = {
            "color_key": cmap,
            "cmap": cmap,
            "rescale_discrete_levels": self._geom_kwargs.get(
                "rescale_discrete_levels", True
            ),
            "color_baseline": self._geom_kwargs.get("color_baseline", 0),
            "min_alpha": self._geom_kwargs.get("min_alpha", 125),
        }
        #
        for shade_arg in ["how", "alpha", "span", "name"]:
            if self._geom_kwargs.get(shade_arg):
                shade_args[shade_arg] = self._geom_kwargs.get(shade_arg)
        #
        self._datashader_render(agg_function, shade_args, canvas_size)

    def _datashader_continuous(
        self, canvas_size: tuple[Any], column: str = None
    ) -> None:
        """
        Handle continuous Datashader plots using numerical data.
        """
        if column:
            agg_function = self._geom_kwargs.get("agg", ds.mean(column))
        else:
            agg_function = ds.count()
        #
        cmap = self._geom_kwargs.get("cmap")
        if isinstance(cmap, list) and isinstance(cmap[0], list):
            if all(x <= 1 for x in cmap[0]):
                cmap = [tuple(255 * np.array(color)) for color in cmap]
            else:
                cmap = [tuple(color) for color in cmap]
        shade_args = {"cmap": cmap}
        for shade_arg in ["how", "alpha", "min_alpha", "span", "name"]:
            if self._geom_kwargs.get(shade_arg):
                shade_args[shade_arg] = self._geom_kwargs.get(shade_arg)
        #
        self._datashader_render(agg_function, shade_args, canvas_size)

    def plot_datashader(self) -> None:
        """
        Determine whether to plot discrete or continuous data with Datashader.

        Here we get the column to color on, drop "na" from the column,
        if the data type is not point we plot the centriods, convert string
        color maps to matplotlib colormaps, then render separately for
        discrete or continous. Handles cases where the column is not provided
        by defaulting to count-based aggregation and a default color map.
        """
        #
        self._scale_geoms()
        canvas_size = self._compute_canvas_size()
        #
        column = self._geom_kwargs.get("column")
        #
        if column:
            self._geom_data.dropna(subset=[column], inplace=True)
        #
        if not self._is_point():
            self._geom_data["geometry"] = self._geom_data["geometry"].centroid
        #
        self._handle_color_defaults()
        #
        if not column:
            self._datashader_continuous(canvas_size)
            return
        if self.__is_discrete(self._geom_data[column]):
            self._datashader_discrete(canvas_size, column)
        else:
            self._datashader_continuous(canvas_size, column)


@_docstring.interpd
class ShowShapes(ShowImage):
    """
    Class for plotting the shapes over the images.

    This class overlays geometric shapes stored in `shapes` elements onto
    images for visualization. It supports filtering, coloring, and
    customization through various inputs and plotting configurations.

    By default, all geometries for the provided `sampleid` are concatenated
    and plotted. Specific elements can be targeted using `shapes_element_id`.
    Additionally, a `column` can be specified for coloring the geometries,
    with optional filtering.

    Features:
        - Basic plotting is performed by :meth:`geopandas.GeoDataFrame.plot`,
          arguments are passed to :meth:`geopandas.GeoDataFrame.plot` with
          ``shapes_kwargs``.
        - Support for large datasets via Datashader (geometries > 5000). To
          force plotting as a geometry specify `"as_geometry": True` to
          `shapes_kwargs`.
        - Customizable coloring and alpha transparency for geometries.
        - Defaults tailored for points, boundaries, and annotations.
        - For non "Point" geometries, if no "edgecolor" is provided then
          boundaries are replotted for clarity with an "alpha" of 0.7 and
          "lw" from ``shapes_kwargs``.

    Args:
        %(ShowImage:args)s
        shapes_element_id: Specifies the element or list of elements in
            :attr:`~spatialdata.SpatialData.shapes` to plot. If ``None``, all
            shapes for the given `sampleid` are plotted. Can also accept a
            :class:`~geopandas.GeoDataFrame`.
        column: Column name for coloring geometries. Can also be a mapping
            where keys are column names and values are a single or
            list/tuple of value(s) to filter the column on. Defaults to None.
            Valid columns are a column in the ``shapes`` element, a column in
            the ``obs`` field of a ``table`` element, or a row index in the
            ``var`` field of a ``table`` element. In theory multiple mappings
            could be passed, however only a single filter has been tested.
        table_name: Name of the table used for lookups when `column` is
            provided. Defaults to None and a lookup is attemtped.
        shapes_kwargs: Keyword arguments for customizing shapes' plot styles,
            passed to :meth:`geopandas.GeoDataFrame.plot` or datashader.
            Defaults to an empty mapping. To specify arguments
            separately for cells pass a "cells_kwargs" mapping to the
            variable (will use the regular mapping if not provided).
        **kwargs: Keyword arguments for :class:`.ShowImage`.

    .. seealso::

        :meth:`geopandas.GeoDataFrame.plot`:
            - For details related to the ``shapes_kwargs``
        :class:`.ShowImage`
            - For additional details on plotting image elements.

    Color Logic:
        - By default each geometery is randomly colored.
        - A ``color`` argument is passed to ``shapes_kwargs``, revert to
          :meth:`geopandas.GeoDataFrame.plot` behavior (note that this
          overides other coloring mechanisms and cannot be used with a
          ``column`` argument).
        - A ``column`` argument is passed, use provided ``cmap`` and
          "tab10" by default.
        - A ``cmap`` can be passed to ``shapes_kwargs`` as:
            - a list of colors
            - a valid color map
            - the name of a valid ``matplotlib``
            - a mapping with keys for ``column`` categories and values
              specifying the colors
            - a :class:`~pandas.DataFrame` with a color column and a column
              the same name as ``column`` input for the categories.

    Cell Defaults:
        - Can be supplied separately as a ``cells_kwargs`` mapping to
          ``shapes_kwargs``, otherwise just uses the ``shapes_kwargs``.
        - For points the following are set; alpha to 0.75, edgecolor to "none",
          lw to 0.25, radius to use radius column
        - For boundaries the following are set; alpha to 0.25 and lw to 0.45

    Shapes & Annotations Defaults:
        - alpha is set to 0.05 and lw to 0.4
        - By default color annotations on the "lname" column.
    """

    PLOT_PARENT = "SHAPES"

    def __init__(
        self,
        *args,
        shapes_element_id: Optional[Union[str, list[str], GeoDataFrame]] = None,
        column: Union[str, Mapping[str, Any]] = None,
        groups: Mapping[str, Any] = MappingProxyType({}),
        table_name: Optional[str] = None,
        shapes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #
        self._get_shapes(shapes_element_id, column, groups, table_name)
        self.__shapes_kwargs = dict(shapes_kwargs)
        self.__axes_defaults()
        self.__sort_shapes()

    def _get_shapes(self, shapes_element_id, column, groups, table_name):
        #
        self.__shapes = ShapesHandler(
            self.sdata,
            sampleid=self._sampleid,
            bb=self._img.bb,
            coordinate_system=self._img.coordinate_system,
            element_id=shapes_element_id,
            column=column,
            groups=groups,
            table_name=table_name,
        )
        #
        self._shapes_data = self.__shapes.get_shapes()

    def __axes_defaults(self):
        """ """
        # if self.PLOT_PARENT == "RATIOHEATMAP":
        #    return
        #
        title = None
        if self._sampleid is not None:
            title = f"Sample ID: {self._sampleid}"
        #
        shape_label = self.__shapes.shape_label()
        if shape_label is not None:
            if title is not None:
                title = "\n".join((title, shape_label))
            else:
                title = shape_label
        self._axes_kwargs.setdefault("title", title)

    def __sort_shapes(self):
        """
        Separates cells and annotation geometries.

        Cell geometeries are identified by having a "cellid" column and
        annotations by having a "lname" column.
        """
        self._annos_data = None
        self._cells_data = None
        self._spots_data = None
        #
        if self._shapes_data is None:
            return
        #
        isnull_cols = []
        #
        if "lname" in self._shapes_data.columns:
            self._annos_data = self._shapes_data[
                self._shapes_data["lname"].notna()
            ].copy()
            isnull_cols.append("lname")
        #
        if "cellid" in self._shapes_data.columns:
            self._cells_data = self._shapes_data[
                self._shapes_data["cellid"].notna()
            ].copy()
            isnull_cols.append("cellid")
        #
        if "spot_id" in self._shapes_data.columns:
            self._spots_data = self._shapes_data[
                self._shapes_data["spot_id"].notna()
            ].copy()
            isnull_cols.append("spot_id")
        #
        self._shapes_data = self._shapes_data[
            self._shapes_data[isnull_cols].isna().all(axis=1)
        ].copy()
        #

    def _plot_shape(self, geom_data: GeoDataFrame, shape_key: str) -> None:
        """
        Plot a single geometry dataset.

        Args:
            geom_data: Data to plot.
            shape_key: Shape type to plot (annos, cells, shapes, spots).
        """
        if geom_data is None or geom_data.empty:
            return
        #
        geom_kwargs = self.__shapes_kwargs.pop(
            f"{shape_key}_kwargs", deepcopy(self.__shapes_kwargs)
        )
        #
        if (
            shape_key == "annos"
            and "color" not in geom_kwargs
            and self.__shapes.column is None
        ):
            geom_kwargs.setdefault("column", "lname")
        #
        geom_kwargs.setdefault("column", self.__shapes.column)
        #
        if not geom_kwargs.pop("as_datashader", False) and (
            geom_kwargs.pop("as_geometry", False) or len(geom_data) <= 10000
        ):
            ShowGeomShapes(
                geom_data, geom_kwargs, shape_key, self.__shapes, self.ax
            ).plot_geoms()
        else:
            ShowDatashaderShapes(
                geom_data, geom_kwargs, shape_key, self.__shapes, self.ax
            ).plot_datashader()

    def show(self):
        """
        Display the shapes over the image.

        Plots shapes, cells, and annotations using the specified configurations.
        """
        super().show()
        for key in ["cells", "spots", "shapes", "annos"]:
            self._plot_shape(getattr(self, f"_{key}_data", None), key)
        #
        self.ax.set(**self._axes_kwargs)
        self._handle_fonts()
