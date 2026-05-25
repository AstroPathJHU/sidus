"""
Methods and classes for visualizing shapes
"""

from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from types import MappingProxyType
from typing import Any

import datashader as ds
import datashader.transfer_functions as tf
from datashader.reductions import Reduction
from geopandas import GeoDataFrame
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap
import numpy as np
from pandas import CategoricalDtype

from sidus.plotting.viz_image import ShowImage
from sidus.shared._constants import ShowShapesOptions
from sidus.tools._colors import validate_cmap
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.spatial import (
    _is_point,
    _transform_geoms,
    _translate_geoms,
    _geom_to_point,
)
from sidus.tools._utils import (
    _is_discrete,
    _column_to_category,
    _update_dict_with_defaults,
    _get_std_title,
)
from sidus.tools.elements._resolver_utils import TargetConfig
from sidus.tools.sdata_utils import _get_scaled_bb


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
        ax,
        coordinate_system,
        bb: tuple[float, float, float, float] = None,
    ):
        self._geom_data: GeoDataFrame = geom_data
        self._geom_kwargs: dict[str, Any] = geom_kwargs
        self._shape_key: str = shape_key
        self._coordinate_system = coordinate_system
        ymin, xmin, ymax, xmax = _get_scaled_bb(
            geom_data, bb, self._coordinate_system
        )
        self._bb = (xmin, ymin, xmax, ymax)
        self.ax = ax

    def _handle_color_defaults(self, backend, categorical=True) -> None:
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
        self._geom_kwargs["cmap"] = validate_cmap(
            cmap=self._geom_kwargs.get("cmap"),
            column=self._geom_kwargs.get("column"),
            data_df=self._geom_data,
            plotting_backend=backend,
            categorical=categorical,
        )


class ShowGeomShapes(ShowShapesBase):
    """
    Class for plotting the shapes as geometries
    """

    def _check_discrete(self) -> bool:
        #
        if not self._geom_kwargs.get("column"):
            # no column provided, use default discrete legend
            self._handle_color_defaults("geopandas", categorical=False)
            return ShowShapesOptions.CONTINOUS_GEO_LEGEND.copy()
        #
        column_data = self._geom_data[self._geom_kwargs["column"]]
        #
        enforce_continuous = (
            "categorical" in self._geom_kwargs
            and not self._geom_kwargs["categorical"]
        )
        #
        if (
            not enforce_continuous
            and "column" in self._geom_kwargs
            and (
                self._geom_kwargs.get("scheme", None) == "quantiles"
                or self._geom_kwargs.get("categorical", False)
                or _is_discrete(column_data)
            )
        ):
            _column_to_category(self._geom_data, self._geom_kwargs["column"])
            self._handle_color_defaults("geopandas")
            return ShowShapesOptions.DISCRETE_GEO_LEGEND.copy()
        #
        self._handle_color_defaults("geopandas", categorical=False)
        return ShowShapesOptions.CONTINOUS_GEO_LEGEND.copy()

    def _legend_defaults(self):
        #
        defaults = self._check_discrete()
        if not self._geom_kwargs.get("legend", False):
            return
        legend_kwargs = dict(self._geom_kwargs.get("legend_kwds", {}))
        #
        # if self._fontsize_dict:
        #    legend_kwargs.setdefault(
        #        "fontsize", self._fontsize_dict["xx-small"]
        #    )
        #
        # for categorical legend
        #
        for k, v in defaults.items():
            legend_kwargs.setdefault(k, v)
        self._geom_kwargs["legend_kwds"] = legend_kwargs

    def _set_geom_kwarg_defaults(self, defaults: dict) -> None:
        """
        Sets up defaults for the geometry kwargs.

        Args:
            defaults: Defaults to set.
        """
        for k, v in defaults.items():
            self._geom_kwargs.setdefault(k, v)

    def _cells_defaults(self) -> dict:
        """
        Sets up defaults for the cells
        """
        if not _is_point(self._geom_data):
            defaults = ShowShapesOptions.GEOM_CELLS_POLY.copy()
        else:
            defaults = ShowShapesOptions.GEOM_CELLS_POINTS.copy()
            if "radius" in self._geom_data.columns:
                self._geom_kwargs.setdefault(
                    "markersize",
                    self._geom_data["radius"]
                    * self._geom_kwargs.pop("markerscaling", 1),
                )
            else:
                self._geom_kwargs.setdefault(
                    "markersize", 5 * self._geom_kwargs.pop("markerscaling", 1)
                )
        #
        self._set_geom_kwarg_defaults(defaults)

    def _spots_defaults(self) -> dict:
        """
        Sets up defaults for shapes that are not cells or annotations.
        """
        if _is_point(self._geom_data):
            self._set_geom_kwarg_defaults(
                ShowShapesOptions.GEOM_CELLS_POINTS.copy()
            )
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
        self._set_geom_kwarg_defaults(ShowShapesOptions.GEOM_SHAPES.copy())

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
        if self._geom_kwargs.get("edgecolor") or _is_point(self._geom_data):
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
        if "color" in self._geom_kwargs:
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
        if len(self._geom_data) > 5000:
            self._geom_data = _geom_to_point(self._geom_data)
        # set kwarg defaults
        getattr(self, f"_{self._shape_key}_defaults")()
        #
        self._geom_data = _translate_geoms(self._geom_data, self._bb)
        # scale the geometry if needed
        self._geom_data = _transform_geoms(
            self._geom_data, self._coordinate_system
        )
        # set legend defaults
        self._legend_defaults()
        # plot
        self._geom_data.plot(ax=self.ax, **self._geom_kwargs)
        self._plot_boundaries()


class ShowDatashaderShapes(ShowShapesBase):
    """
    class for plotting the shapes using datashader
    """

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
        # limits = np.squeeze(
        #    np.array([spatial_width, spatial_height]) / canvas_scale
        # )
        # bins = (
        #    (np.floor(limits / (canvas_scale / 2)) + 1) * (canvas_scale / 2)
        # ).astype("int32")
        limits = np.ceil(
            np.array([spatial_width, spatial_height]) / canvas_scale
        ).astype("int32")
        #
        return limits[1].astype("int32"), limits[0].astype("int32"), bounds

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
        if "spread" in self._geom_kwargs:
            s_args = _update_dict_with_defaults(
                self._geom_kwargs, ShowShapesOptions.DATASHADE_SPREAD.copy()
            )
            agg = tf.spread(agg, *s_args.values())
        if "dynspread" in self._geom_kwargs:
            ds_args = _update_dict_with_defaults(
                self._geom_kwargs, ShowShapesOptions.DATASHADE_DYNSPREAD.copy()
            )
            agg = tf.dynspread(agg, *ds_args.values())
        # Apply shading
        shade_args = _update_dict_with_defaults(self._geom_kwargs, shade_args)
        #
        if shade_args["alpha"] < 1.0:
            shade_args["alpha"] = int(shade_args["alpha"] * 255)

        #
        if "cmap" in self._geom_kwargs:
            cmap = self._geom_kwargs["cmap"]
            print(isinstance(cmap, Colormap))
            if isinstance(cmap, Colormap):
                masked_data = np.where(~(agg.data == 0), agg.data, np.nan)
                span = np.nanmin(masked_data), np.nanmax(masked_data)
                print(span)
                if span[0] == span[1]:
                    raise ValueError(
                        (
                            "The span of ds.agg was zero, cannot apply"
                            + " cmap. Use a larger scale, listed cmap, "
                            + " or as_geometry=True to plot as geoms."
                        )
                    )
            shade_args["cmap"] = cmap
            shade_args["color_key"] = cmap
        #
        shaded = tf.shade(agg, **shade_args)
        img = shaded.to_pil()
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
        self._handle_color_defaults("datashader")
        shade_args = ShowShapesOptions.DATASHADE_DISCRETE.copy()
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
        self._handle_color_defaults("datashader", categorical=False)
        #
        shade_args = ShowShapesOptions.DATASHADE.copy()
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
        self._geom_data = _transform_geoms(
            self._geom_data, self._coordinate_system
        )
        canvas_size = self._compute_canvas_size()
        #
        column = self._geom_kwargs.get("column")
        #
        if column:
            self._geom_data.dropna(subset=[column], inplace=True)
        #
        self._geom_data = _geom_to_point(self._geom_data)
        #
        if not column:
            self._datashader_continuous(canvas_size)
            return
        #
        enforce_continuous = (
            "categorical" in self._geom_kwargs
            and not self._geom_kwargs["categorical"]
        )
        #
        if enforce_continuous or not _is_discrete(self._geom_data[column]):
            self._datashader_continuous(canvas_size, column)
        else:
            self._datashader_discrete(canvas_size, column)


class ShowShapes(ShowImage):
    """
    Class for plotting the shapes with or without the images.

    This class overlays geometric shapes stored in ``shapes`` elements
    of a :class:`~spatialdata.SpatialData` instance, optionally over
    ``images`` elements for visualization. It supports filtering, coloring, and
    customization through various inputs and plotting configurations.

    By default, all geometries for the provided ``sampleid`` are concatenated
    and plotted. Specific elements can be targeted using ``shapes_element_id``.
    Additionally, a ``column`` can be specified for coloring the geometries,
    with optional filtering.

    Features:
        - Basic plotting is performed by :meth:`geopandas.GeoDataFrame.plot`,
          arguments are passed to :meth:`geopandas.GeoDataFrame.plot` with
          ``shapes_kwargs``.
        - Support for large datasets via Datashader (geometries > 5000). To
          force plotting as a geometry specify `"as_geometry": True` to
          `shapes_kwargs`.
        - For non "Point" geometries, if no "edgecolor" is provided then
          boundaries are replotted for clarity with an "alpha" of 0.7 and
          "lw" from ``shapes_kwargs``.

    Args:
        shapes_element_id: Specifies the element or list of elements in
            :attr:`~spatialdata.SpatialData.shapes` to plot. If ``None``, all
            shapes for the given ``sampleid`` are plotted. Can also accept a
            :class:`~geopandas.GeoDataFrame`.
        column: Column name for coloring geometries, should be
            a column(s) in the :attr:`~spatialdata.SpatialData.shapes`
            element(s) or in a related :attr:`~spatialdata.SpatialData.tables`
            element. Valid elements are "obs", "var" (with "vals" or
            "var_column"), "obsm" (use ":" to separate awkward array fields
            for indexing).  A ``list`` can be passed for multiple ``shapes``
            elements. Can also be a mapping where keys are column names and
            values are keyword arguments for accessing the table. Accepted
            keys include "table_name" (specifies a ``tables`` to use), "layer"
            (specifies a ``layer`` or ``obsm`` representation to use for the
            data), "var_column" (specifies the a column in ``var`` to search
            for the ``column`` key(s)). e.g.
            ``{"phenotype": {"table_name": "sample_1", "layer": "leiden"}}``
        groups: A mapping specifying column names to values for filtering
            ``shapes`` before plotting. Use a list of mappings for multiple
            ``shapes``, each mapping is combined as a single filter. The keys
            should be column names in :attr:`~spatialdata.SpatialData.shapes`
            element(s) or in a related :attr:`~spatialdata.SpatialData.tables`
            element. Only "obs" categorical groups are currently supported.
            Values should
            be the values to filter on or keyword arguments for accessing the
            table (similar to ``column`` above). In this case use either "vals"
            or the column name as the key for the values to filter on. e.g.
            ``{"phenotype": {"table_name": "sample_1", "vals": "CD8"}}`` or
            ``{"phenotype": {"table_name": "sample_1", "phenotype": "CD8"}}``.
        shapes_kwargs: Keyword arguments for customizing ``shapes`` plotting.
            These are passed to :meth:`geopandas.GeoDataFrame.plot` or
            datashader.  Arguments can be specified separately to sub-mappings
            for  ``shapes`` with the following special columns (mapping keys);
            "cell_id" or "cellid" ("cells_kwargs"), "spot_id" ("spots_kwargs"),
            and "lname" ("annos_kwargs"). Reverts to the base mapping if not
            provided. Additional keywords include "as_geometry" (bool),
            "as_datashader" (bool), "categorical" (bool), "cmap"
            (see details below), arguments for datashader spread and dynspread
            should be passed prefixed with the respective function name
            (e.g. "spread" or "dynspread"), and "markerscaling" for scaling
            "cells" when plotting as points. See the tutorials linked below for
            examples.
        **kwargs: Keyword arguments for :class:`.ShowImage`.

    .. seealso::

        :meth:`geopandas.GeoDataFrame.plot`:
            - For details related to the ``shapes_kwargs``
        :class:`.ShowImage`
            - For additional details on plotting image elements.

    .. note::

        The ``shapes`` colors are based on the ``column`` input. By default
        ``shapes`` with the column "lname" are colored by that column,
        otherwise ``shapes`` are colored randomly. Passing a ``color`` to
        ``shapes_kwargs`` overrides the use of the ``column`` input, reflecting
        the default  :meth:`geopandas.GeoDataFrame.plot` behavior. When
        using the ``color`` argument ensure that the column is present in the
        ``shapes`` element to plot.

    Colormaps can be passed as a ``cmap`` to ``shapes_kwargs`` as:
        - a list of colors
        - a valid color map
        - the name of a valid ``matplotlib`` colormap
        - a mapping with keys for ``column`` categories and values
            specifying the colors
        - a :class:`~pandas.DataFrame` with a color column and a column
            the same name as ``column`` input for the categories.

    Cell Defaults:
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
        shapes_element_id: str | GeoDataFrame | list | None = None,
        column: str | Mapping[str, Any] | list | None = None,
        groups: str | Mapping[str, Any] | list | None = None,
        shapes_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        super().__init__(
            *args,
            shapes_element_id=shapes_element_id,
            column=column,
            groups=groups,
            **kwargs,
        )
        #
        self._shapes_kwargs = dict(shapes_kwargs)
        if not self.ehandler.shapes:
            raise ValueError(
                f"No shapes found for requested ids: {shapes_element_id}. "
                "Please verify input data, sampleid, and shapes_element_id "
                "parameters."
            )
        self._axes_shape_defaults()

    def _get_filter_label(self, filter_dict: dict[str, TargetConfig]) -> str:
        #
        column, column_values = next(iter(filter_dict.items()))
        sub_values = column_values.vals
        #
        if sub_values is None:
            return str(column)
        #
        if isinstance(sub_values, (list, tuple)):
            values_str = ", ".join(map(str, sub_values))
        else:
            values_str = str(sub_values)
        #
        return f"{column}: {values_str}"

    def _axes_shape_defaults(self):
        """ """
        # if self.PLOT_PARENT == "RATIOHEATMAP":
        #    return
        #
        plot_name = []
        elements = self.ehandler.shapes.get_elements(as_objects=False)
        #
        for element in elements:
            #
            column = element.column
            groups = element.groups
            #
            ganno_label = _get_std_title(element.element_id)
            #
            if column and next(iter(column.keys())) is not None:
                column_label = _get_std_title(self._get_filter_label(column))
                ganno_label += f" -\n color by: {column_label}"
            #
            if groups:
                ganno_label += "; filtered on: "
                filter_labels = []
                for group_key, group_val in groups.items():
                    filter_labels.append(
                        self._get_filter_label({group_key: group_val})
                    )
                ganno_label += _get_std_title("; ".join(filter_labels))
            #
            plot_name.append(ganno_label)
        #
        if not plot_name and self.ehandler.samples is not None:
            plot_name.append(f"Sample ID: {self.ehandler.samples}")
        #
        if plot_name:
            title = "\n".join(plot_name)
        else:
            title = None
        self._axes_kwargs.setdefault("title", title)

    def _get_shape_key(self, ganno: GeoDataFrame) -> str:
        """
        Separates cells and annotation geometries.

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

    def _plot_shape(
        self, geom_spec: ShapesElement, geom_data: GeoDataFrame
    ) -> None:
        """
        Plot a single geometry dataset.

        Args:
            geom_data: Data to plot.
        """
        if geom_data is None or geom_data.empty:
            return
        #
        geom_data, shape_key = self._get_shape_key(geom_data)
        #
        geom_kwargs = self._shapes_kwargs.pop(
            f"{shape_key}_kwargs", deepcopy(self._shapes_kwargs)
        )
        #
        column = None
        column_filter = geom_spec.column
        #
        if column_filter:
            column = next(iter(column_filter.keys()))
            if column in ("cellid", "cell_id", "spot_id"):
                column = None
        #
        if (
            shape_key == "annos"
            and "color" not in geom_kwargs
            and column is None
        ):
            geom_kwargs.setdefault("column", "lname")
        #
        geom_kwargs.setdefault("column", column)
        # if column check if all values are null and return if so
        if geom_kwargs.get("column") is not None:
            if geom_data[geom_kwargs["column"]].isnull().all():
                return
        #
        bbox = self.ehandler.shapes.context.bbox
        if bbox is not None:
            bbox = bbox.as_array
        if not geom_kwargs.pop("as_datashader", False) and (
            geom_kwargs.pop("as_geometry", False) or len(geom_data) <= 10000
        ):
            ShowGeomShapes(
                geom_data=geom_data,
                geom_kwargs=geom_kwargs,
                shape_key=shape_key,
                ax=self.ax,
                coordinate_system=self.ehandler.coordinate_system,
                bb=bbox,
            ).plot_geoms()
        else:
            ShowDatashaderShapes(
                geom_data=geom_data,
                geom_kwargs=geom_kwargs,
                shape_key=shape_key,
                ax=self.ax,
                coordinate_system=self.ehandler.coordinate_system,
                bb=bbox,
            ).plot_datashader()

    def show(self):
        """
        Display the shapes over the image.

        Plots shapes, cells, and annotations using the specified configurations.
        """
        shapes_data = self.ehandler.shapes.get_shapes()
        #
        super().show()
        #
        for element_id, geom_data in shapes_data.items():
            geom_spec = self.ehandler.shapes.get_element(
                element_id=element_id, as_object=False
            )
            self._plot_shape(geom_spec, geom_data)
        #
        self.ax.set(**self._axes_kwargs)
        self._handle_fonts()
