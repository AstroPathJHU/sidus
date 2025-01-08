"""
Methods and classes for visualizing shapes
"""

from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Optional, Union, Any

import datashader as ds
import datashader.transfer_functions as tf
from geopandas import GeoDataFrame
from matplotlib.pyplot import get_cmap
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from numpy import array, squeeze, floor
from numpy.random import rand, seed
from pandas import concat, DataFrame, CategoricalDtype
from pandas.api.types import is_integer_dtype, is_string_dtype
from scipy.sparse import issparse
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from spatialdata.transformations.transformations import Identity as sd_ident
from shapely.affinity import translate, scale
from shapely.geometry import box


from .vizimage import ShowImage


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
            - For additional details on plotting elements.
        Examples of plotting the elements:
            - :ref:`show_cells_example`
            - :ref:`show_annotations_example`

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

    PLOT_PARENT = "SPOTS"

    def __init__(
        self,
        *args,
        shapes_element_id: Optional[Union[str, list[str], GeoDataFrame]] = None,
        column: Union[str, Mapping[str, Any]] = None,
        table_name: Optional[str] = None,
        shapes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #
        self._shape_filter = self._process_column_input(column)
        self._table_name = table_name
        self._shapes_data = None
        self._shape_transform = sd_ident()
        self.__shapes_kwargs = dict(shapes_kwargs)
        self.__axes_defaults()
        self.__get_shapes(shapes_element_id=shapes_element_id)
        self._handle_shape_filter_input()
        self.__sort_shapes()

    def _process_column_input(self, column):
        """
        Process the `column` input into a consistent format.

        Args:
            column: Column for filtering or coloring geometries.

        Returns:
            Mapping[str, Any]: Standardized column mapping.
        """
        if column is None:
            self._column = None
            return None
        if isinstance(column, str):
            self._column = column
            return {column: None}
        if isinstance(column, Mapping):
            self._column = next(iter(column))
            return column
        raise ValueError("`column` must be a string or a mapping.")

    def __axes_defaults(self):
        """ """
        # if self.PLOT_PARENT == "RATIOHEATMAP":
        #    return
        #
        if "title" not in self._axes_kwargs:
            #
            if self._shape_filter is not None:
                #
                filter_values = self._shape_filter[self._column]
                #
                if filter_values is None:
                    col_name = self._column.replace("_", " ")
                else:
                    if isinstance(filter_values, str):
                        filter_strings = filter_values
                    else:
                        filter_strings = ",".join(filter_values)
                    col_name = f"{self._column}: {filter_strings}"
                    #
                if isinstance(col_name, str):
                    col_name = col_name.replace("_", " ")
                #
                self._axes_kwargs["title"] = (
                    f"Sample ID: {self._sampleid}\n{col_name}"
                )
            else:
                self._axes_kwargs["title"] = f"Sample ID: {self._sampleid}"

    def __get_shape_transform(self, element_id):
        transforms = get_transformation(
            self.spatial.sdata[element_id], get_all=True
        )
        if self._coordinate_system is not None:
            self._shape_transform = transforms[self._coordinate_system]
        else:
            self._shape_transform = transforms["global"]
        #

    def __get_shapes(
        self,
        shapes_element_id: Optional[Union[str, list[str], GeoDataFrame]],
    ):
        """
        Retrieve and consolidate the shapes for plotting.

        Args:
            shapes_element_id:
                Shape elements to retrieve. If None, fetches all shapes for
                the provided `sampleid`.
        """
        #
        ganno = None
        #
        if shapes_element_id is None:
            # if not shapes element plot all shapes for the sampleid
            if self._sampleid is None:
                raise ValueError(
                    "shapes_element_id or sampleid input must be provided"
                )
            shape_keys = self.spatial.lookup_element(
                self.spatial.sdata.shapes, "", self._sampleid
            )
        elif isinstance(shapes_element_id, list):
            # a list of shape tables to use
            shape_keys = shapes_element_id
        elif isinstance(shapes_element_id, GeoDataFrame):
            # a geodataframe is passed to plot
            ganno = shapes_element_id
            shape_keys = []
        else:  # a single shape element is passed
            shape_keys = [shapes_element_id]
        #
        if len(shape_keys) > 0:
            # combine all of the shapes to plot into a single geodataframe
            ganno = concat(
                [
                    self.spatial.sdata.shapes[shape_key]
                    for shape_key in shape_keys
                ]
            ).reset_index(drop=False)
            self.__get_shape_transform(shape_keys[0])
        #
        self._shapes_data = ganno

    def __validate_table_name(self, data_to_subset, column):
        """
        If the table name input is passed we validate it.

        The table name can be passed with or without the
        sampleid. We look up the table if no sampleid is attached,
        then we validate that the column name exists.
        """
        if self._table_name not in self.spatial.sdata.tables:
            tables = self.spatial.lookup_element(
                self.spatial.sdata.tables,
                self._table_name,
                self._sampleid,
            )
            if len(tables) == 1:
                self._table_name = tables[0]
            else:
                raise ValueError(
                    f"table name input is ambigious {self._table_name}"
                )
        table = data_to_subset[self._table_name]
        if (
            column
            not in table.obs.columns.tolist()
            + table.var.columns.tolist()
            + table.var.index.tolist()
        ):
            raise ValueError(
                " ".join(
                    (
                        f"'{column}' not in obs or",
                        f"var of table '{self._table_name}'",
                    )
                )
            )
        return table

    def __search_for_table(self, data_to_subset, column):
        """
        If no table name is passed, we try to decode based on column names
        """
        tables_with_column_key = []
        #
        for table_name in data_to_subset.tables:
            table = data_to_subset[table_name]
            if column in table.obs.columns:
                tables_with_column_key.append(table_name)
            if column in table.var.columns:
                tables_with_column_key.append(table_name)
            if column in table.var.index:
                tables_with_column_key.append(table_name)
        #
        if len(tables_with_column_key) == 0:
            raise ValueError(
                f"{column} not a column in obs or a var index in tables"
            )
        #
        if len(tables_with_column_key) > 1:
            print("warning about table ambiguity here")
        #
        return data_to_subset[tables_with_column_key[0]]

    def __get_table_with_column_key(self, data_to_subset, column):
        #
        if self._table_name is not None:
            return self.__validate_table_name(data_to_subset, column)
        #
        return self.__search_for_table(data_to_subset, column)

    def __subset_data_on_column(
        self, ganno: GeoDataFrame, column: str, value: str
    ):
        """
        Add a column to the GeoDataFrame from the specified table.

        Args:
            ganno: :class:`~geopandas.GeoDataFrame` to filter.
            column: Column name to add.

        Returns:
            :class:`~geopandas.GeoDataFrame`: Filtered
                :class:`~geopandas.GeoDataFrame`.
        """
        table = self.__get_table_with_column_key(self.spatial.sdata, column)
        table_keys = get_table_keys(table)
        region_key = table_keys[1]  # Key for sample
        instance_key = table_keys[2]  # Key for index
        #
        if ganno.index.name != instance_key:
            ganno.set_index(instance_key, inplace=True)
        #
        if column in ganno.columns:
            ganno.drop(columns=column, inplace=True)
        #
        if self._sampleid is not None:
            table = table[table.obs[region_key] == self._sampleid].copy()
        else:
            table = table.copy()
        #
        if table.obs.index.name != instance_key:
            table.obs.set_index(instance_key, inplace=True)
        #
        common_indices = ganno.index.intersection(table.obs.index)
        #
        if column in table.obs.columns:
            instances = table.obs.loc[common_indices, column].values
        else:  # in var
            if column not in table.var.index:
                table.var.set_index(column, inplace=True)
                idx = table.var.index.get_loc(value)
                value = None
            else:
                idx = table.var.index.get_loc(column)

            obs_indicies = table.obs.index.get_indexer(common_indices)
            instances = table.X[obs_indicies, idx]
            if issparse(instances):
                instances = instances.todense()
        #
        ganno.loc[common_indices, column] = instances
        #
        return ganno, value

    def _handle_shape_filter_input(self):
        """
        Apply filters based on the `_shape_filter` attribute.

        First, we determine if the datas to plot should be from the
        samples level or project level datasets. This is important
        for comparing when normalization of measurements is done on
        a project level basis.

        Next, we handle the input value for ``column`` which can be
        either a mapping or a string input.
        """
        #
        ganno = self._shapes_data
        #
        if ganno is None:
            return
        #
        if self._bb is None:
            if not isinstance(self._shape_transform, sd_ident):
                sf = self._shape_transform.scale[0]
            else:
                sf = 1
            self._bb = [int(x * sf) for x in ganno.total_bounds]
        #
        if self._bb is not None:
            if not isinstance(self._shape_transform, sd_ident):
                bb = [int(x / self._shape_transform.scale[0]) for x in self._bb]
            else:
                bb = self._bb
            bbox = box(*bb)
            ganno = ganno[ganno.intersects(bbox)]
        #
        gdf = ganno.copy()
        #
        if self._shape_filter is None:
            self._shapes_data = gdf
            return
        #
        for column, value in self._shape_filter.items():
            #
            if self._table_name is not None or column not in gdf.columns:
                gdf, value = self.__subset_data_on_column(gdf, column, value)
            if value is not None:
                gdf = gdf[
                    gdf[column].isin(
                        value if isinstance(value, list) else [value]
                    )
                ]
        #
        self._shapes_data = gdf.reset_index(drop=False)

    def __sort_shapes(self):
        """
        Separates cells and annotation geometries.

        Cell geometeries are identified by having a "cellid" column and
        annotations by having a "lname" column.
        """
        self._annos_data = None
        self._cells_data = None
        #
        if self._shapes_data is None:
            return
        #
        isnull_cols = []
        #
        if "lname" in self._shapes_data.columns:
            self._annos_data = self._shapes_data[
                self._shapes_data["lname"].notna()
            ]
            isnull_cols.append("lname")
        #
        if "cellid" in self._shapes_data.columns:
            self._cells_data = self._shapes_data[
                self._shapes_data["cellid"].notna()
            ]
            isnull_cols.append("cellid")

        #
        self._shapes_data = self._shapes_data[
            self._shapes_data[isnull_cols].isna().all(axis=1)
        ]
        #

    def _legend_defaults(self, geom_data, geom_kwargs):
        #
        if "legend" not in geom_kwargs or not geom_kwargs["legend"]:
            return geom_kwargs
        #
        if "legend_kwds" in geom_kwargs:
            legend_kwargs = geom_kwargs["legend_kwds"]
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
        if "column" in geom_kwargs and isinstance(
            geom_data[geom_kwargs["column"]].dtype, CategoricalDtype
        ):
            legend_kwargs.setdefault("ncols", 1)
            legend_kwargs.setdefault("loc", "center left")
            legend_kwargs.setdefault("bbox_to_anchor", (1, 0.5))
            legend_kwargs.setdefault("framealpha", 0.9)
            legend_kwargs.setdefault("fancybox", True)
            # if (
            #    "labelcolor" not in legend_kwargs
            #    and "cmap" in self._spatial_heatmap_kwargs
            # ):
            #    legend_kwargs["labelcolor"] = self._spatial_heatmap_kwargs[
            #        "cmap"
            #    ].colors
        #
        # for numerical legend
        #
        else:
            legend_kwargs.setdefault("fraction", 0.1)
            legend_kwargs.setdefault("shrink", 0.6)
            # legend_kwargs.setdefault("fontsize", "xx-small")
        #
        geom_kwargs["legend_kwds"] = legend_kwargs
        return geom_kwargs

    def __handle_color_defaults(self, shapes_kwargs: dict) -> dict:
        """
        Sets up defaults for the colors of all elements

        If 'color' input is passed, will plot colors normally.
        Otherwise use 'tab10' colormap, also enables use of a list of colors.
        """
        #
        # either color or column can be used, color supercedes
        #
        if shapes_kwargs.get("color"):
            return shapes_kwargs
        #
        # enable passing a list of colors and converting to listed colormap
        column = shapes_kwargs.get("column")
        #
        if column:
            shapes_kwargs.setdefault("cmap", "tab10")
        else:
            seed(0)
            shapes_kwargs.setdefault("cmap", rand(100, 3).tolist())
        #
        cmap = shapes_kwargs.get("cmap")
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
        shapes_kwargs["cmap"] = cmap
        #
        return shapes_kwargs

    def _cells_defaults(
        self, cells_kwargs: dict, as_datashader: Optional[bool] = False
    ) -> dict:
        """
        Sets up defaults for the cells
        """
        cells_kwargs = self.__handle_color_defaults(cells_kwargs)
        #
        if as_datashader:
            return cells_kwargs
        #
        geom_data = cells_kwargs.pop("geom_data")
        #
        if geom_data["geometry"].geom_type.iloc[0] == "Point":
            cells_kwargs.setdefault("alpha", 0.75)
            cells_kwargs.setdefault("edgecolor", "none")
            cells_kwargs.setdefault("lw", 0.25)
            if "radius" in geom_data.columns:
                cells_kwargs.setdefault(
                    "markersize",
                    geom_data["radius"] / cells_kwargs.pop("markerscaling", 5),
                )
        else:
            cells_kwargs.setdefault("alpha", 0.25)
            cells_kwargs.setdefault("lw", 0.45)
        #
        return cells_kwargs

    def _shapes_defaults(
        self, shapes_kwargs: dict, as_datashader: Optional[bool] = False
    ) -> dict:
        """
        Sets up defaults for shapes that are not cells or annotations.
        """
        shapes_kwargs = self.__handle_color_defaults(shapes_kwargs)
        #
        if as_datashader:
            return shapes_kwargs
        #
        geom_data = shapes_kwargs.pop("geom_data")
        #
        if geom_data["geometry"].geom_type.iloc[0] == "Point":
            shapes_kwargs.setdefault("alpha", 0.75)
            shapes_kwargs.setdefault("edgecolor", "none")
            shapes_kwargs.setdefault("lw", 0.25)
            if "radius" in geom_data.columns:
                #
                geom_data["geometry"] = geom_data["geometry"].buffer(
                    geom_data.radius * shapes_kwargs.pop("markerscaling", 1.25)
                )
        #
        return shapes_kwargs

    def _annos_defaults(
        self, anno_kwargs: dict, as_datashader: Optional[bool] = False
    ) -> dict:
        """
        Sets up defaults for annotation plotting.
        """
        #
        anno_kwargs = self._shapes_defaults(anno_kwargs, as_datashader)
        #
        if as_datashader:
            return anno_kwargs
        #
        anno_kwargs.setdefault("alpha", 0.05)
        anno_kwargs.setdefault("lw", 0.4)
        #
        return anno_kwargs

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

    def _plot_boundaries(self, geom_data, geom_kwargs):
        """
        replot the edges to enhance.

        skip if edgecolor is provided or geom is POINT data type
        """
        if (
            geom_kwargs.get("edgecolor")
            or geom_data["geometry"].geom_type.iloc[0] == "Point"
        ):
            return
        #
        if geom_kwargs.get("column"):
            # list of colors for groups
            # Prepare boundary lines with their corresponding colors
            lines = []
            colors = []
            for geom, group in zip(
                geom_data.geometry, geom_data[geom_kwargs.get("column")]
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
                cmap=geom_kwargs.get("cmap"),
                linewidth=geom_kwargs["lw"],
                zorder=0,
                alpha=0.8,
            )
            line_collection.set_array(array(colors))
            #
            self.ax.add_collection(line_collection)
            return
        #
        edge_kwargs = {"alpha": 0.7, "lw": geom_kwargs["lw"]}
        #
        if geom_kwargs.get("color"):
            edge_kwargs["color"] = geom_kwargs["color"]
        else:
            edge_kwargs["cmap"] = geom_kwargs["cmap"]
            #
        geom_data.boundary.plot(ax=self.ax, **edge_kwargs)

    def _scale_geoms(self, geom_data):
        if not isinstance(self._shape_transform, sd_ident):
            aff = self._shape_transform.to_affine_matrix(
                input_axes=("x", "y"), output_axes=("x", "y")
            )
            geom_data["geometry"] = geom_data["geometry"].apply(
                lambda geom: scale(
                    geom, xfact=aff[0, 0], yfact=aff[1, 1], origin=(0, 0)
                )
            )

    def _plot_geoms(
        self,
        geom_data: GeoDataFrame,
        geom_kwargs: dict[str, Any],
        shape_type: str,
    ) -> None:
        #
        if (
            not geom_data["geometry"].geom_type.iloc[0] == "Point"
            and len(geom_data) > 5000
        ):
            geom_data["geometry"] = geom_data["geometry"].centroid
        #
        geom_kwargs["geom_data"] = geom_data
        geom_kwargs = getattr(self, f"_{shape_type}_defaults")(geom_kwargs)
        #
        self._scale_geoms(geom_data)
        #
        if self._bb is not None:
            geom_data["geometry"] = geom_data["geometry"].apply(
                lambda geom: translate(
                    geom, xoff=-self._bb[0], yoff=-self._bb[1]
                )
            )
        # update color mappings
        cmap = geom_kwargs.get("cmap")
        # if dictionary, keep only relvant keys then sort them
        if isinstance(cmap, dict):
            valid_keys = [
                key
                for key in cmap.keys()
                if key in geom_data[geom_kwargs.get("column")].unique()
            ]
            cmap = [cmap[i] for i in sorted(valid_keys)]
        #
        if isinstance(cmap, str):
            cmap = get_cmap(geom_kwargs["cmap"])
            if len(geom_data.index) < len(cmap.colors):
                cmap = list(cmap.colors[: len(geom_data.index)])
        #
        if isinstance(cmap, list):
            geom_kwargs["cmap"] = ListedColormap(cmap)

        geom_kwargs = self._legend_defaults(geom_data, geom_kwargs)
        # plot
        geom_data.plot(ax=self.ax, **geom_kwargs)
        self._plot_boundaries(geom_data, geom_kwargs)

    def _compute_canvas_size(
        self, geom_data: GeoDataFrame, geom_kwargs: dict[str, Any]
    ) -> tuple[int, int, tuple[float, float, float, float]]:
        """
        Dynamically compute the canvas size for Datashader plots.

        Args:
            geom_data: Data to plot.
            geom_kwargs: Plotting arguments.

        Returns:
            tuple: Plot width, height, and original bounds of the data.
        """
        canvas_scale = geom_kwargs.get("scale", 128)
        #
        bounds = geom_data.total_bounds  # [xmin, ymin, xmax, ymax]
        spatial_width = bounds[2] - bounds[0]
        spatial_height = bounds[3] - bounds[1]
        #
        limits = squeeze(array([spatial_width, spatial_height]) / canvas_scale)
        bins = (
            (floor(limits / (canvas_scale / 2)) + 1) * (canvas_scale / 2)
        ).astype("int32")
        return bins[1], bins[0], bounds

    def _datashader_render(
        self,
        geom_data: GeoDataFrame,
        geom_kwargs: dict[str, Any],
        agg_function: ds.reductions.Reduction,
        shade_args: dict[str, Any],
        canvas_size: tuple[Any],
    ) -> None:
        """
        Render the Datashader plot and overlay it on the Matplotlib axis.

        Args:
            geom_data: Data to plot.
            geom_kwargs: Plotting arguments.
            agg_function: A Datashader reduction.
            shade_args: Argument mapping for Datashader `shade`.
        """

        # Create Datashader canvas and apply aggregation
        canvas = ds.Canvas(
            plot_width=canvas_size[0], plot_height=canvas_size[1]
        )
        agg = canvas.points(geom_data, geometry="geometry", agg=agg_function)

        if geom_kwargs.get("spread"):
            agg = tf.spread(agg, px=geom_kwargs["spread"])

        if geom_kwargs.get("dynspread"):
            agg = tf.dynspread(agg, threshold=geom_kwargs["dynspread"])

        # Apply shading
        shaded = tf.shade(agg, **shade_args)
        img = shaded.to_pil()

        # Translate bounding box based on existing bounds
        x_offset = self._bb[0] if self._bb else 0
        y_offset = self._bb[1] if self._bb else 0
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
        self,
        geom_data: GeoDataFrame,
        geom_kwargs: dict[str, Any],
        canvas_size: tuple[Any],
    ) -> None:
        """
        Handle discrete Datashader plots using categorical data.

        Args:
            geom_data: Data to plot.
            geom_kwargs: Plotting arguments.
        """
        column = geom_kwargs.get("column")
        geom_data.dropna(subset=[column], inplace=True)
        column_data = geom_data[geom_kwargs.get("column")]
        #
        if not isinstance(column_data.dtype, CategoricalDtype):
            geom_data[column] = column_data.astype("category")
        agg_function = geom_kwargs.get("agg", ds.by(column, ds.count()))
        #
        shade_args = {
            "color_key": geom_kwargs.get("cmap"),
            "cmap": geom_kwargs.get("cmap"),
            "rescale_discrete_levels": geom_kwargs.get(
                "rescale_discrete_levels", True
            ),
            "color_baseline": geom_kwargs.get("color_baseline", 0),
            "min_alpha": geom_kwargs.get("min_alpha", 125),
        }
        #
        for shade_arg in ["how", "alpha", "span", "name"]:
            if geom_kwargs.get(shade_arg):
                shade_args[shade_arg] = geom_kwargs.get(shade_arg)
        #
        self._datashader_render(
            geom_data, geom_kwargs, agg_function, shade_args, canvas_size
        )

    def _datashader_continuous(
        self,
        geom_data: GeoDataFrame,
        geom_kwargs: dict[str, Any],
        canvas_size: tuple[Any],
    ) -> None:
        """
        Handle continuous Datashader plots using numerical data.

        Args:
            geom_data: Data to plot.
            geom_kwargs: Plotting arguments.
        """
        column = geom_kwargs.get("column")
        if column:
            agg_function = geom_kwargs.get("agg", ds.mean(column))
        else:
            agg_function = ds.count()
        #
        shade_args = {}
        for shade_arg in ["cmap", "how", "alpha", "min_alpha", "span", "name"]:
            if geom_kwargs.get(shade_arg):
                shade_args[shade_arg] = geom_kwargs.get(shade_arg)
        #
        self._datashader_render(
            geom_data, geom_kwargs, agg_function, shade_args, canvas_size
        )

    def _plot_datashader(
        self,
        geom_data: GeoDataFrame,
        geom_kwargs: dict[str, Any],
        shape_type: str,
    ) -> None:
        """
        Determine whether to plot discrete or continuous data with Datashader.

        Here we get the column to color on, drop "na" from the column,
        if the data type is not point we plot the centriods, convert string
        color maps to matplotlib colormaps, then render separately for
        discrete or continous. Handles cases where the column is not provided
        by defaulting to count-based aggregation and a default color map.

        Args:
            geom_data: Data to plot.
            geom_kwargs: Plotting arguments.
        """
        #
        self._scale_geoms(geom_data)
        canvas_size = self._compute_canvas_size(geom_data, geom_kwargs)
        #
        column = geom_kwargs.get("column")
        if column:
            geom_data.dropna(subset=[column], inplace=True)
        if not geom_data["geometry"].geom_type.iloc[0] == "Point":
            geom_data["geometry"] = geom_data["geometry"].centroid

        #
        geom_kwargs = getattr(self, f"_{shape_type}_defaults")(
            geom_kwargs, as_datashader=True
        )
        #
        if "cmap" in geom_kwargs and isinstance(geom_kwargs.get("cmap"), str):
            geom_kwargs["cmap"] = get_cmap(geom_kwargs.get("cmap"))
        #
        if not column:
            self._datashader_continuous(geom_data, geom_kwargs, canvas_size)
            return
        if self.__is_discrete(geom_data[column]):
            self._datashader_discrete(geom_data, geom_kwargs, canvas_size)
        else:
            self._datashader_continuous(geom_data, geom_kwargs, canvas_size)

    def _plot_shape(self, geom_data: GeoDataFrame) -> None:
        """
        Plot a single geometry dataset.

        Args:
            geom_data: Data to plot.
            geom_kwargs: Plotting arguments.
        """
        if geom_data is None or geom_data.empty:
            return
        #
        if "cellid" in geom_data.columns:
            shape_type = "cells"
            geom_kwargs = self.__shapes_kwargs.pop(
                "cells_kwargs", deepcopy(self.__shapes_kwargs)
            )
        elif "lname" in geom_data.columns:
            shape_type = "annos"
            geom_kwargs = deepcopy(self.__shapes_kwargs)
            if "color" not in geom_kwargs and self._column is None:
                geom_kwargs.setdefault("column", "lname")
        else:
            shape_type = "shapes"
            geom_kwargs = deepcopy(self.__shapes_kwargs)
        #
        geom_kwargs.setdefault("column", self._column)
        #
        if not geom_kwargs.pop("as_datashader", False) and (
            geom_kwargs.pop("as_geometry", False) or len(geom_data) <= 10000
        ):
            self._plot_geoms(geom_data, geom_kwargs, shape_type)
        else:
            self._plot_datashader(geom_data, geom_kwargs, shape_type)

    def show(self):
        """
        Display the shapes over the image.

        Plots shapes, cells, and annotations using the specified configurations.
        """
        super().show()
        for key in ["cells", "shapes", "annos"]:
            self._plot_shape(getattr(self, f"_{key}_data", None))
        #
        self.ax.set(**self._axes_kwargs)
        self._handle_fonts()
