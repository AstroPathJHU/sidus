"""
Methods for accessing elements in with :class:`~spatialdata.SpatialData`.
"""

from collections.abc import Mapping
from math import ceil, floor
from numbers import Number
from types import MappingProxyType
from typing import Any, Optional, Union, Collection, Callable
import warnings

from anndata import AnnData
import awkward as ak
from geopandas import GeoDataFrame
import numpy as np
from pandas import concat
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from shapely.geometry import box
from spatialdata import SpatialData, get_extent
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from spatialdata.transformations.transformations import Identity
from xarray import DataTree
from xarray.core.dataarray import DataArray

from .helpers import lookup_element, get_sidus_keys, DataTypeView
from ...shared._docs import _docstring
from .._utils import _get_std_title


@_docstring.interpd
class TablesUtil:
    """
    General utitlies for interacting with the table elements and preprocessing

    Args:
        %(DataTypeView:args)s
        **kwargs: Keyword arguments for :class:`.DataTypeView`.
    """

    def __init__(self, *args, **kwargs):
        self.dtview: DataTypeView = DataTypeView(*args, **kwargs)
        """
        Holds the :class:`.DataTypeView` accessor instance.
        """

    @property
    def has_project_table(self) -> bool:
        """Check if the current instance has a project table"""
        return self.dtview.project_table_name in self.dtview.sdata

    def _get_tables_to_iter(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
    ) -> list:
        """
        Builds a list of tables to iter on based on the input.

        Args:
            %(on_project)s
            %(on_samples)s
        """
        if self.dtview.table_name is not None:
            return [self.dtview.table_name]
        #
        table_names = []
        #
        if on_samples:
            table_names += self.dtview.table_keys
        if on_project and self.has_project_table:
            # and self.dtview.project_table_name not in table_names
            table_names.append(self.dtview.project_table_name)

        return table_names

    # pylint: disable=keyword-arg-before-vararg
    def _apply_method_to_tables(
        self,
        func: Callable[..., None],
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        *args,
        **kwargs,
    ) -> None:
        """
        Generalized method to apply on tables returned by _get_tables_to_iter.

        Args:
            func: The function to apply to each table.
            %(on_project)s
            %(on_samples)s
            *args: Positional arguments to pass to func.
            **kwargs: Keyword arguments to pass to func.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        for c_table_name in table_names:
            func(c_table_name, *args, **kwargs)

    def _apply_method_to_tables_from_dict(
        self, method_dictionary, method_id, method_kwargs, table_name
    ):
        if isinstance(method_kwargs, bool):
            if method_kwargs:
                method_kwargs = {}
            else:
                return
        #
        if getattr(self, f"_{method_id}_set_defaults", None):
            method_kwargs = getattr(self, f"_{method_id}_set_defaults")(
                **method_kwargs
            )
        else:
            method_kwargs = dict(method_kwargs)
        #
        method_dictionary[method_id](
            self.dtview.table(table_name), **method_kwargs
        )

    @staticmethod
    def subset_sdata_var(
        adata: AnnData, var_name: str, vals: Union[str, int, Collection]
    ):
        """subset a sdata object var table by values in a var column"""
        if isinstance(vals, str):
            return adata.var[adata.var[var_name] == vals]
        return adata.var[adata.var[var_name].isin(vals)]


class ImageHandler:
    """
    Handle the image when needed, mainly used by plotting methods.
    """

    def __init__(
        self,
        img: Union[DataArray, DataTree] = None,
        bb: Union[tuple[int], list[int]] = None,
        scale: Optional[int] = None,
        coordinate_system: Optional[str] = None,
        invert_y: bool = False,
        h: Optional[int] = 3,
        w: Optional[int] = 3,
        dpi: Optional[int] = 300,
    ):
        self._img = img
        if self._img is None:
            self.coordinate_system = coordinate_system
            self.bb = bb
        else:
            self.coordinate_system = coordinate_system
            self._get_base_transforms()
            self._scale = "init"
            self.viewport_params = {"h": h, "w": w, "dpi": dpi}
            self.bb = bb
            self._scale = scale
            self.image = self._get_scale()
            self._invert_y = invert_y

    @classmethod
    def no_image(
        cls,
        bb: Union[tuple[int], list[int]] = None,
        coordinate_system: Optional[str] = None,
    ):
        """
        Build an instance without a reference to an image.

        Args:
        """
        return cls(img=None, bb=bb, coordinate_system=coordinate_system)

    @property
    def transform(self):
        """The transformation to the base resolution from image"""
        return get_transformation(self.image, self.coordinate_system)

    @property
    def scale_factor(self):
        """
        The scale factor for changing resolutions (assumed x=y)
        """
        if isinstance(self.transform, Identity):
            return 1
        return self.transform.scale[0]

    @property
    def coordinate_system(self):
        """coordinate system for the image"""
        return self.__coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, coordinate_system):
        if coordinate_system is not None or self._img is None:
            self.__coordinate_system = coordinate_system
            return
        if isinstance(self._img, DataArray):
            self.__coordinate_system = next(iter(self._img.transform))
        else:
            self.__coordinate_system = next(iter(self._img))

    @property
    def viewport_params(self) -> dict:
        """a dictionary of height, width, dpi for the viewport"""
        return self.__viewport_params

    @viewport_params.setter
    def viewport_params(self, params):
        self.__viewport_params = {
            "h": params["h"],
            "w": params["w"],
            "dpi": params["dpi"],
        }
        #
        self.image = self._get_scale()

    @property
    def bb(self):
        """the bounding box for the image (xmin, ymin, xmax, ymax)"""
        return self.__bb

    @bb.setter
    def bb(self, bb):
        #
        if self._img is None:
            self.__bb = bb
            return
        #
        if bb is None:
            shape = get_extent(self._img, self.coordinate_system)
            bb_x = shape["x"]
            bb_y = shape["y"]
            bb = [bb_x[0], bb_y[0], bb_x[1], bb_y[1]]
        #
        self.__bb = bb
        self.image = self._get_scale()

    @property
    def image(self):
        """the xarray image referenced at the selected scale before cropping"""
        return self.__image

    @image.setter
    def image(self, scale):
        #
        if scale == "init":
            return
        #
        if isinstance(self._img, DataArray):
            self.__image = self._img
        else:  # for data tree - needs generalizing
            self.__image = self._img[scale]["image"]

    def level_from_bb_and_axes(self) -> int:
        """
        Get the best resolution provided a bounding box and viewport size

        The viewport size is found by the hxw and dpi.
        """
        # best size = 1024x1024
        h = self.viewport_params.get("h")
        w = self.viewport_params.get("w")
        dpi = self.viewport_params.get("dpi")
        #
        viewport_size = ((h * dpi), (w * dpi))
        #
        extents = ((self.bb[3] - self.bb[1]), (self.bb[2] - self.bb[0]))
        #
        scale = None
        #
        for scale, scale_factor in self.base_transforms.items():
            # extent in scaled units
            y_extent = extents[0] / scale_factor.scale[0]
            x_extent = extents[1] / scale_factor.scale[1]
            #
            if y_extent < viewport_size[0] or x_extent < viewport_size[1]:
                return scale
        #
        return scale

    def _get_base_transforms(self):
        """ """
        self.base_transforms = {}
        #
        if isinstance(self._img, DataArray):
            return
        #
        for _scale in self._img.groups[1:]:
            self.base_transforms[_scale] = get_transformation(
                self._img[_scale].image, self.coordinate_system
            )

    def _get_scale(self, scale=None):
        if self._scale == "init":
            return self._scale
        if isinstance(self._img, DataArray):
            return None
        scale = (
            self.level_from_bb_and_axes()
            if self._scale is None
            else self._scale
        )
        return f"scale{scale}" if isinstance(scale, int) else scale

    def _update_bb_for_level(self):
        #
        bb_x = [self.bb[0], self.bb[2]]
        bb_y = [self.bb[1], self.bb[3]]
        #
        if self._invert_y:
            bb_y = [
                self.image["y"].max().data - bb_y[1],
                self.image["y"].max().data - bb_y[0],
            ]
        #
        bb_x = [
            floor(bb_x[0] / self.scale_factor),
            ceil(bb_x[1] / self.scale_factor),
        ]
        bb_y = [
            floor(bb_y[0] / self.scale_factor),
            ceil(bb_y[1] / self.scale_factor),
        ]
        #
        return bb_x, bb_y

    def crop_image(self):
        """
        Crop an image from a :class:`~spatialdata.SpatialData` dask image.

        Returns:
            The xarray cropped image
        """
        #
        bb_x, bb_y = self._update_bb_for_level()
        #
        return self.image[:, bb_y[0] : bb_y[1], bb_x[0] : bb_x[1]]


class TablesHandler:
    """
    Handle the tables when needed, mainly used by plotting methods.
    """

    def __init__(
        self,
        sdata: SpatialData,
        sampleid: str = None,
        table_name: Optional[str] = None,
        column: Union[str, list[str]] = None,
        groups: Mapping[str, Any] = MappingProxyType({}),
        var_index: str = None,
        layer=None,
    ):
        #
        self.sdata = sdata
        self._sampleid = sampleid
        self.column = [column] if isinstance(column, str) else column
        self.var_index = var_index
        self.groups = dict(groups)
        #
        self._table_name = table_name
        self.layer = layer

    def __validate_input_table_name(self, table_name) -> list[str]:
        """
        If the table name input is passed we validate it.

        The table name can be passed with or without the
        sampleid.
        """
        if table_name is None:
            return lookup_element(self.sdata.tables, sampleid=self._sampleid)
        #
        if table_name in self.sdata.tables:
            return [table_name]
        #
        tables = lookup_element(
            self.sdata.tables,
            table_name,
            self._sampleid,
        )
        #
        if len(tables) == 0:
            raise ValueError(f"table name input not found {table_name}")
        #
        return tables

    def _validate_table_has_column_key(self, tables) -> None:
        """
        If no table name is passed, we try to decode based on column names
        """
        tables_with_column_keys = []
        #
        for _table_name in tables:
            #
            table = self.sdata[_table_name]
            #
            if set(self.column).issubset(table.obs.columns):
                tables_with_column_keys.append(_table_name)
            elif set(self.column).issubset(table.var.columns):
                tables_with_column_keys.append(_table_name)
            elif set(self.column).issubset(table.var.index):
                tables_with_column_keys.append(_table_name)
            elif self.column[0] in table.obsm:
                tables_with_column_keys.append(_table_name)
        #
        return tables_with_column_keys

    def process_table_input(self, table_name) -> None:
        """
        If no table name is passed, we try to decode based on column names
        """
        #
        tables = self.__validate_input_table_name(table_name)
        #
        if self.column is not None:
            tables = self._validate_table_has_column_key(tables)
        #
        if len(tables) == 0:
            if table_name is not None:
                raise ValueError(
                    f"table name input {table_name} does not have the column"
                    f" {self.column}"
                )
            raise ValueError(
                f"table could not be found with column {self.column}"
            )
        #
        if len(tables) > 1:
            raise ValueError(f"table name input is ambigious {table_name}")
        #
        self._table_name = tables[0]

    def handle_groups_filter(self, groups: Mapping[str, Any], table=None):
        """
        Handle the groups filter input.
        """
        if table is None:
            table = self.sdata[self._table_name]
        #
        if self._sampleid is not None:
            table = table[table.obs[get_sidus_keys(table)[2]] == self._sampleid]
        #
        if groups is None or len(groups) == 0:
            return table
        #
        instance_mask = []
        #
        for column, value in groups.items():
            instance_mask.append(
                table.obs[column].isin(
                    value if isinstance(value, list) else [value]
                )
            )
        #
        instance_mask = concat(instance_mask, axis=1).all(axis=1)
        #
        return table[instance_mask]

    def get_column_data(self, table):
        """
        Get the column data from the table.
        """
        if self.column is None:
            return None
        #
        if self.column in table.obs.columns:
            return table.obs.loc[:, self.column].values
        # in var
        if self.var_index:
            temp = table.var.set_index(self.var_index)
            idx = temp.index.get_loc(self.column)
        else:
            idx = table.var.index.get_loc(self.column)
        #
        if self.layer is None:
            x = table.X[:, idx]
        else:
            x = table.layers[self.layer][:, idx]
        #
        if isspmatrix_coo(x):
            x = csr_matrix(x)  # COO not subscriptable
        if issparse(x):
            x.eliminate_zeros()
            x = x.todense()
        return np.ravel(x)


class ShapesHandler:
    """
    Handle the shapes when needed, mainly used by plotting methods.
    """

    def __init__(
        self,
        sdata: SpatialData,
        sampleid: str = None,
        bb: Union[tuple[int], list[int]] = None,
        coordinate_system: Optional[str] = None,
        element_id: Optional[Union[str, list[str], GeoDataFrame]] = None,
        column: Union[str, Mapping[str, Any]] = None,
        groups: Mapping[str, Any] = MappingProxyType({}),
        cmin: Optional[float] = None,
        table_name: Optional[str] = None,
        var_index: str = None,
        layer=None,
    ):
        #
        self.sdata = sdata
        self.coordinate_system = coordinate_system
        self._sampleid = sampleid
        self._ganno, shape_keys = self.__parse_element_input(element_id)
        self.transform = shape_keys
        self.bb = bb
        self.cmin = cmin
        self._table_name = table_name
        #
        self._shape_filter = dict(groups)
        self.column = self._process_column_input(column)
        #
        self.var_index = var_index
        self.layer = layer

    @property
    def coordinate_system(self):
        """the coordinate system for the shape"""
        return self.__coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, value):
        self.__coordinate_system = value if value else "global"

    @property
    def transform(self):
        """the transform for the shape"""
        return self.__transform

    @transform.setter
    def transform(self, shape_keys):
        if len(shape_keys) == 0:
            self.__transform = Identity()
        else:
            # should check that all shape keys have the coordinate system
            self.__transform = get_transformation(
                self.sdata[shape_keys[0]], self.coordinate_system
            )

    @property
    def bb(self):
        """the bounding box for the shape"""
        return self.__bb

    @bb.setter
    def bb(self, value):
        # if value is None:
        #    if not isinstance(self.transform, Identity):
        #        sf = self._shape_transform.scale[0]
        #    else:
        #        sf = 1
        #    self._bb = [int(x * sf) for x in ganno.total_bounds]
        if value and not isinstance(self.transform, Identity):
            self.__bb = [int(x / self.transform.scale[0]) for x in value]
        else:
            self.__bb = value

    def __parse_element_input(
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
            shape_keys = lookup_element(
                self.sdata.shapes, sampleid=self._sampleid
            )
        elif isinstance(shapes_element_id, list):
            # a list of shape tables to use
            shape_keys = shapes_element_id
        elif isinstance(shapes_element_id, GeoDataFrame):
            # a geodataframe is passed to plot
            ganno = shapes_element_id
            shape_keys = []
        else:  # a single shape element id is passed
            if shapes_element_id not in self.sdata:
                shape_keys = lookup_element(
                    self.sdata.shapes,
                    shapes_element_id,
                    sampleid=self._sampleid,
                )
            else:
                shape_keys = [shapes_element_id]
        #
        if len(shape_keys) > 0:
            # combine all of the shapes to plot into a single geodataframe
            ganno = concat(
                [
                    self.sdata.shapes[shape_key].reset_index(drop=False)
                    for shape_key in shape_keys
                ]
            ).reset_index()
            self.transform = shape_keys
        if len(shape_keys) == 0 and ganno is None:
            raise ValueError(
                "no shapes found to plot for shapes_element_id:"
                f" {shapes_element_id} and sampleid: {self._sampleid}"
            )
        return ganno, shape_keys

    def _process_column_input(self, column):
        """
        Process the `column` input into a consistent format.

        Args:
            column: Column for filtering or coloring geometries.

        Returns:
            Mapping[str, Any]: Standardized column mapping.
        """
        if column is None:
            return column
        if isinstance(column, str):
            if ":" in column:
                return column.split(":")
            return column
        if isinstance(column, Mapping):
            column_warning = " ".join(
                (
                    "`column` input as a mapping is deprecated and will be"
                    "removed in a future version. Use `groups` instead for",
                    "filtering.",
                )
            )
            warnings.warn(column_warning, DeprecationWarning)
            self._shape_filter.update(column)
            return next(iter(column))
        raise ValueError("`column` must be a string or a mapping.")

    def shape_label(self):
        """A label for the shape filter combination"""
        if len(self._shape_filter) == 0 and self.column is None:
            return None
        #
        plot_name = []
        #
        if self.column is not None and self.column not in self._shape_filter:
            plot_name.append(self.column)
        #
        if len(self._shape_filter) > 0:
            for c_name, filter_values in self._shape_filter.items():
                if isinstance(filter_values, str):
                    filter_strings = filter_values
                else:
                    filter_strings = ",".join([str(v) for v in filter_values])
                plot_name.append(f"{c_name}: {filter_strings}")
        #
        if len(plot_name) == 0:
            return None
        #
        return _get_std_title(" - ".join(plot_name))

    @staticmethod
    def __evaluate_obsm_condition(obsm_field, value):
        """
        Evaluate the condition for awkward obsm fields
        """
        #
        if not isinstance(value, (tuple, list)):
            return obsm_field == value
        #
        if isinstance(value[0], str):
            # pylint: disable=no-member
            return ak.str.is_in(obsm_field, value)
        #
        if isinstance(value[0], Number):
            return ak.from_iter(
                [
                    np.isin(obsm_field[index], value)
                    for index in range(len(obsm_field))
                ]
            )

        raise ValueError(
            f"Unsupported value type in awkward indexer: {type(value)}"
        )

    @staticmethod
    def _get_awkward_field_from_iter(table, obsm_group):
        """
        Get the awkward field from the table using the obsm_group
        """
        #
        if isinstance(obsm_group, str):
            obsm_group = obsm_group.split(":")
        #
        if len(obsm_group) == 1:
            return table.obsm[obsm_group[0]]
        #
        obsm_field = table.obsm[obsm_group[0]]
        #
        for group in obsm_group[1:]:
            obsm_field = obsm_field[group]
        #
        return obsm_field

    def __get_obsm_column_data(self, table, obsm_field):
        # pylint: disable=no-member
        obsm_data = (
            ak.to_dataframe(obsm_field, anonymous=self.column)
            .reset_index(drop=True)
            .set_index(table.obs_names)
        )
        #
        table = table.copy()
        #
        table.obs.loc[:, self.column] = obsm_data[self.column].convert_dtypes()
        #
        if self.cmin is not None:
            idx = table.obs.loc[table.obs.loc[:, self.column] > self.cmin].index
            table = table[idx]
        #
        return table

    def __handle_obsm_groups_filter(self, table_groups, table):
        obsm_groups = {
            group: table_groups[group] for group in table_groups if ":" in group
        }
        #
        if len(obsm_groups) == 0:
            return table
        #
        obsm_conditions = []
        #
        for obsm_group, value in obsm_groups.items():
            #
            obsm_field = self._get_awkward_field_from_iter(table, obsm_group)
            #
            obsm_conditions.append(
                self.__evaluate_obsm_condition(obsm_field, value)
            )
        #
        obsm_mask = ak.prod(obsm_conditions, axis=0) == 1
        #
        if isinstance(self.column, str) or self.column is None:
            return table[np.array(ak.any(obsm_mask, axis=1))]
        #
        obsm_field = self._get_awkward_field_from_iter(table, self.column)
        self.column = ":".join(self.column)
        #
        if self.column in table_groups:
            obsm_field = ak.firsts(obsm_field[obsm_mask])
        else:
            obsm_field = ak.sum(obsm_field[obsm_mask], axis=1)
        #
        return self.__get_obsm_column_data(table, obsm_field)

    def _get_table_data(self, table_groups):
        #
        table_utils = TablesHandler(
            self.sdata,
            sampleid=self._sampleid,
            table_name=self._table_name,
            column=self.column,
            groups=self._shape_filter,
        )
        #
        table_utils.process_table_input(self._table_name)
        normal_groups = {
            group: table_groups[group]
            for group in table_groups
            if ":" not in group
        }
        #
        table = table_utils.handle_groups_filter(normal_groups)
        return self.__handle_obsm_groups_filter(table_groups, table)

    def _get_column_data(self, table: AnnData, ganno: GeoDataFrame):
        """
        Add a column to the GeoDataFrame from the specified table.

        Args:
            ganno: :class:`~geopandas.GeoDataFrame` to filter.
            column: Column name to add.

        Returns:
            :class:`~geopandas.GeoDataFrame`: Filtered
                :class:`~geopandas.GeoDataFrame`.
        """
        _, _, instance_key = get_table_keys(table)
        #
        if ganno.index.name != instance_key:
            ganno = ganno.set_index(instance_key)
        #
        ganno = ganno.loc[ganno.index.notna()]
        #
        if self.column in ganno.columns:
            ganno = ganno.drop(columns=self.column)
        #
        if self.column is None:
            common_mask = ganno.index.isin(table.obs.loc[:, instance_key])
            return ganno.loc[common_mask]
        #
        common_mask = table.obs.loc[:, instance_key].isin(ganno.index)
        # obs_indices = where(common_mask)[0]
        #
        if self.column in table.obs.columns:
            instances = table.obs.loc[common_mask, self.column].values
        else:  # in var
            if self.var_index:
                temp = table.var.set_index(self.var_index)
                idx = temp.index.get_loc(self.column)
            else:
                idx = table.var.index.get_loc(self.column)
            #
            if self.layer is None:
                instances = table[common_mask].X[:, idx]
            else:
                instances = table[common_mask].layers[self.layer][:, idx]
            #
            if isinstance(instances, np.ndarray) and instances.base is not None:
                instances = instances.copy()
            if isspmatrix_coo(instances):
                instances = csr_matrix(instances)  # COO not subscriptable
            if issparse(instances):
                instances.eliminate_zeros()
                instances = instances.todense()
            instances = np.ravel(instances)
        #
        ganno.loc[table.obs.loc[common_mask, instance_key], self.column] = (
            instances
        )
        #
        return ganno.dropna(subset=[self.column])

    def __reset_index(self, ganno: GeoDataFrame) -> GeoDataFrame:
        """
        Reset the index if the index name is not in the columns.

        Args:
            ganno: The GeoDataFrame to reset the index for.

        Returns:
            GeoDataFrame: The GeoDataFrame with the index reset.
        """
        if ganno.index.name and ganno.index.name not in ganno.columns:
            return ganno.reset_index(drop=False)
        return ganno

    def get_shapes(self):
        """
        Filter the geodataframe based on the bounding box and groups input.

        Also adds the column data to the geodataframe if a column is passed.
        """
        ganno = self._ganno
        #
        if ganno is None:
            return ganno
        #
        if self.bb is not None:
            bbox = box(*self.bb)
            ganno = ganno.loc[ganno.intersects(bbox)]
        #
        ganno_columns = set(self._shape_filter.keys()) & set(ganno.columns)
        #
        for column in ganno_columns:
            value = self._shape_filter[column]
            ganno = ganno[
                ganno[column].isin(
                    value if isinstance(value, list) else [value]
                )
            ]
        #
        table_groups = {
            k: v
            for k, v in self._shape_filter.items()
            if k not in ganno.columns
        }
        #
        if (
            len(table_groups) == 0
            and self._table_name is None
            and self.column in [None] + ganno.columns.tolist()
        ):
            return self.__reset_index(ganno)
        #
        table = self._get_table_data(table_groups)
        #
        if isinstance(self.column, list):
            obsm_field = self._get_awkward_field_from_iter(table, self.column)
            self.column = ":".join(self.column)
            obsm_field = ak.firsts(obsm_field)
            table = self.__get_obsm_column_data(table, obsm_field)

        ganno = self._get_column_data(table, ganno)
        #
        return self.__reset_index(ganno)
