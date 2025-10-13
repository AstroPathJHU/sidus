"""
Methods for accessing elements in with :class:`~spatialdata.SpatialData`.
"""

from collections.abc import Mapping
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
from .._math import get_transformed_aabb
from ...logging.exceptions import CoordinateSystemError, ColumnInputError
from ...logging import WARN


@_docstring.interpd
class TablesUtil:
    """
    General utitlies for interacting with the table elements and preprocessing

    Args:
        %(DataTypeView:args)s
        **kwargs: Keyword arguments for :class:`.DataTypeView`.
    """

    defaults = {}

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
            try:
                func(c_table_name, *args, **kwargs)
            except Exception as e:  # pylint: disable=broad-except
                raise RuntimeError(
                    f"Error applying function {func} to table "
                    f"{c_table_name}: {e}"
                ) from e

    def _apply_method_to_tables_from_dict(
        self, method_dictionary, method_id, method_kwargs, table_name
    ):
        #
        if not method_kwargs:
            return
        if isinstance(method_kwargs, bool):
            method_kwargs = {}
        #
        method_kwargs = dict(method_kwargs)
        if method_id in self.defaults:
            method_kwargs = {**self.defaults[method_id], **method_kwargs}
        for key, value in method_kwargs.items():
            if (
                isinstance(value, str)
                and value.startswith("<")
                and value.endswith(">")
            ):
                method_kwargs[key] = getattr(self.dtview, value[1:-1])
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

    def _is_spot_data(self, table_name: str) -> bool:
        """Check if the data is from Visium spots."""
        if get_sidus_keys(self.dtview.table(table_name))[3] == "visium":
            return True
        return False


class CoordinateSystems:
    """
    A class to handle coordinate systems in a SpatialData instance.

    Args:
        sdata: A SpatialData instance containing coordinate systems.
        element_id: The element to get the coordinate systems for. If None,
            it will use the SpatialData instance.
        coordinate_system: The coordinate system to use. If None, it will be
            set to "global" if it exists in the SpatialData instance, or to the
            first coordinate system in the list of coordinate systems.
        bb: The bounding box to use (xmin, ymin, xmax, ymax). If None, it will
            be set to the extent of the element in the specified coordinate
            system.
    """

    def __init__(
        self, sdata=None, element_id=None, coordinate_system=None, bb=None
    ):
        self.sdata = sdata
        self.__element_id = self.__validate_element_id(
            element_id, coordinate_system
        )
        self.coordinate_system = coordinate_system
        self.bb = bb
        self.__scaled_bb = None

    @property
    def element(self):
        """element for the image"""
        if not isinstance(self.__element_id, str):
            return self.__element_id
        return self.sdata[self.__element_id]

    @property
    def coordinate_systems_names(self):
        """
        List of coordinate systems in the SpatialData instance or element.

        If element is None, it will return the list of coordinate systems
        in the SpatialData instance. If the element does not have any
        coordinate systems, it will return an empty list.
        """

        if self.element is None:
            if self.sdata is None:
                return []
            return self.sdata.coordinate_systems
        return list(get_transformation(self.element, get_all=True).keys())

    @property
    def coordinate_system(self):
        """
        Coordinate system for the element

        If None, it will be set to "global" if it exists in the
        SpatialData instance, or to the first coordinate system in
        the list of coordinate systems.
        """
        return self.__coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, coordinate_system):
        if coordinate_system is not None:
            if coordinate_system not in self.coordinate_systems_names:
                raise CoordinateSystemError(
                    coordinate_system, self.__element_id
                )
            self.__coordinate_system = coordinate_system
        else:
            if len(self.coordinate_systems_names) == 0:
                self.__coordinate_system = None
            elif "global" in self.coordinate_systems_names:
                self.__coordinate_system = "global"
            else:
                self.__coordinate_system = self.coordinate_systems_names[0]

    @property
    def bb(self):
        """the bounding box (xmin, ymin, xmax, ymax)"""
        return self.__bb

    @bb.setter
    def bb(self, bb):
        #
        if self.element is None:
            self.__bb = bb
            return
        #
        if bb is None:
            shape = get_extent(self.element, self.coordinate_system)
            bb_x = shape["x"]
            bb_y = shape["y"]
            bb = [bb_x[0], bb_y[0], bb_x[1], bb_y[1]]
        #
        self.__bb = bb

    @property
    def scaled_bb(self):
        """the scaled bounding box (xmin, ymin, xmax, ymax)"""
        if self.__scaled_bb is None:
            self.__scaled_bb = self.scale_bb()
        return self.__scaled_bb

    def __validate_element_id(self, element_id, coordinate_system):
        if element_id is None or isinstance(element_id, (DataTree, str)):
            return element_id
        if (
            not hasattr(element_id, "attrs")
            or "transform" not in element_id.attrs
        ):
            tform_id = (
                "global" if coordinate_system is None else coordinate_system
            )
            element_id.attrs["transform"] = {tform_id: Identity()}
        return element_id

    def get_element(self, element=None):
        """get the element"""
        if element is None:
            return self.element
        return element

    def transform_to_cs(self, element=None):
        """
        The transform for the element to the current stored coordinate system.

        Args:
            element: The element to get the transform for. If None, it will
                use the element_id provided during initialization.
        """
        element = self.get_element(element)
        if element is None:
            return Identity()
        return get_transformation(element, self.coordinate_system)

    def scale_bb(self, transform=None, element=None, bb=None):
        """scale the bounding box (xmin, ymin, xmax, ymax) to a transform"""
        bb = bb if bb else self.bb
        #
        if bb is None:
            return None
        element = self.get_element(element)
        #
        transform = transform if transform else self.transform_to_cs(element)
        #
        return get_transformed_aabb(
            transform.inverse().to_affine_matrix(("x", "y"), ("x", "y")), bb
        )


class ImageHandler(CoordinateSystems):
    """
    Handle the image when needed, mainly used by plotting methods.
    """

    def __init__(
        self,
        img: Union[DataArray, DataTree] = None,
        scale: Optional[int] = None,
        h: Optional[int] = 3,
        w: Optional[int] = 3,
        dpi: Optional[int] = 300,
        **kwargs: Any,
    ):
        super().__init__(element_id=img, **kwargs)
        self._get_base_transforms()
        self._h, self._w, self._dpi = h, w, dpi
        self._scale = self._get_scale(scale)

    def _get_base_transforms(self):
        """ """
        self.base_transforms = {}
        #
        if not isinstance(self.element, DataTree):
            return
        #
        for _scale in self.element.groups[1:]:
            self.base_transforms[_scale] = get_transformation(
                self.element[_scale].image, self.coordinate_system
            )

    def level_from_bb_and_axes(self) -> int:
        """
        Get the best resolution provided a bounding box and viewport size

        The viewport size, found by the hxw and dpi, best size around 1024x1024
        """
        #
        viewport_size = ((self._h * self._dpi), (self._w * self._dpi))
        scale = None
        #
        for scale, transform in self.base_transforms.items():
            # extent in scaled units
            bb = self.scale_bb(transform)
            extents = ((bb[3] - bb[1]), (bb[2] - bb[0]))
            #
            if extents[0] < viewport_size[0] or extents[1] < viewport_size[1]:
                return scale
        #
        return scale

    def _get_scale(self, scale=None):
        if isinstance(self.element, DataTree):
            scale = self.level_from_bb_and_axes() if scale is None else scale
            scale = f"scale{scale}" if isinstance(scale, int) else scale
            if scale not in self.element.groups:
                scale = f"/{scale}"
            if scale not in self.element.groups:
                raise ValueError(f"scale {scale} not found in image")
            return scale
        return None

    @property
    def image_at_scale(self):
        """
        Get the image at the selected scale
        """
        if self._scale is None:
            return self.element
        return self.element[self._scale]["image"]

    @property
    def scaled_transform_to_cs(self):
        """
        Get the transform at the selected scale

        Args:
            scale: The scale to get the transform for. If None, it will be
                determined automatically based on the bounding box and
                viewport size.

        Returns:
            The transform at the selected scale.
        """
        if self.base_transforms and self._scale:
            return self.base_transforms.get(self._scale)
        return self.transform_to_cs()

    @property
    def cropped_image(self):
        """
        Crop an image from a :class:`~spatialdata.SpatialData` dask image.

        Returns:
            The xarray cropped image
        """
        # get scale
        # get image at scale
        bb = self.scale_bb(self.scaled_transform_to_cs)
        return self.image_at_scale[:, bb[1] : bb[3], bb[0] : bb[2]]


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
        self.groups = dict(groups)
        self.column = self._process_column_input(column)
        self.var_index = var_index
        #
        self.table_name = table_name
        self.layer = layer

    def _process_column_input(self, column):
        """Process the `column` input into a consistent format."""
        if column is None:
            return column
        if isinstance(column, str):
            if ":" in column:
                return column.split(":")
            return column
        if isinstance(column, Mapping):
            warnings.warn(WARN.COLUMN_DEPRECATION, DeprecationWarning)
            self.groups.update(column)
            return next(iter(column))
        raise ColumnInputError(column)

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
            if isinstance(self.column, list):
                if self.column[0] in table.obsm:
                    tables_with_column_keys.append(_table_name)
            elif self.column in table.obs.columns:
                tables_with_column_keys.append(_table_name)
            elif self.column in table.var.columns:
                tables_with_column_keys.append(_table_name)
            elif self.column in table.var.index:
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
        self.table_name = tables[0]

    def handle_groups_filter(self, groups: Mapping[str, Any], table=None):
        """Handle the groups filter input."""
        if table is None:
            table = self.sdata[self.table_name]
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
        """Get the column data from the table."""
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


class ShapesHandler(CoordinateSystems):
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
        # self._get_elements_in_coordinate_system()
        self._sampleid = sampleid
        self._shapes = self.__parse_element_input(sdata, element_id)
        super().__init__(
            sdata=sdata,
            element_id=next(iter(self._shapes.values())),
            coordinate_system=coordinate_system,
            bb=bb,
        )
        #
        self._shape_filter = dict(groups)
        self.__parse_column_input(column, table_name)
        self.cmin = cmin
        self._elements_in_coordinate_system = {}
        #
        self.var_index = var_index
        self.layer = layer

    def _get_elements_in_coordinate_system(self) -> None:
        """Get the elements in the specified coordinate system."""
        if len(self.sdata.shapes) == 0:
            return
        for (
            element_cat,
            element_id,
            element,
        ) in self.sdata.gen_spatial_elements():
            if not element_cat == "shapes":
                continue
            tform = get_transformation(element, get_all=True)
            if self.coordinate_system in tform:
                self._elements_in_coordinate_system[element_id] = element
        #
        if len(self._elements_in_coordinate_system) == 0:
            raise ValueError(
                "No shapes found in the coordinate system: "
                f"'{self.coordinate_system}' to plot. "
            )

    def _find_shapes_element_id(self, sdata, shapes_element_id: str):
        """Find the shapes element ID in the spatial data."""
        if shapes_element_id not in sdata:
            shape_keys = lookup_element(
                sdata.shapes,
                shapes_element_id,
                sampleid=self._sampleid,
            )
        else:
            shape_keys = [shapes_element_id]
        #
        if len(shape_keys) > 1:
            raise ValueError(
                f"shapes_element_id: {shapes_element_id} corresponds to"
                f"multiple shapes: {shape_keys}. Please specify a single"
                "shape element ID."
            )
        #
        if len(shape_keys) == 0:
            raise ValueError(
                f"shapes_element_id: {shapes_element_id} not found in the "
                "spatial data."
            )
        #
        return shape_keys[0]

    def __parse_element_input(
        self,
        sdata,
        shapes_element_id: Optional[Union[str, list[str], GeoDataFrame]],
    ):
        """
        Retrieve and consolidate the shapes for plotting.
        """
        #
        if shapes_element_id is not None and not isinstance(
            shapes_element_id, list
        ):
            shapes_element_id = [shapes_element_id]
        #
        if shapes_element_id is None:
            #
            if self._sampleid is None:
                raise ValueError(
                    "shapes_element_id or sampleid input must be provided"
                )
            shapes_element_id = lookup_element(
                sdata.shapes, sampleid=self._sampleid
            )
        shapes = {}
        for i, shape in enumerate(shapes_element_id):
            if isinstance(shape, GeoDataFrame):
                shapes[i] = shape
            else:
                shape_keys = self._find_shapes_element_id(sdata, shape)
                shapes[shape_keys] = sdata[shape_keys]
        #
        if len(shapes) == 0:
            raise ValueError(
                "no shapes found to plot for shapes_element_id:"
                f" {shapes_element_id} and sampleid: {self._sampleid}"
            )
        #
        return shapes

    def __parse_column_input(self, column, table_name):
        #
        self._ganno = None
        self._table_utils = None
        if column is None and len(self._shape_filter) == 0:
            self.column = None
            return
        #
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
            column = next(iter(column))
        #
        self.column = column
        #
        for shape_key, shape in self._shapes.items():
            if self.column in shape.columns or self.column in shape.index.names:
                self._ganno = shape_key
                break
        #
        if self._ganno is not None and not set(self._shape_filter).issubset(
            self._shapes[self._ganno].columns
        ):
            raise ValueError(
                f"Column {self.column} found in the shapes element: "
                f"{self._ganno}. But some of the shape filters were not."
                "Either both the column and shape filters should be in the"
                "shapes element or both should be in the tables."
            )
        #
        if self._ganno is None:
            self._table_utils = TablesHandler(
                self.sdata,
                sampleid=self._sampleid,
                table_name=table_name,
                column=self.column,
                groups=self._shape_filter,
            )
            #
            self._table_utils.process_table_input(table_name)
            #
            _, _, instance_key = get_table_keys(
                self.sdata[self._table_utils.table_name]
            )
            # should also check the region
            for shape_key, shape in self._shapes.items():
                if (
                    instance_key in shape.columns
                    or instance_key in shape.index.names
                ):
                    self._ganno = shape_key
                    break
            #
            if self._ganno is None:
                raise ValueError(
                    f"Column {self.column} not found in the shapes element: "
                    f"{self._shapes.keys()}. Please provide a valid column."
                )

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
        if ":" in self.column or self.column is None:
            return table[np.array(ak.any(obsm_mask, axis=1))]
        #
        obsm_field = self._get_awkward_field_from_iter(table, self.column)
        #
        if self.column in table_groups:
            obsm_field = ak.firsts(obsm_field[obsm_mask])
        else:
            obsm_field = ak.sum(obsm_field[obsm_mask], axis=1)
        #
        return self.__get_obsm_column_data(table, obsm_field)

    def _get_table_data(self, table_groups):
        #
        normal_groups = {
            group: table_groups[group]
            for group in table_groups
            if ":" not in group
        }
        #
        table = self._table_utils.handle_groups_filter(normal_groups)
        return self.__handle_obsm_groups_filter(table_groups, table)

    def _get_column_data(self, table: AnnData, ganno: GeoDataFrame):
        """
        Add a column to the GeoDataFrame from the specified table.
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
        """
        if ganno.index.name and ganno.index.name not in ganno.columns:
            return ganno.reset_index(drop=False)
        return ganno

    def get_shapes(self):
        """
        Filter the geodataframe based on the bounding box and groups input.

        Also adds the column data to the geodataframe if a column is passed.
        """
        if self._ganno is None:
            ganno = concat(
                [
                    shape.reset_index(drop=False)
                    for shape in self._shapes.values()
                ]
            ).reset_index()
        else:
            ganno = self._shapes[self._ganno].reset_index(drop=False)
        #
        if self.scaled_bb is not None:
            bbox = box(*self.scaled_bb)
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
            and self.column in [None] + ganno.columns.tolist()
        ):
            return self.__reset_index(ganno)
        #
        table = self._get_table_data(table_groups)
        #
        if self.column is not None and ":" in self.column:
            obsm_field = self._get_awkward_field_from_iter(table, self.column)
            obsm_field = ak.firsts(obsm_field)
            table = self.__get_obsm_column_data(table, obsm_field)
        #
        ganno = self._get_column_data(table, ganno)
        #
        return self.__reset_index(ganno)
