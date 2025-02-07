"""
Methods for accessing elements in with :class:`~spatialdata.SpatialData`.
"""

from collections.abc import Mapping
from math import ceil, floor
from types import MappingProxyType
from typing import Any, Optional, Union, Collection

from anndata import AnnData
from datatree import DataTree
from geopandas import GeoDataFrame
from numpy import ravel, where
from pandas import concat, Series
import scanpy as sc
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo
from shapely.geometry import box
from spatialdata import SpatialData, get_extent
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from spatialdata.transformations.transformations import Identity
from xarray.core.dataarray import DataArray

from .helpers import lookup_element, get_sidus_keys, DataTypeView
from ...shared._constants import DCONST
from ...shared._docs import _docstring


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

    def _get_tables_to_iter(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
    ) -> list:
        """
        Builds a list of tables to iter on based on the input.

        Args:
            on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform metrics only on the separate sample tables
                defined by having the same :term:`datatype_key`.
        """
        if self.dtview.table_name is not None:
            return [self.dtview.table_name]
        #
        table_names = []
        #
        if on_samples:
            table_names += self.dtview.table_keys
        if on_project and self.dtview.project_table_name not in table_names:
            table_names.append(self.dtview.project_table_name)

        return table_names

    def _apply_method(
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

    def _sc_qc_metrics(self, table_name: str, **kwargs) -> None:
        """
        Get QC metrics on a single qc metric.

        Runs :func:`scanpy.pp.calculate_qc_metrics` across the input tables
        setting some default values.

        Args:
            table_name: The table to run :func:`scanpy.pp.calculate_qc_metrics`
                on.
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and ``percent_top=None``.
        """
        kwargs.setdefault("inplace", True)
        kwargs.setdefault("log1p", True)
        kwargs.setdefault("percent_top", None)
        #
        sc.pp.calculate_qc_metrics(self.dtview.table(table_name), **kwargs)

    def sc_qc_metrics(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        **kwargs,
    ) -> None:
        """
        Get QC metrics iterating on the datatype tables.

        Runs :func:`scanpy.pp.calculate_qc_metrics` across the input tables
        setting some default values.

        Args:
            on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform metrics only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and ``percent_top=None``.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._sc_qc_metrics(c_table_name, **kwargs)

    def _validate_qc_metric_exist(self, table_name: str, **kwargs) -> None:
        """
        Validate mertics was run on a table by checking for "total_gene_counts"

        If not run then the QC metrics will be performed on the table.

        Args:
            table_name: The table to run :func:`scanpy.pp.calculate_qc_metrics`
                on.
            **kwargs: keyword arguments passed to
                :func:`scanpy.pp.calculate_qc_metrics`. Defaults
                are ``inplace=True``, ``log1p=True``, and for immune
                receptor data ``percent_top=None``.
        """
        if DCONST.TOTAL_COUNTS not in self.dtview.table(table_name).var.columns:
            self._sc_qc_metrics(table_name, **kwargs)

    def _qc_housekeeping_genes(self, table_name: str):
        adata = self.dtview.sdata[table_name]
        #
        adata.var["mt"] = adata.var_names.str.startswith("MT-")
        adata.var["ribo"] = adata.var_names.str.contains("^RP[SL]")
        adata.var["hb"] = adata.var_names.str.contains("^HB[^P]")

    def _filter_housekeeping_genes(
        self,
        table_name: str,
        filter_mt: Optional[bool] = True,
        filter_ribo: Optional[bool] = True,
        filter_hb: Optional[bool] = True,
    ):
        adata = self.dtview.sdata[table_name]
        #
        _filt = Series(False, index=adata.var.index)
        #
        if filter_mt:
            _filt = _filt | adata.var_names.str.startswith("MT-")
        if filter_ribo:
            _filt = _filt | adata.var_names.str.contains("^RP[SL]")
        if filter_hb:
            _filt = _filt | adata.var_names.str.contains("^HB[^P]")
        #
        del self.dtview.sdata[table_name]
        self.dtview.sdata[table_name] = adata[:, ~_filt].copy()

    def preprocess(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        filter_housekeeping: Optional[bool] = True,
        qc_metrics_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_genes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        filter_cells_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ):
        """
        Preprocess the data by running qc metrics and filter cells/genes.

        Args:
            on_project: Perform metrics only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform metrics only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            qc_metrics_kwargs: Keyword argument mapping for
                :func:`scanpy.pp.calculate_qc_metrics`.
            filter_genes_kwargs: Keyword argument mapping for
                :func:`scanpy.pp.filter_genes`.
            filter_cells_kwargs: Keyword argument mapping for
                :func:`scanpy.pp.filter_cells`.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        if filter_genes_kwargs:
            filter_genes_kwargs = dict(filter_genes_kwargs)
            filter_genes_kwargs.setdefault("min_cells", 1)
        #
        for c_table_name in table_names:
            #
            if filter_housekeeping:
                self._filter_housekeeping_genes(c_table_name)
            else:
                self._qc_housekeeping_genes(c_table_name)
                qc_metrics_kwargs = dict(qc_metrics_kwargs)
                qc_metrics_kwargs.setdefault("qc_vars", ["mt", "hb", "ribo"])
            #
            self._validate_qc_metric_exist(c_table_name, **qc_metrics_kwargs)
            #
            if filter_genes_kwargs:
                sc.pp.filter_genes(
                    self.dtview.table(c_table_name), **filter_genes_kwargs
                )
            #
            if filter_cells_kwargs:
                sc.pp.filter_cells(
                    self.dtview.table(c_table_name), **filter_cells_kwargs
                )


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
        groupby: Union[str, Mapping[str, Any]] = None,
        colorby: Union[str, Mapping[str, Any]] = None,
        var_index: str = None,
        layer=None,
    ):
        #
        self._sampleid = sampleid
        self.__parse_keys(column, groupby, colorby, var_index)
        _table_name = self.__get_table_with_column_key(sdata, table_name)
        self.table: AnnData = sdata[_table_name]
        if layer is None:
            self._x = self.table.X
        else:
            self._x = self.table.layers[layer]
        self.__get_key_groupings()

    # @staticmethod
    def __parse_key(self, key) -> list:
        """
        Process the `column` input into a consistent format.

        Args:
            column: Column for filtering or coloring geometries.

        Returns:
            Mapping[str, Any]: Standardized column mapping.
        """
        if key is None:
            return [None, [None]]
        if isinstance(key, str):
            return [key, [None]]
        if isinstance(key, Mapping):
            k = next(iter(key))
            value = [key[k]] if isinstance(key[k], (int, str)) else key[k]
            return [k, value]
        raise ValueError("input must be a string or a mapping.")

    def __parse_keys(self, column, groupby, colorby, var_index):
        """
        Process the `column` input into a consistent format.

        Args:
            column: Column for filtering, should be a single string indicating
                a var_name or obs field or a mapping indicating an obs field
                and values or filter on or a var field and values of that
                field to plot.

        Returns:
            Mapping[str, Any]: Standardized column mapping.
        """
        self.column = [column] if isinstance(column, str) else column
        self.var_index = var_index
        self.groupby = self.__parse_key(groupby)
        self.colorby = self.__parse_key(colorby)

    def __validate_table_name(self, sdata: SpatialData, table_name):
        """
        If the table name input is passed we validate it.

        The table name can be passed with or without the
        sampleid. We look up the table if no sampleid is attached,
        then we validate that the column name exists.
        """
        if table_name not in sdata.tables:
            # can just use a an extension rather than the full file name.
            tables = lookup_element(sdata.tables, table_name, self._sampleid)
            if len(tables) == 1:
                table_name = tables[0]
            else:
                raise ValueError(f"table name input is ambigious {table_name}")
        return table_name

    def __search_for_table(self, sdata: SpatialData):
        """
        If no table name is passed, we try to decode based on column names
        """
        tables_with_column_key = []
        #
        tables = lookup_element(sdata.tables, sampleid=self._sampleid)
        #
        for table_name in tables:
            table = sdata[table_name]
            if self.groupby[0] and self.groupby[0] not in table.obs.columns:
                continue
            if set(self.column).issubset(table.obs.columns):
                tables_with_column_key.append(table_name)
            if set(self.column).issubset(table.var.columns):
                tables_with_column_key.append(table_name)
            if set(self.column).issubset(table.var.index):
                tables_with_column_key.append(table_name)
        #
        if len(tables_with_column_key) == 0:
            raise ValueError("columns not in obs or a var index in tables")
        #
        if len(tables_with_column_key) > 1:
            print("warning about table ambiguity here")
        #
        return tables_with_column_key[0]

    def __get_table_with_column_key(self, sdata, table_name) -> str:
        if table_name is not None:
            return self.__validate_table_name(sdata, table_name)
        return self.__search_for_table(sdata)

    def __get_key_groupings(self):
        """ya ya ya"""
        if self.groupby[0] and self.groupby[1] == [None]:
            self.groupby[1] = self.table.obs[self.groupby[0]].unique().tolist()
        if self.colorby[0] and self.colorby[1] == [None]:
            self.colorby[1] = self.table.obs[self.colorby[0]].unique().tolist()

    def subset_data_on_column(self, column, group=None, color=None):
        """
        Subset the `table` for the column, group, and color specified.

        Args:
            column: Column name to add.
        """
        #
        g_mask = (
            self.table.obs[self.groupby[0]] == group
            if group
            else Series(True, index=self.table.obs.index)
        )
        c_mask = (
            self.table.obs[self.colorby[0]] == color
            if color
            else Series(True, index=self.table.obs.index)
        )
        #
        if column in self.table.obs.columns:
            return self.table.obs.loc[g_mask & c_mask, column].values
        # in var
        if self.var_index:
            temp = self.table.var.set_index(self.var_index)
            idx = temp.index.get_loc(column)
        else:
            idx = self.table.var.index.get_loc(column)
        #
        x = self._x[g_mask & c_mask, idx]
        if isspmatrix_coo(x):
            x = csr_matrix(x)  # COO not subscriptable
        if issparse(x):
            x.eliminate_zeros()
            x = x.todense()
        return ravel(x)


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
        table_name: Optional[str] = None,
    ):
        #
        self.sdata = sdata
        self.coordinate_system = coordinate_system
        self._sampleid = sampleid
        ganno, shape_keys = self.__parse_element_input(element_id)
        self.transform = shape_keys
        self.bb = bb
        #
        self._shape_filter = self.__process_column_input(column)
        self._table_name = table_name
        #
        self.shapes = self.__get_shapes(ganno)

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
        return ganno, shape_keys

    def __process_column_input(self, column):
        """
        Process the `column` input into a consistent format.

        Args:
            column: Column for filtering or coloring geometries.

        Returns:
            Mapping[str, Any]: Standardized column mapping.
        """
        if column is None:
            self.column = None
            return None
        if isinstance(column, str):
            self.column = column
            return {column: None}
        if isinstance(column, Mapping):
            self.column = next(iter(column))
            return column
        raise ValueError("`column` must be a string or a mapping.")

    def shape_label(self):
        """A label for the shape filter combination"""
        if self._shape_filter is None:
            return None
        filter_values = self._shape_filter[self.column]
        #
        if filter_values is None:
            col_name = self.column.replace("_", " ")
        else:
            if isinstance(filter_values, str):
                filter_strings = filter_values
            else:
                filter_strings = ",".join([str(v) for v in filter_values])
            col_name = f"{filter_strings}"
            #
        if isinstance(col_name, str):
            col_name = col_name.replace("_", " ").title()
        #
        return col_name

    def __validate_table_name(self, column) -> AnnData:
        """
        If the table name input is passed we validate it.

        The table name can be passed with or without the
        sampleid. We look up the table if no sampleid is attached,
        then we validate that the column name exists.
        """
        if self._table_name not in self.sdata.tables:
            tables = lookup_element(
                self.sdata.tables,
                self._table_name,
                self._sampleid,
            )
            if len(tables) == 1:
                self._table_name = tables[0]
            else:
                raise ValueError(
                    f"table name input is ambigious {self._table_name}"
                )
        table = self.sdata[self._table_name]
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

    def __search_for_table(self, column) -> AnnData:
        """
        If no table name is passed, we try to decode based on column names
        """
        tables_with_column_key = []
        #
        tables = lookup_element(self.sdata.tables, sampleid=self._sampleid)
        #
        for table_name in tables:
            table = self.sdata[table_name]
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
        return self.sdata[tables_with_column_key[0]]

    def __get_table_with_column_key(self, column) -> AnnData:
        #
        if self._table_name is not None:
            return self.__validate_table_name(column)
        #
        return self.__search_for_table(column)

    def __subset_data_on_column(self, ganno: GeoDataFrame, column: str, value):
        """
        Add a column to the GeoDataFrame from the specified table.

        Args:
            ganno: :class:`~geopandas.GeoDataFrame` to filter.
            column: Column name to add.

        Returns:
            :class:`~geopandas.GeoDataFrame`: Filtered
                :class:`~geopandas.GeoDataFrame`.
        """
        table = self.__get_table_with_column_key(column)
        _, _, instance_key = get_table_keys(table)
        #
        if ganno.index.name != instance_key:
            ganno = ganno.set_index(instance_key)
        #
        ganno = ganno.loc[ganno.index.notna()]
        #
        if column in ganno.columns:
            ganno = ganno.drop(columns=column)
        #
        if self._sampleid is not None:
            table = table[table.obs[get_sidus_keys(table)[2]] == self._sampleid]
        #
        common_mask = table.obs.loc[:, instance_key].isin(ganno.index)
        obs_indices = where(common_mask)[0]
        #
        if column in table.obs.columns:
            instances = table.obs.loc[common_mask, column].values
        else:  # in var
            if column not in table.var.index:
                table.var = table.var.set_index(column)
                idx = table.var.index.get_loc(value)
                value = None
            else:
                idx = table.var.index.get_loc(column)
            instances = table.X[obs_indices, idx]
            if isspmatrix_coo(instances):
                instances = csr_matrix(instances)  # COO not subscriptable
            if issparse(instances):
                instances.eliminate_zeros()
                instances = instances.todense()
            instances = ravel(instances)
        #
        ganno.loc[table.obs.loc[common_mask, instance_key], column] = instances
        #
        return ganno, value

    def _handle_shape_filter_input(self, gdf: GeoDataFrame):
        """
        Apply filters based on the `shape_filter` attribute.

        First, we determine if the datas to plot should be from the
        samples level or project level datasets. This is important
        for comparing when normalization of measurements is done on
        a project level basis.

        Next, we handle the input value for ``column`` which can be
        either a mapping or a string input.

        Args:
            gdf: :class:`~geopandas.GeoDataFrame` to filter.

        Returns:
            :class:`~geopandas.GeoDataFrame`: Filtered
                :class:`~geopandas.GeoDataFrame`.
        """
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
        if gdf.index.name and gdf.index.name not in gdf.columns:
            return gdf.reset_index(drop=False)
        return gdf

    def __get_shapes(self, ganno: GeoDataFrame):
        if ganno is None:
            return ganno
            #
        if self.bb is not None:
            bbox = box(*self.bb)
            ganno = ganno.loc[ganno.intersects(bbox)]
        #
        if self._shape_filter is not None:
            return self._handle_shape_filter_input(ganno)
        return ganno
