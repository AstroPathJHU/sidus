"""basic utilities that the package uses"""

from collections.abc import MutableMapping
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor
from re import compile as re_compile
from typing import Union, Optional

from anndata._core.aligned_mapping import AxisArrays, AxisArraysView
from pandas import DataFrame, concat
from spatialdata import SpatialData, get_extent
from spatialdata.models import TableModel
from spatialdata.transformations import get_transformation
from spatialdata.transformations.transformations import Identity
from xarray.core.dataarray import DataArray


from ..shared._constants import DCONST


@dataclass(init=False)
class AttrsHandler:
    """
    Class for handling the ``spatialdata_attrs`` field with added keys.
    """

    sdata: SpatialData
    table_groups: defaultdict
    table_datatypes: defaultdict
    datatype_regions: defaultdict

    def __init__(self, sdata: SpatialData):
        #
        self.sdata: SpatialData = sdata
        self.__get_table_groups()
        self.__get_table_datatypes()
        self.__get_datatype_regions()

    def __get_table_groups(self):
        """
        Get groups with same merged key value
        """
        self.table_groups = defaultdict(list)
        #
        for table_key, table in self.sdata.tables.items():
            group = table.uns[TableModel.ATTRS_KEY][DCONST.MERGED_KEY]
            self.table_groups[group].append(table_key)
        #

    def __get_table_datatypes(self):
        """get datatypes"""
        self.table_datatypes = defaultdict(list)
        for table_key, table in self.sdata.tables.items():
            if table_key in self.table_groups:
                continue
            datatype = table.uns[TableModel.ATTRS_KEY][DCONST.DATATYPE_KEY]
            self.table_datatypes[datatype].append(table_key)

    def __get_datatype_regions(self):
        """get groups"""
        self.datatype_regions = defaultdict(list)
        for table_key, table in self.sdata.tables.items():
            if table_key in self.table_groups:
                continue
            datatype = table.uns[TableModel.ATTRS_KEY][DCONST.DATATYPE_KEY]
            region_key = table.uns[TableModel.ATTRS_KEY][
                TableModel.REGION_KEY_KEY
            ]
            self.datatype_regions[datatype].append(
                table.uns[TableModel.ATTRS_KEY][region_key]
            )


class DataView(AttrsHandler):
    """
    Base class for visuals in the spatial project.
    """

    def __init__(self, *args, dtype=None, table_name=None, **kwargs):
        #
        super().__init__(*args, **kwargs)
        #
        self.__table_name = self._validate_table_name(table_name, dtype)
        self.dtype = self._validate_dtype(dtype)
        #
        self.sample_keys = self.datatype_regions[dtype]
        self.table_keys = self.table_datatypes[dtype]

    @property
    def table_name(self) -> str:
        """primary table name for datatype"""
        return self.__table_name

    @property
    def var_view(self) -> DataFrame:
        """shortcut for :attr:`~anndata.AnnData.var` from anndata"""
        return self.sdata[self.table_name].var

    @property
    def obs_view(self) -> DataFrame:
        """shortcut for :attr:`~anndata.AnnData.obs` from anndata"""
        return self.sdata[self.table_name].obs

    @property
    def obsm_view(self) -> Union[AxisArrays, AxisArraysView]:
        """shortcut for :attr:`~anndata.AnnData.obsm` from anndata"""
        return self.sdata[self.table_name].obsm

    @property
    def uns_view(self) -> MutableMapping:
        """shortcut for :attr:`~anndata.AnnData.uns` from anndata"""
        return self.sdata[self.table_name].uns

    def _validate_table_name(self, table_name, dtype):
        #
        tables = [k for k, _ in self.sdata.tables.items()]
        merged_tables = self.lookup_element(self.sdata.tables, "merged")
        #
        if len(tables) == 0:
            raise ValueError("sdata must have tables element for DataView")
        if table_name is not None:
            if table_name in tables:
                return table_name
            raise ValueError("table_name is not a valid table")
        #
        if len(tables) == 1:
            return tables[0]
        #
        if len(merged_tables) == 1:
            return merged_tables[0]
        #
        if dtype is None:
            if len(merged_tables) > 0:
                return merged_tables[0]
            return tables[0]
        #
        merged_dtype_tables = self.lookup_element(
            self.sdata.tables, f"merged_{dtype}"
        )
        #
        if len(merged_dtype_tables) == 1:
            return merged_dtype_tables[0]
        return self.table_datatypes[dtype][0]

    def _validate_dtype(self, dtype=None):
        dtype_key = self.uns_view[TableModel.ATTRS_KEY][DCONST.DATATYPE_KEY]
        if dtype is not None and dtype != dtype_key:
            raise ValueError(
                "dtype of detected table does not match dtype input"
            )
        return dtype_key

    def uns_nested_dict_as_pd(
        self,
        key: str,
    ) -> DataFrame:
        """view a uns dict as a pandas df"""
        return (
            concat(
                {
                    k: DataFrame(v).T
                    for k, v in self.sdata[self.table_name].uns[key].items()
                },
                axis=0,
            )
            .swaplevel(0, 1)
            .sort_index()
        )

    def lookup_element(
        self,
        element,
        label: Optional[str] = "",
        sampleid: Optional[Union[str, int]] = None,
    ) -> list:
        """
        Lookup a key for a sample with a label in a spatial data element.

        Returns:
            A list of all matching keys.
        """
        if label == "":
            if sampleid is not None:
                searchable = re_compile(sampleid).match
            else:
                searchable = re_compile("").match
        else:
            if sampleid is not None:
                searchable = re_compile(f"{sampleid}_{label}").match
            else:
                searchable = re_compile(label).match
        return list(filter(searchable, list(element.keys())))


def update_sidus_attrs(
    sdata: SpatialData,
    table_key: str,
    datatype_key: Optional[str] = None,
    merged_key: Optional[str] = None,
    sampleid: Optional[str] = None,
) -> SpatialData:
    """
    Update the ``spatialdata_attrs`` in``sdata`` with *SIDUS* keys.

    Add the key input variables (defined in the parameters section below)
    to new named keys in the ``spatialdata_attrs`` of the
    :attr:`~anndata.AnnData.uns`. We call these the *SIDUS* keys.

    New ``spatialdata_attrs`` keys:
        - ``datatype_key`` (defaults to "rna")
        - ``merged_key`` (defaults to "merged")
        - ``default_coordinate_system_key``
            (defaults to "downscaled_hires")


    If a ``table_key`` and ``sampleid`` are added, rename the
    :attr:`~spatialdata.SpatialData.tables` ``table_key`` to
    ":term:`sampleid`\\_``datatype_key``".

    Args:
        sdata: A :class:`~spatialdata.SpatialData` to update.
        table_key: The table key to work on.
        datatype_key: A value specifying the ``datatype``. This will be added
            to a "datatype_key" in the ``spatialdata_attrs``
            (Defaults to "rna").
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the ``spatialdata_attrs`` (Defaults to "merged)".
        sampleid: If added will be appended with "_\\ ``datatype_key``" and
            the table will be renamed to this.

    Note:
        Defaults do not replace pre-existing values.
    """
    if datatype_key is None:
        sdata[table_key].uns[TableModel.ATTRS_KEY].setdefault(
            DCONST.DATATYPE_KEY, DCONST.RNA_MODALITY_ID
        )
    else:
        sdata[table_key].uns[TableModel.ATTRS_KEY][
            DCONST.DATATYPE_KEY
        ] = datatype_key
    #
    if merged_key is None:
        sdata[table_key].uns[TableModel.ATTRS_KEY].setdefault(
            DCONST.MERGED_KEY, DCONST.RNA_MODALITY_MERGED_KEY
        )
    else:
        sdata[table_key].uns[TableModel.ATTRS_KEY][
            DCONST.MERGED_KEY
        ] = merged_key
    #
    if table_key is not None and sampleid is not None:
        new_key = DCONST.LABEL_SPACER.join(
            (
                sampleid,
                sdata[table_key].uns[TableModel.ATTRS_KEY][DCONST.DATATYPE_KEY],
            )
        )
        #
        if new_key != table_key:
            sdata[new_key] = sdata[table_key]
            del sdata[table_key]
    #
    return sdata


class ImageHandler:
    """
    Handle the image when needed
    """

    @staticmethod
    def get_level_from_extent(extent: float) -> int:
        """
        Get the best resolution given an image size.
        """
        level = 0
        for level in range(1, 10):
            #
            if pow(2, 17 - (level + 1)) <= extent <= pow(2, 17 - level):
                break
        level = 9 - level
        return level

    #
    def level_from_bb_and_axes(
        self,
        bb_x: Union[tuple[int], list[int]],
        bb_y: Union[tuple[int], list[int]],
        h: Optional[int] = 3,
        w: Optional[int] = 3,
        dpi: Optional[int] = 300,
    ) -> int:
        """
        Get the best resolution provided a bounding box and viewport size

        The viewport size is found by the hxw and dpi.
        """
        # best size = 1024x1024
        tile_size = 256
        viewport_tiles = 4
        # default size of the output image
        px_size = viewport_tiles * tile_size
        output_size_tiles = (
            viewport_tiles / (px_size / (h * dpi)),
            viewport_tiles / (px_size / (w * dpi)),
        )
        #
        expected_y_tile_size = (bb_y[1] - bb_y[0]) / output_size_tiles[0]
        expected_x_tile_size = (bb_x[1] - bb_x[0]) / output_size_tiles[1]
        #
        return min(
            self.get_level_from_extent(expected_x_tile_size),
            self.get_level_from_extent(expected_y_tile_size),
            8,
        )

    def crop_image(
        self,
        sdata,
        element_id,
        bb: Union[tuple[int], list[int]] = None,
        scale: Optional[int] = None,
        default_coordinate_system: Optional[str] = None,
        **kwargs,
    ):
        """
        Crop an image from a :class:`~spatialdata.SpatialData` dask image.

        Args:
            sdata: :class:`~spatialdata.SpatialData` object
            element_id: name of element in sdata to crop
            bb: The bounding box to get (xmin, ymin, xmax, ymax).
                Defaults to None to get the whole image.
            scale: Specify a scale to use. Defaults to None and auto generates
                the best scale to use based on viewport size and optimal image
                size of 1024x1024.
            h: The height of the view port (defaults to 3)
            w: The width of the view port (defaults to 3)
            dpi: The dpi of the view port (defaults to 300)

        Returns:
            A tuple of the image and transformation to global coordate system

        """
        img = sdata[element_id]
        #
        if default_coordinate_system is None:
            if isinstance(img, DataArray):
                default_coordinate_system = next(iter(img.transform))
            else:
                default_coordinate_system = next(iter(img))
        #
        if bb is None:
            shape = get_extent(img, default_coordinate_system)
            bb_x = shape["x"]
            bb_y = shape["y"]
        else:
            bb_x = [bb[0], bb[2]]
            bb_y = [bb[1], bb[3]]
        #
        if isinstance(img, DataArray):
            scaled_img = img
        else:  # for data tree - needs generalizing
            if scale is None:
                scale = self.level_from_bb_and_axes(bb_x, bb_y, **kwargs)
            if isinstance(scale, int):
                scale = f"scale{scale}"
            scaled_img = img[scale]["image"]
        #
        transform = get_transformation(scaled_img, get_all=True)[
            default_coordinate_system
        ]
        #
        if isinstance(transform, Identity):
            sf = 1
        else:
            sf = transform.scale[0]
        #
        return (
            scaled_img[
                :,
                floor(bb_y[0] / sf) : ceil(bb_y[1] / sf),
                floor(bb_x[0] / sf) : ceil(bb_x[1] / sf),
            ],
            transform,
        )


def crop_sdata_image(*args, **kwargs):
    """
    Crop an image from a :class:`~spatialdata.SpatialData` dask image.

    Args:
        sdata: :class:`~spatialdata.SpatialData` object
        element_id: name of element in sdata to crop
        bb: The bounding box to get (xmin, ymin, xmax, ymax).
            Defaults to None to get the whole image.
        scale: Specify a scale to use. Defaults to None and auto generates the
            best scale to use based on viewport size and optimal image size
            of 1024x1024.
        h: The height of the view port (defaults to 3)
        w: The width of the view port (defaults to 3)
        dpi: The dpi of the view port (defaults to 300)
        default_coordinate_system: Base coordinate system for coordinates.
            Defaults to "scale0".

    Returns:
        A Dask array of the image

    .. seealso::

        :meth:`.ImageHandler.crop_image`
        :meth:`.ImageHandler.color_transformation`
    """
    _cropped_img, _ = ImageHandler().crop_image(*args, **kwargs)
    #
    return _cropped_img
