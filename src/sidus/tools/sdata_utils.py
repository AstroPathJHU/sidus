"""basic utilities that the package uses"""

from collections.abc import MutableMapping, Mapping
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor
from re import compile as re_compile
from typing import Union, Optional, Any

from anndata._core.aligned_mapping import AxisArrays, AxisArraysView
from geopandas import GeoDataFrame
from pandas import DataFrame, concat
from shapely.geometry import box
from spatialdata import SpatialData, get_extent
from spatialdata.models import TableModel, get_table_keys
from spatialdata.transformations import get_transformation
from spatialdata.transformations.transformations import Identity
from xarray.core.dataarray import DataArray


from ..shared._constants import DCONST, SIDUSCONST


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
    if SIDUSCONST.ATTRS_KEY not in sdata[table_key].uns:
        sdata[table_key].uns[SIDUSCONST.ATTRS_KEY] = {}
    #
    if datatype_key is not None:
        sdata[table_key].uns[SIDUSCONST.ATTRS_KEY][
            SIDUSCONST.DATATYPE_KEY
        ] = datatype_key
    #
    if merged_key is not None:
        sdata[table_key].uns[SIDUSCONST.ATTRS_KEY][
            SIDUSCONST.MERGED_KEY
        ] = merged_key
    #
    if sampleid is not None:
        sdata[table_key].uns[SIDUSCONST.ATTRS_KEY][
            SIDUSCONST.SAMPLEID_KEY
        ] = sampleid
        new_key = DCONST.LABEL_SPACER.join(
            (
                sampleid,
                sdata[table_key].uns[SIDUSCONST.ATTRS_KEY][
                    SIDUSCONST.DATATYPE_KEY
                ],
            )
        )
        #
        if new_key != table_key:
            sdata[new_key] = sdata[table_key]
            del sdata[table_key]
    #
    return sdata


def sidus_element_label(
    sampleid: str,
    element_label: str,
    sample_label: Optional[Union[bool, str]] = None,
) -> str:
    """Generalize element label creation"""
    if sample_label is not None:
        if isinstance(sample_label, bool):
            return DCONST.LABEL_SPACER.join(
                (SIDUSCONST.SAMPLE_LABEL, sampleid, element_label)
            )
        return DCONST.LABEL_SPACER.join((sample_label, sampleid, element_label))
    return DCONST.LABEL_SPACER.join((sampleid, element_label))


def lookup_element(
    element,
    label: Optional[str] = "",
    sampleid: Optional[Union[str, int]] = None,
) -> list:
    """
    Lookup an ``element`` for a ``sampleid`` with a ``label``.

    :class:`.AstroSample` labels the elements by prefixing with
    "sampleid\\_\\ ``sampleid``\\_<element_identifier>".
    We can then lookup sample specific elements with this method.
    Below are examples of different elements with this label format.

    Default Images Labels:
        - "sampleid\\_\\ ``sampleid``\\_image"
        - EX: "sampleid_1_image"

    Default Annotations Labels:
        - "sampleid\\_\\ ``sampleid``\\_\\annotations"
        - EX: "sampleid_1_annotations"

    Default Cells Labels:
        - "sampleid\\_\\ ``sampleid``\\_\\cell_geoms"
        - "sampleid\\_\\ ``sampleid``\\_\\cell_points"
        - "sampleid\\_\\ ``sampleid``\\_\\cell_geoms"

    .. note::

        Spaces in annotation names from the database are replaced with
        "-".

    Args:
        element: The spatial data element to perform the lookup on
            (EX: 'images', 'shapes', 'tables').
        label: A specific :class:`.AstroSample` label (EX: "_images_",
            "_rgb_", "_cell_geoms", "_annotations", ...).
        sampleid: By default, the lookup is performed using the
            current ``sampleid``, passing a
            sampleid will lookup keys for that sample instead.

    Returns:
        A list of all matching keys.
    """
    if sampleid is not None:
        search_str = DCONST.LABEL_SPACER.join(
            (
                f"^(?:{SIDUSCONST.SAMPLE_LABEL}",
                f")?{sampleid}",
            )
        )
    else:
        search_str = ""
    if label != "":
        search_str = DCONST.LABEL_SPACER.join((search_str, label))
    return list(filter(re_compile(search_str).match, list(element.keys())))


@dataclass(init=False)
class AttrsHandler:
    """
    Class for handling the ``spatialdata_attrs`` field with added keys.
    """

    sdata: SpatialData
    table_groups: defaultdict
    table_datatypes: defaultdict
    datatype_regions: defaultdict
    datatype_samples: defaultdict

    def __init__(self, sdata: SpatialData):
        #
        self.sdata: SpatialData = sdata
        self.__get_table_groups()
        self.__get_table_datatypes()
        self.__get_datatype_regions()
        self.__get_datatype_samples()

    def __get_table_groups(self):
        """
        Get groups with same merged key value
        """
        self.table_groups = defaultdict(list)
        #
        for table_key, table in self.sdata.tables.items():
            group = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]
            self.table_groups[group].append(table_key)

    def __get_table_datatypes(self):
        """get datatypes"""
        self.table_datatypes = defaultdict(list)
        for table_key, table in self.sdata.tables.items():
            if table_key in self.table_groups:
                continue
            datatype = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.DATATYPE_KEY]
            self.table_datatypes[datatype].append(table_key)

    def __get_datatype_regions(self):
        """get groups based on regions"""
        self.datatype_regions = defaultdict(list)
        for table_key, table in self.sdata.tables.items():
            if table_key in self.table_groups:
                continue
            datatype = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.DATATYPE_KEY]
            self.datatype_regions[datatype].append(
                table.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY]
            )

    def __get_datatype_samples(self):
        """get groups based on regions"""
        self.datatype_samples = defaultdict(list)
        for table_key, table in self.sdata.tables.items():
            if table_key in self.table_groups:
                continue
            datatype = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.DATATYPE_KEY]
            self.datatype_samples[datatype].append(
                table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.SAMPLEID_KEY]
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
        merged_tables = lookup_element(self.sdata.tables, sampleid="merged")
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
        merged_dtype_tables = lookup_element(
            self.sdata.tables, label=dtype, sampleid="merged"
        )
        #
        if len(merged_dtype_tables) == 1:
            return merged_dtype_tables[0]
        return self.table_datatypes[dtype][0]

    def _validate_dtype(self, dtype=None):
        dtype_key = self.uns_view[SIDUSCONST.ATTRS_KEY][SIDUSCONST.DATATYPE_KEY]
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


class ImageHandler:
    """
    Handle the image when needed, mainly used by plotting methods.
    """

    def __init__(
        self,
        sdata: SpatialData = None,
        sampleid: str = None,
        element_id: Optional[str] = None,
        bb: Union[tuple[int], list[int]] = None,
        scale: Optional[int] = None,
        coordinate_system: Optional[str] = None,
        invert_y: bool = False,
        h: Optional[int] = 3,
        w: Optional[int] = 3,
        dpi: Optional[int] = 300,
    ):
        if sdata is None:
            self._img = None
            self.coordinate_system = coordinate_system
            self.bb = bb
        else:
            self.__get_img(sdata, sampleid, element_id)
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
        Build an instance from a predefined :class:`.AstroDB`.

        Args:
            sdata: A :class:`~spatialdata.SpatialData` object to load the
                data into.
        """
        return cls(sdata=None, bb=bb, coordinate_system=coordinate_system)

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

    def __get_img(self, sdata, sampleid, image_element_id):
        #
        # if image element id is provided validate it
        # otherwise check for the default element name
        #
        if image_element_id is not None:
            if image_element_id in sdata:
                image_element_id = [image_element_id]
            else:
                raise ValueError(image_element_id)
        elif sampleid is not None:
            image_element_id = lookup_element(sdata.images, "image", sampleid)
            if len(image_element_id) == 0:
                image_element_id = lookup_element(sdata.images, "", sampleid)
        elif len(sdata.images) == 1:
            image_element_id = list(sdata.images.keys())
        else:
            raise ValueError(
                " ".join(
                    (
                        "If more than one image then image_element_id",
                        " or sampleid input must be provided",
                    )
                )
            )
        #
        if len(image_element_id) == 0:
            raise ValueError("image element to plot could not be found")
        #
        self._img = sdata[image_element_id[0]]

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
    """
    return ImageHandler(*args, **kwargs).crop_image()


class ShapesHandler(DataView):
    """
    Handle the shapes when needed, mainly used by plotting methods.
    """

    def __init__(
        self,
        *args,
        sampleid: str,
        bb: Union[tuple[int], list[int]] = None,
        coordinate_system: Optional[str] = None,
        element_id: Optional[Union[str, list[str], GeoDataFrame]] = None,
        column: Union[str, Mapping[str, Any]] = None,
        table_name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #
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
        else:  # a single shape element is passed
            shape_keys = [shapes_element_id]
        #
        if len(shape_keys) > 0:
            # combine all of the shapes to plot into a single geodataframe
            ganno = concat(
                [self.sdata.shapes[shape_key] for shape_key in shape_keys]
            ).reset_index(drop=False)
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
                filter_strings = ",".join(filter_values)
            col_name = f"{self.column}: {filter_strings}"
            #
        if isinstance(col_name, str):
            col_name = col_name.replace("_", " ")
        #
        return col_name

    def __validate_table_name(self, data_to_subset, column):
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

    def __subset_data_on_column(self, ganno: GeoDataFrame, column: str):
        """
        Add a column to the GeoDataFrame from the specified table.

        Args:
            ganno: :class:`~geopandas.GeoDataFrame` to filter.
            column: Column name to add.

        Returns:
            :class:`~geopandas.GeoDataFrame`: Filtered
                :class:`~geopandas.GeoDataFrame`.
        """
        table = self.__get_table_with_column_key(self.sdata, column)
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
            instance_mask = table.obs[region_key] == self._sampleid
        else:
            instance_mask = slice(None)
        #
        common_indices = ganno.index.intersection(
            table.obs.loc[instance_mask].index
        )
        #
        if column in table.obs.columns:
            instances = table.obs.loc[common_indices, column].values
        else:  # in var
            if column not in table.var.index:
                table.var.set_index(column, inplace=True)
            idx = table.var.index.get_loc(column)
            obs_indicies = table.obs.index.get_indexer(common_indices)
            instances = table.X[obs_indicies, idx]
        #
        ganno.loc[common_indices, column] = instances
        #
        return ganno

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
                gdf = self.__subset_data_on_column(gdf, column)
            if value is not None:
                gdf = gdf[
                    gdf[column].isin(
                        value if isinstance(value, list) else [value]
                    )
                ]
        #
        return gdf.reset_index(drop=False)

    def __get_shapes(self, ganno: GeoDataFrame):
        if ganno is None:
            return ganno
            #
        if self.bb is not None:
            bbox = box(*self.bb)
            ganno = ganno[ganno.intersects(bbox)]
        #
        if self._shape_filter is not None:
            return self._handle_shape_filter_input(ganno.copy())
        return ganno.copy()
