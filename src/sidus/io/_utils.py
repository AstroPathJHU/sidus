"""
Utilities for data input and output
"""

from dataclasses import dataclass
from typing import Optional, Union
from pathlib import Path

from anndata import AnnData
import dask
from geopandas import GeoDataFrame
from numpy import nan
from packaging.version import parse

# from pandas import DataFrame, CategoricalDtype, read_csv, concat
import pandas as pd
from pandas.api.types import is_string_dtype
from spatialdata import SpatialData
from spatialdata.models import (
    ShapesModel,
    Image2DModel,
    TableModel,
)
from spatialdata.transformations.transformations import (
    Identity,
    Scale,
    Sequence,
)
from spatialdata.transformations._utils import compute_coordinates
from xarray import DataArray, open_zarr, DataTree
import zarr

from sidus.shared._constants import (
    AstroPathCONST,
    MODALITYCONST,
    SpatialDataCONST as SDCONST,
    SIDUSCONST,
)
from sidus.tools._utils import _column_to_category, ImageProperties
from sidus.tools.sdata_utils._utils import (
    update_sidus_attrs,
    sidus_element_label,
)


def _readtsv(path, **kwargs):
    """
    Uses pandas to read a tsv file and return a pandas df
    """
    return pd.read_csv(path, sep="\t", **kwargs)


def _writetsv(data, path, index=False, **kwargs):
    """write a pandas dataframe to a tsv file"""
    data.to_csv(path, sep="\t", index=index, **kwargs)


@dataclass
class PathUtils:
    """
    Base class for utility methods when working with paths classes.

    This is a metaclass that has some utilities for editing and testing paths,
    wrapping the input into a :class:`~pathlib.Path` call so that the methods
    can be standardized.

    Using it as a base of all paths classes also allows setting up the
    argument documentation inheritance schema starting with this class, which
    is its more useful function.
    """

    @staticmethod
    def _path_join(
        value1: Union[Path, str],
        value2: Union[Path, str, list[Union[Path, str]]],
    ) -> Path:
        """
        :meth:`~pathlib.PurePath.joinpath` wrapper for reduced imports.

        Args:
            value1: left side of path join
            value2: right side of path join
        """
        if isinstance(value2, (tuple, list)):
            p = value1
            for v in value2:
                p = Path.joinpath(p, v)
            return p
        return Path.joinpath(value1, value2)

    @staticmethod
    def _path_name(path: Union[Path, str]) -> Path:
        """
        wrapper for getting the path name from an input path

        Args:
            path: the path to extract a path name from
        """
        return Path(path).parent

    @staticmethod
    def _parse_version(version_number):
        """
        parse a version number using version.parse to compare two versions
        as numbers

        Args:
            version_number: the version number to parse into numeric that can
                be compared.
        """
        return parse(version_number)

    @staticmethod
    def _replace_nan(data, mval=0):
        """
        replace nans with a value, default it 0

        Args:
            data: the data to replace
            mval: the value to replace nan with
        """
        return data.replace(nan, mval)

    def _compare_versions(self, version_1, version_2, is_greater=True):
        """
        compare two version numbers using ``packaging.version.parse``.
        Will return true if ``version_1`` > ``version_2`` and ``is_greater``
        is ``True``.

        Args:
            version_1: the left side of the comparison
            version_2: the right side of the comparison
            is_greater: check if ``version_1`` is greater than
                ``version_2`` (default: ``True``) else check the
                opposite
        """
        if is_greater:
            return self._parse_version(version_1) > self._parse_version(
                version_2
            )
        return self._parse_version(version_1) < self._parse_version(version_2)


def __get_spatial_keys_from_dataframe(
    data: pd.DataFrame,
    sample_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    label: Optional[str] = None,
):
    """
    Convert columns to correct types and find distinct regions.

    Args:
        data: A dataframe to get the keys from
        sampleid: The sampleid column (Defaults to "sampleid").
        instance_id: The instance key column (Defaults to "cellid").
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").

    Returns:
        Updated dataframe and unique regions
    """
    if not is_string_dtype(data[sample_id]):
        data[sample_id] = data[sample_id].astype(str)
    data[sample_id] = data[sample_id].astype("category")
    #
    if "ptype" in data.columns and not isinstance(
        data["ptype"], pd.CategoricalDtype
    ):
        data["ptype"] = data["ptype"].astype(int)
        data["ptype"] = data["ptype"].astype("category")
    # sample_keys
    samples = list(data[sample_id].unique())
    #
    if label is None:
        label = sidus_element_label(
            samples[0], MODALITYCONST.MIF_DATATYPE, True
        )
    #
    if region_id not in data.columns:
        raise ValueError("add region_id to data")
    _column_to_category(data, region_id)
    regions = list(data[region_id].unique())
    #
    return data, regions, label, samples


# pylint: disable=too-many-positional-arguments
# pylint: disable=too-many-branches
def add_table_from_dataframe(
    sdata: SpatialData,
    cells: pd.DataFrame,
    expression_ids: list[str],
    metadata_ids: list[str] = None,
    sample_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
    region_id: Optional[str] = TableModel.REGION_KEY,
    instance_id: Optional[str] = AstroPathCONST.CELLID,
    coordinate_ids: Optional[list[str]] = None,
    label: Optional[str] = None,
    datatype_key: Optional[str] = "misc",
    modality_key: Optional[str] = "misc",
    merged_key: Optional[str] = None,
    uns: Optional[dict] = None,
):
    """
    Add a :class:`~pandas.DataFrame` to the tables element.

    The input is converted to a :class:`~anndata.AnnData` which
    is subsequently added to the :class:`~spatialdata.SpatialData`
    :attr:`~spatialdata.SpatialData.tables` with
    :meth:`spatialdata.models.TableModel.parse`.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        cells: A :class:`~pandas.DataFrame` to add to the instance.
        expression_ids: A list of expression columns to use for the
            `var` elements of :class:`~anndata.AnnData`.
        sample_id: The sampleid column (Defaults to "sampleid").
        region_key: The region_key column (Defaults to "region")
            and is added filled with "sampleid_X_cells_boundaries"
            if not already present.
        instance_id: The column to use for the
            :class:`~spatialdata.SpatialData` instance key (Defaults
            to 'cellid').
        coordinate_ids: A list of coordinate columns to use
            (Defaults to 'px', 'py').
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").
        datatype_key: for :term:`sidus attributes` (Defaults to "misc")
        modality_key: for :term:`sidus attributes` (Defaults to "misc")
        merged_key: for :term:`sidus attributes` (Defaults to "merged")
    """
    #
    cells.columns = map(str.lower, cells.columns)
    cells, regions, label, sampleids = __get_spatial_keys_from_dataframe(
        cells, sample_id, region_id, label
    )
    #
    if coordinate_ids is None:
        coordinate_ids = SIDUSCONST.CELLS_POSITIONS
    #
    metadata_ids = list(cells.columns) if metadata_ids is None else metadata_ids
    metadata_ids = [
        col
        for col in metadata_ids
        if col not in expression_ids + coordinate_ids and col in cells.columns
    ]
    #
    adata = AnnData(
        X=cells[expression_ids].to_numpy(),
        obs={"obs_names": cells[instance_id].astype(str)},
        var=pd.DataFrame(index=expression_ids),
        obsm={SDCONST.SPATIAL: cells[coordinate_ids].to_numpy()},
    )
    cells.index = cells.index.astype(str)
    adata.obs = cells.loc[:, metadata_ids]
    sdata[label] = TableModel.parse(
        adata,
        instance_key=instance_id,
        region=regions,
        region_key=region_id,
    )
    if uns is not None:
        sdata[label].uns["astropath_keys"] = uns
    #
    update_sidus_attrs(
        sdata,
        table_key=label,
        datatype_key=datatype_key,
        modality_key=modality_key,
        merged_key=merged_key,
        sampleid=sampleids,
    )


def add_image(sdata: SpatialData, image, label: str, **kwargs):
    """
    Add an image to the `sdata` setting default coordinate systems and dims.

    This is useful for adding altered images to the object.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        image: The image to add.
        label: The label to use for the image in the
            :class:`~spatialdata.SpatialData`.
        **kwargs: Keyword arguments passed to
            :meth:`spatialdata.models.Image2DModel.parse`.
    """
    #
    kwargs = dict(kwargs)
    kwargs.setdefault(
        "transformations",
        {
            SDCONST.SCALE0: Identity(),
            SDCONST.GLOBAL_CS: Identity(),
        },
    )
    if not isinstance(image, DataArray):
        kwargs.setdefault("dims", SDCONST.DEF_IMAGE_DIMS)
    #
    sdata.images[label] = Image2DModel.parse(image, **kwargs)


def add_shape(
    sdata: SpatialData,
    shape: GeoDataFrame,
    label: str,
    append: bool = False,
    **kwargs,
):
    """
    Add shapes with default coordinate systems.

    Runs :meth:`spatialdata.models.ShapesModel.parse` and assigns
    the shape to the :class:`~spatialdata.SpatialData` with the specified
    `label`. By default this will also add the 'global' and 'scale0'
    as
    :class:`~spatialdata.transformations.Identity`
    transformations for the shape.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        shape: The :class:`~geopandas.GeoDataFrame` data to parse (see
            :meth:`spatialdata.models.ShapesModel.parse` for details
            on input).
        label: The label to use for the geometry in the
            :class:`~spatialdata.SpatialData`.
        append: Logical switch to append if an element already exists
            with the provided `label`.
        **kwargs: Keyword arguments passed to
            :meth:`spatialdata.models.ShapesModel.parse`.
    """
    kwargs = dict(kwargs)
    kwargs.setdefault(
        "transformations",
        {
            SDCONST.SCALE0: Identity(),
            SDCONST.GLOBAL_CS: Identity(),
        },
    )
    # if AstroPathCONST.CELLID in shape.columns:
    #    shape[AstroPathCONST.CELLID] = shape[AstroPathCONST.CELLID].astype(str)
    if append and label in sdata.shapes:
        anno = sdata.shapes[label].copy()
        del sdata.shapes[label]
        sdata.shapes[label] = ShapesModel.parse(
            pd.concat([anno, shape]).reset_index(drop=True),
            **kwargs,
        )
    else:
        sdata.shapes[label] = ShapesModel.parse(shape, **kwargs)


def _get_data_from_ome_image(image_path, level):
    """
    Get data and c_coords from a single OME image scale.
    """
    darr = dask.array.from_zarr(image_path, component=str(level))
    xdata = DataArray(darr, dims=("c", "y", "x"), name="image")
    #
    z = zarr.open(image_path)
    c_coords = [c["label"] for c in z.attrs["omero"]["channels"]]
    #
    return xdata, c_coords


def _get_data_from_image(image_path, scale_name):
    """
    Get data and c_coords from a single image scale.
    """
    xdata = open_zarr(
        image_path, group=scale_name, chunks={"y": 2048, "x": 2048, "c": -1}
    )
    #
    c_coords = xdata.coords["c"].values.tolist()
    return xdata["image"].transpose("c", "y", "x"), c_coords


def _add_image_scale(image_path, level, scale_name, is_ome):
    """
    Add a single image scale to the :class:`~xarray.DataTree`.

    This function reads an image from the specified path and creates a
    single scale from the original image. The scale is represented as a
    :class:`~spatialdata.models.Image2DModel` object, which can be added to a
    :class:`~spatialdata.SpatialData` object.
    """
    if is_ome:
        xdata, c_coords = _get_data_from_ome_image(image_path, level)
    else:
        xdata, c_coords = _get_data_from_image(image_path, scale_name)
    #
    _scale = pow(2, level)
    im_scale = {"x": _scale, "y": _scale}
    #
    transform = Identity()
    if level == 0:
        transform = Identity()
    else:
        transform = Sequence(
            [Scale([_scale, _scale], axes=("x", "y")), Identity()]
        )
    #
    im = Image2DModel.parse(
        xdata,
        scale=im_scale,
        transformations={SDCONST.GLOBAL_CS: transform},
        c_coords=c_coords,
    )
    im.attrs["source_path"] = str(image_path)
    im.attrs["group"] = scale_name
    return im.to_dataset(name="image", promote_attrs=True)


def read_multiscale_image(image_path: Union[Path, str]) -> DataTree:
    """
    Read a multiscale :class:`~xarray.DataTree` from a zarr store.

    This function reads an image from the specified path and creates a
    multiscale representation of the image by generating multiple scales
    from the original image. Each scale is represented as a separate
    :class:`~spatialdata.models.Image2DModel` object, which can be added to a
    :class:`~spatialdata.SpatialData` object.

    Args:
        image_path: The path to the image file.
        n_scales: The number of scales to generate from the image.
    """
    z = zarr.open(image_path, mode="r")
    is_ome = "multiscales" in z.attrs
    #
    data_objects = {}
    for level, scale_name in enumerate(z.keys()):
        scale_id = scale_name if "scale" in scale_name else f"scale{level}"
        data_objects[scale_id] = _add_image_scale(
            image_path, level, scale_name, is_ome
        )
    img = compute_coordinates(DataTree.from_dict(data_objects))
    img.attrs["source_path"] = str(image_path)
    return img


def _ngff_transform_from_xarray(image: DataArray) -> dict:
    """
    Get the NGFF transformation from spatial image.

    Args:
        image: The spatial image.
    """
    properties = ImageProperties.from_spatial_image(image)
    prop_dict = properties.as_dict
    #
    ngff_transformation = []
    #
    if prop_dict["spacing"] != [1.0] * properties.ndim:
        transform = {
            "type": "scale",
            "scale": [properties.spacing[0], properties.spacing[1]],
        }
        ngff_transformation.append(transform)
    #
    if prop_dict["origin"] != [0.5] * properties.ndim:
        transform = {
            "type": "translation",
            "translation": [properties.origin[0], properties.origin[1]],
        }
        ngff_transformation.append(transform)
    #
    if not ngff_transformation:
        return {"type": "identity"}
    #
    if len(ngff_transformation) > 1:
        return {
            "type": "sequence",
            "transformations": ngff_transformation,
        }
    #
    return ngff_transformation[0]


class NGFFTransformsParser:
    """
    Parser for NGFF transformations and resolving them to a standard format.
    """

    def __init__(
        self,
        transforms: list,
        axes: list,
        coordinate_systems: Optional[list] = None,
    ):
        self._input_transforms = transforms
        self._axes = axes
        self.coordinate_systems = coordinate_systems

    @property
    def coordinate_systems(self):
        """
        Get the coordinate systems as a dictionary mapping names to definitions
        """
        return self._coordinate_systems

    @coordinate_systems.setter
    def coordinate_systems(self, value):
        #
        if value is None:
            self._coordinate_systems = {}
        else:
            self._coordinate_systems = {cs["name"]: cs for cs in value}

    @staticmethod
    def _get_spatial_axes(axes):
        return [axis for axis in axes if axis["type"] == "space"]

    def _parse_transform_spatial_axes(self, transform, transform_type, axes):
        """
        Parse the spatial axes from a transformation definition.
        """
        #
        spatial_axes = self._get_spatial_axes(axes)
        #
        if transform_type in ("scale", "translation"):
            #
            if len(spatial_axes) == len(transform):
                return transform
            #
            if len(axes) == len(transform):
                return [
                    t
                    for axis, t in zip(axes, transform)
                    if axis["type"] == "space"
                ]
        #
        if transform_type in ("rotation", "affine"):
            #
            if len(spatial_axes) == len(transform[0]):
                return transform
            #
            if len(axes) == len(transform[0]):
                return [
                    [
                        t
                        for axis, t in zip(axes, transform_row)
                        if axis["type"] == "space"
                    ]
                    for transform_row in transform
                ]
            #
        raise ValueError(
            f"Could not resolve transformation: {transform} from axes {axes}. ",
            "Expected a parameter for each axis or each spatial axis.",
        )

    def _parse_ngff_transform(self, transform):
        #
        spatial_axes = self._get_spatial_axes(self._axes)
        axes = self._axes
        #
        if "input" not in transform:
            transform["input"] = {"name": "raw", "axes": spatial_axes}
        elif isinstance(transform["input"], str):
            transform["input"] = {
                "name": transform["input"],
                "axes": spatial_axes,
            }
        #
        if "output" not in transform:
            transform["output"] = {"name": "physical", "axes": spatial_axes}
        elif isinstance(transform["output"], str):
            coordinate_system = self.coordinate_systems.get(
                transform["output"], {}
            )
            axes = coordinate_system.get("axes", self._axes)
            spatial = self._get_spatial_axes(axes)
            transform["output"] = {"name": transform["output"], "axes": spatial}
        #
        transform_type = transform["type"]
        #
        if transform_type in ("scale", "translation", "rotation", "affine"):
            transform[transform_type] = self._parse_transform_spatial_axes(
                transform[transform_type], transform_type, axes
            )
        elif transform_type == "sequence":
            #
            updated_transforms = []
            for t in transform["transformations"]:
                _type = t["type"]
                t[_type] = self._parse_transform_spatial_axes(
                    t[_type], _type, axes
                )
                updated_transforms.append(t)
            #
            transform["transformations"] = updated_transforms
            #
        return transform

    def _validate_output_coordinate_systems(self, transforms):
        #
        output_cs = [t["output"]["name"] for t in transforms]
        #
        if output_cs.count("physical") > 1:
            raise ValueError(
                "Multiple transformations have the 'physical' output "
                "coordinate system defined. This may be a result of "
                "multiple transformations missing output coordinate system "
                "definitions. Only one output coordinate transformation can "
                "have a missing definition, which is taken "
                "to specify the physical coordinate system."
            )
        #
        if len(set(output_cs)) != len(output_cs):
            raise ValueError(
                "output coordinate systems must be unique across "
                f"transformations, found duplicates in {output_cs}."
            )

    def parse_ngff_transforms(self) -> list[dict]:
        """
        Parse ngff transforms from the input image attributes if they exist.
        """
        #
        ngff_transforms = []
        #
        for t in self._input_transforms:
            ngff_transforms.append(self._parse_ngff_transform(t))
        #
        output_cs = [t["output"]["name"] for t in ngff_transforms]
        #
        if "global" not in output_cs:
            spatial_axes = self._get_spatial_axes(self._axes)
            global_transform = {
                "input": {"name": "raw", "axes": spatial_axes},
                "output": {"name": "global", "axes": spatial_axes},
                "type": "identity",
            }
            ngff_transforms.append(global_transform)
        #
        self._validate_output_coordinate_systems(ngff_transforms)
        #
        return ngff_transforms


def _parse_ngff_transforms(
    transforms: list[dict],
    axes: list,
    coordinate_systems: Optional[list] = None,
) -> list[dict]:
    """
    Parse ngff transforms from the input image attributes if they exist.

    Args:
        transforms: The list of transformations to parse.
        axes: The list of axes from the image attributes.
        coordinate_systems: The list of coordinate systems from the image
            attributes.
    """
    parser = NGFFTransformsParser(transforms, axes, coordinate_systems)
    return parser.parse_ngff_transforms()
