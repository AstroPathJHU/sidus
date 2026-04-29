"""
Module to hold classes and functions for reading different types of images.
"""

from abc import abstractmethod
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import dask.array as da
import numpy as np
from multiscale_spatial_image import to_multiscale
from ome_zarr.io import ZarrLocation
from ome_zarr.reader import Multiscales, Reader
from spatialdata._io._utils import _get_transformations_from_ngff_dict
from spatialdata.transformations._utils import _set_transformations
from spatial_image import to_spatial_image
import tifffile
from xarray import DataArray, DataTree, open_zarr, Dataset
import zarr

from sidus.io._transforms import (
    DEFAULT_COORDINATE_SYSTEM,
    _ngff_transform_from_xarray,
    _parse_ngff_transforms,
)


class ImageType(str, Enum):
    """Types of images supported."""

    DATAARRAY = "dataarray"
    DATATREE = "datatree"
    OMEZARR = "ome_zarr"
    NDPI = "ndpi"


ImageInputTypes = Union[
    Path,
    str,
    DataArray,
    DataTree,
    da.Array,
    np.ndarray,
]


class ImageReaderBase:
    """
    Base class for image reading operations.
    """

    _type: ImageType = None

    def __init__(self, image_path: ImageInputTypes):
        self._image_path = image_path

    @property
    def type(self) -> ImageType:
        """Image type."""
        return self._type

    @abstractmethod
    def read(self, **kwargs):
        """Read the image and return as a DataArray."""

    @staticmethod
    def _default_coordinate_system(image: Optional[DataArray] = None) -> dict:
        """A default coordinate system for images."""
        axes = [
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
        ]
        if image is not None and image.ndim >= 4:
            axes.insert(0, {"name": "z", "type": "space", "unit": "micrometer"})
        #
        return {
            DEFAULT_COORDINATE_SYSTEM: {
                "name": DEFAULT_COORDINATE_SYSTEM,
                "axes": axes,
            }
        }

    @staticmethod
    def _validate_image_dims(
        image: Union[np.ndarray, da.Array, DataArray],
        input_dims: Optional[list] = None,
    ) -> DataArray:
        """
        Check for the correct number of and the channel dimension is first.

        If the channel dimension is not first, move it to the front.

        Args:
            image: The image to check.
            input_dims: The expected dimensions of the image. If None, will
                attempt to infer the channel dimension as the smallest
                dimension.
        """
        if image.ndim < 2 or image.ndim > 4:
            raise ValueError(
                "Unsupported image shape. Must be 2D or 3D with channel "
                f"dimension or 4D with z dimension. Got shape {image.shape}."
            )
        #
        if image.ndim == 2:
            return image
        #
        if isinstance(image, DataArray):
            #
            if image.ndim == 3:
                if image.dims == ("c", "y", "x"):
                    return image
                return image.transpose("c", "y", "x")
            #
            if image.ndim == 4:
                if image.dims == ("c", "z", "y", "x"):
                    return image
                return image.transpose("c", "z", "y", "x")
        #
        if not isinstance(image, (np.ndarray, da.Array)):
            raise ValueError(
                f"Unsupported image type {type(image)}. Expected a numpy "
                "array, dask array, or xarray DataArray."
            )
        #
        if input_dims is None:
            channel_axis = np.argmin(np.array(image.shape))
        else:
            channel_axis = input_dims.index("c")
        #
        if channel_axis == 0:
            return image
        #
        if isinstance(image, da.Array):
            return da.moveaxis(image, channel_axis, 0)
        #
        return np.moveaxis(image, channel_axis, 0)

    @staticmethod
    def _compute_coordinates(
        image: DataArray, reference_shape: Optional[tuple] = None
    ) -> DataArray:
        """
        Compute coordinates for the image based on its shape and a reference.

        Args:
            image: The image to compute coordinates for.
            reference_shape: An optional shape to use as a reference
                for computing coordinates.
        """
        img_shape = image.shape[-2:]
        # default to 0.5 based coordinates
        y_coords = (np.arange(img_shape[0]) + 0.5).astype(np.float64)
        x_coords = (np.arange(img_shape[1]) + 0.5).astype(np.float64)
        # if a tuple was passed, use it as the original shape and compute
        # spacing then recompute coordinates
        if reference_shape is not None and len(reference_shape) == 2:
            spacing = (
                reference_shape[0] / img_shape[0],
                reference_shape[1] / img_shape[1],
            )
            y_coords *= spacing[0]
            x_coords *= spacing[1]
        #
        return image.assign_coords({"y": y_coords, "x": x_coords})

    def _to_data_tree(
        self, xarrays: Union[list[DataArray], Mapping], ngff_transforms: Mapping
    ):
        """
        Convert a list of xarrays to a datatree, and add transformations.
        """
        if isinstance(xarrays, Mapping):
            xarrays = list(xarrays.values())
        #
        if not all(isinstance(arr, DataArray) for arr in xarrays):
            raise ValueError(
                "Expected a list of xarrays or a mapping of name to xarray, "
                f"got {type(xarrays)} with elements of types "
                f"{[type(arr) for arr in xarrays]}."
            )
        #
        ref_shape = xarrays[0].shape[-2:]
        #
        data_sets = {}
        #
        for i, arr in enumerate(xarrays):
            scale_name = f"scale{i}"
            data_sets[scale_name] = self._compute_coordinates(
                arr, reference_shape=ref_shape
            ).to_dataset(name="image")
        #
        data_tree = DataTree.from_dict(data_sets)
        #
        data_tree["scale0"].image.attrs["ngff_transforms"] = ngff_transforms
        #
        return data_tree


class DataArrayImageReader(ImageReaderBase):
    """
    Image reader for zarr stores following the xarray DataArray specification.
    """

    _type = ImageType.DATAARRAY

    def _parse_xarray(self, image: Union[DataArray, Dataset]) -> DataArray:
        """parse an xarray object to get the image dataarray"""

        if isinstance(image, Dataset):
            image = image["image"]
        #
        if not isinstance(image, DataArray):
            raise ValueError(
                "Expected a DataArray or Dataset with 'image' variable, "
                f"got {type(image)}. This is likely an internal error, "
                "please report this issue."
            )
        #
        return self._validate_image_dims(image)

    def _read_to_dataarray(self, group: Optional[str] = None, **_) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        #
        if isinstance(self._image_path, (str, Path)):
            image = open_zarr(
                self._image_path,
                consolidated=False,
                group=group,
                chunks={"y": 2048, "x": 2048, "c": -1},
            )
        else:
            image = self._image_path
        #
        return self._parse_xarray(image)

    def _get_ngff_transform(self, image: DataArray) -> dict:
        """
        get ngff transformation from the xarray coords
        """
        ngff_transform = [_ngff_transform_from_xarray(image)]
        coordinate_system = self._default_coordinate_system(image)
        #
        return _parse_ngff_transforms(ngff_transform, coordinate_system)

    def read(self, **kwargs) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        image = self._read_to_dataarray(**kwargs)
        image.attrs["ngff_transforms"] = self._get_ngff_transform(image)
        return self._compute_coordinates(image)


class DataTreeImageReader(DataArrayImageReader):
    """
    Image reader for zarr stores following the xarray DataTree specification.
    """

    _type = ImageType.DATATREE

    def _read_to_dataarrays(self) -> list[DataArray]:
        """
        Read the image and return as a list of xarrays.
        """
        #
        if isinstance(self._image_path, DataTree):
            return [
                self._parse_xarray(self._image_path[scale].image)
                for scale in self._image_path.groups
            ]
        #
        z = zarr.open(self._image_path, mode="r")
        #
        scales = [k for k in z.group_keys() if k.startswith("scale")]
        #
        if not scales:
            raise ValueError(
                "Expected a datatree store with groups named as 'scaleN', "
                f"got {z.group_keys()}."
            )
        #
        scales = sorted(scales, key=lambda x: int(x.replace("scale", "")))
        #
        return [self._read_to_dataarray(group=scale) for scale in scales]

    def read(self, **_) -> DataTree:
        """
        Read the image and return as a DataTree.
        """
        data = self._read_to_dataarrays()
        #
        ngff_transforms = self._get_ngff_transform(data[0])
        #
        return self._to_data_tree(data, ngff_transforms=ngff_transforms)


class NDPIImageReader(ImageReaderBase):
    """
    Image reader for zarr stores following the NDP specification.
    """

    XRESOLUTION_TAG = "XResolution"
    YRESOLUTION_TAG = "YResolution"
    RESOLUTIONUNIT_TAG = "ResolutionUnit"
    #
    RESOLUTION_UNIT_TO_UM = {
        1: None,
        2: 25_400,  # inches
        3: 10_000,  # centimeters
    }

    _type = ImageType.NDPI

    def _ndpi_to_spatial_images(self):
        #
        dims = ["c", "y", "x"]
        data = []
        #
        with tifffile.TiffFile(self._image_path) as ndpi_tiff:
            #
            for i, level in enumerate(ndpi_tiff.series[0].levels):
                #
                if len(level.pages) != 1:
                    raise ValueError(
                        "Internal error reading ndpi, expected one page per "
                        f"level got {len(level.pages)} pages in level {i}",
                    )
                #
                store = tifffile.imread(
                    self._image_path, aszarr=True, series=0, level=i
                )
                scale_data = da.moveaxis(da.from_zarr(store), 2, 0)
                #
                data.append(to_spatial_image(scale_data, dims=dims))
        #
        return data

    def _get_ngff_transforms(self) -> list[dict]:
        # get level 0 tags to compute scale
        with tifffile.TiffFile(self._image_path) as ndpi_tiff:
            tags = ndpi_tiff.series[0].levels[0].pages[0].tags
        #
        scale = np.array(
            [
                tags.get(self.YRESOLUTION_TAG).value,
                tags.get(self.XRESOLUTION_TAG).value,
            ]
        )
        #
        if self.RESOLUTIONUNIT_TAG in tags:
            axes_unit = tags[self.RESOLUTIONUNIT_TAG].value
            cf = self.RESOLUTION_UNIT_TO_UM.get(axes_unit, None)
            if cf is not None:
                scale = cf / scale
        #
        transform = [{"type": "scale", "scale": scale.tolist()}]
        #
        coordinate_system = self._default_coordinate_system()
        #
        return _parse_ngff_transforms(transform, coordinate_system)

    def read(self, target_scales=10, method=None, **_) -> DataTree:
        #
        data = self._ndpi_to_spatial_images()
        ngff_transforms = self._get_ngff_transforms()
        #
        num_scales = len(data)
        if num_scales >= target_scales:
            return self._to_data_tree(data, ngff_transforms=ngff_transforms)
        #
        last_scale = data[-1]
        sf = np.repeat(2, (target_scales - num_scales)).tolist()
        extra_scales = to_multiscale(
            last_scale, scale_factors=sf, method=method
        )
        #
        for scale_data in list(extra_scales.values())[1:]:
            data.append(scale_data.image)
        #
        return self._to_data_tree(data, ngff_transforms=ngff_transforms)


def _get_astropath_image_version(store) -> str:
    """
    Gets the AstroPath ImageVersion from the zarr store.

    Will return '0.0' if not found.
    """
    z = zarr.open(store, mode="r")
    astropath_version = z.attrs.get("AstroPath", {})
    return astropath_version.get("ImageVersion", "0.0")


class OMEZarrImageReader(ImageReaderBase):
    """
    Image reader for OME-Zarr stores.
    """

    _type = ImageType.OMEZARR

    def __init__(self, image_path: Union[str, Path]):
        super().__init__(image_path)
        #
        image_loc = ZarrLocation(self._image_path)
        image_node_list = list(Reader(image_loc)())
        #
        if len(image_node_list) != 1:
            raise ValueError(
                f"Expected exactly one root node, found {len(image_node_list)}"
            )
        #
        self._loaded_node = image_node_list[0].load(Multiscales)
        self._node = self._loaded_node.node

    def _get_multiscale_attrs(self) -> list[dict, dict]:
        #
        multiscale_attrs = self._loaded_node.zarr.root_attrs.get(
            "multiscales", None
        )
        #
        if len(multiscale_attrs) != 1:
            raise ValueError(
                "Expected exactly one multiscale definition, "
                f"found {len(multiscale_attrs)}"
            )
        #
        transforms = multiscale_attrs[0].get("coordinateTransformations", {})
        coordinate_systems = multiscale_attrs[0].get("coordinateSystems", {})
        #
        if coordinate_systems:
            coordinate_systems = {cs["name"]: cs for cs in coordinate_systems}
        #
        axes = self._node.metadata.get("axes", None)
        #
        if axes is not None:
            if DEFAULT_COORDINATE_SYSTEM in coordinate_systems:
                if (
                    coordinate_systems[DEFAULT_COORDINATE_SYSTEM]["axes"]
                    != axes
                ):
                    raise ValueError(
                        "Axes defined in coordinate systems do not match "
                        "axes defined in metadata. This is likely an error in "
                        "the zarr store."
                    )
            else:
                coordinate_systems = {DEFAULT_COORDINATE_SYSTEM: {"axes": axes}}
        #
        return transforms, coordinate_systems

    def read(self, **_) -> DataTree:
        """
        Read the image and return as a DataTree.
        """
        #
        if _get_astropath_image_version(self._image_path) != "1.0":
            raise ValueError(
                "Unsupported AstroPath ImageVersion. Expected '1.0', got "
                f"{_get_astropath_image_version(self._image_path)} (Note a "
                "value of 0.0 may indicate this is not an AstroPath OME ZARR "
                "image which is not yet implemented)."
            )
        #
        omero_metadata = self._node.metadata.get("channel_names", None)
        #
        transforms, coordinate_systems = self._get_multiscale_attrs()
        ngff_transforms = _parse_ngff_transforms(transforms, coordinate_systems)
        #
        axes = coordinate_systems[DEFAULT_COORDINATE_SYSTEM]["axes"]
        dims = [axis["name"] for axis in axes]
        axis_units = {
            axis["name"]: axis.get("unit", None)
            for axis in axes
            if axis["type"] == "space"
        }
        #
        kw = {
            "dims": dims,
            "c_coords": omero_metadata,
            "axis_units": axis_units,
        }
        #
        data = [to_spatial_image(sc_data, **kw) for sc_data in self._node.data]
        #
        return self._to_data_tree(data, ngff_transforms=ngff_transforms)


IMAGE_READER_REGISTRY = {
    ImageType.DATAARRAY: DataArrayImageReader,
    ImageType.DATATREE: DataTreeImageReader,
    ImageType.NDPI: NDPIImageReader,
    ImageType.OMEZARR: OMEZarrImageReader,
}


class ImageReader:
    """
    Class for reading images from various store formats.
    """

    @classmethod
    def create(cls, image_path: ImageInputTypes) -> ImageReaderBase:
        """
        Create an image reader based on the type of the input image.
        """
        instance = cls()
        #
        inferred_reader = instance._infer_image_type(image_path)
        reader_class = instance.get_image_reader(inferred_reader)
        #
        return reader_class(image_path)

    def _infer_zarr_type(self, image_path: Union[str, Path]) -> str:
        """
        Infer the type of a zarr store based on its structure.
        """
        z = ZarrLocation(image_path)
        #
        if not z.exists():
            raise ValueError(f"Provided store {image_path} does not exist.")
        #
        if z.zgroup:
            return ImageType.OMEZARR
        #
        zstore = zarr.open(z.path, mode="r")
        #
        array_keys = list(zstore.array_keys())
        if len(array_keys) == 4:
            return ImageType.DATAARRAY
        #
        group_keys = list(zstore.group_keys())
        if group_keys and all(k.startswith("scale") for k in group_keys):
            return ImageType.DATATREE
        #
        raise ValueError(
            "Could not infer zarr type for the given location: "
            f"{z.path}. Expected an ome-zarr, dataarray, or "
            "datatree store. If the store appears to follow the, "
            "documented specifications please report this issue "
            "on GitHub with a reproducible example."
        )

    def _infer_image_type(self, image_path: ImageInputTypes) -> str:
        #
        if isinstance(image_path, (DataArray, Dataset)):
            return ImageType.DATAARRAY
        #
        if isinstance(image_path, DataTree):
            return ImageType.DATATREE
        #
        if not isinstance(image_path, (str, Path)):
            raise TypeError(
                f"Expected a string or Path, got {type(image_path)}"
            )
        #
        if str(image_path).endswith(".ndpi"):
            return ImageType.NDPI
        #
        if str(image_path).endswith(".zarr"):
            return self._infer_zarr_type(image_path)
        #
        raise ValueError(
            f"Unsupported image path: {image_path}. "
            "Expected a path to a .zarr store or .ndpi file."
        )

    def get_image_reader(self, reader_type: str) -> type[ImageReaderBase]:
        """
        Get the appropriate image reader class based on the inferred type.

        Args:
            reader_type: The type of the image reader.

        Returns:
            The class implementing the image reader.
        """
        reader_class = IMAGE_READER_REGISTRY.get(reader_type, None)
        if reader_class is None:
            raise ValueError(f"Reader type {reader_type} is not valid.")
        return reader_class


def read_image(image_path: ImageInputTypes) -> Union[DataArray, DataTree]:
    """
    Read an image from the given path and return as a DataArray or DataTree.

    Args:
        image_path: The path to the image.

    Returns:
        The read image as a DataArray or DataTree.
    """
    return ImageReader.create(image_path).read()


def _read_as_spatial_data_image(image_path: ImageInputTypes, prefix=None):
    """
    Internal function to read images and convert them to SpatialData format.
    """
    #
    image = read_image(image_path)
    #
    if isinstance(image, DataTree):
        ngff_dict = image["scale0"].image.attrs["ngff_transforms"]
    else:
        ngff_dict = image.attrs["ngff_transforms"]
    # need to first check for displacement fields in any transformations
    # and store those separately since SpatialData does not yet support
    # displacement fields
    tforms = _get_transformations_from_ngff_dict(ngff_dict)
    #
    if prefix is not None:
        new_tforms = {}
        for name, tform in tforms.items():
            if name == "global":
                new_name = prefix
            else:
                new_name = f"{prefix}_{name}"
            new_tforms[new_name] = tform
        tforms = new_tforms
    #
    _set_transformations(image, tforms)
    #
    return image
