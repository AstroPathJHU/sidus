"""
Module to hold classes and functions for reading different types of images.
"""

from abc import abstractmethod
from enum import Enum
from pathlib import Path
from typing import Union

import numpy as np
from ome_zarr.io import ZarrLocation
from ome_zarr.reader import Multiscales, Reader
from spatial_image import to_spatial_image
from xarray import DataArray, DataTree, open_zarr, Dataset
import zarr


class ImageType(str, Enum):
    """Types of images supported."""

    DATAARRAY = "dataarray"
    DATATREE = "datatree"
    OMEZARR = "ome_zarr"


class ImageReaderBase:
    """
    Base class for image reading operations.
    """

    _type: ImageType = None

    def __init__(self, image_path: Union[str, Path]):
        self._image_path = image_path

    @property
    def type(self) -> ImageType:
        """Image type."""
        return self._type

    @abstractmethod
    def read(self, **kwargs):
        """Read the image and return as a DataArray."""

    def _validate_image_dims(self, image: DataArray) -> DataArray:
        """
        Check that the image has the correct number of dimensions.

        Args:
            image: The image to check.
        """
        if image.ndim < 2 or image.ndim > 3:
            raise ValueError(
                "Unsupported image shape. Must be 2D or 3D with "
                f"channel dimension. Got shape {image.shape}."
            )
        #
        if image.ndim == 2:
            return image
        #
        if image.dims == ("c", "y", "x"):
            return image
        #
        return image.transpose("c", "y", "x")


class DataArrayImageReader(ImageReaderBase):
    """
    Image reader for zarr stores following the xarray DataArray specification.
    """

    _type = ImageType.DATAARRAY

    def _read(self, group=None, recompute_coords=False, **_) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        #
        image = open_zarr(
            self._image_path,
            consolidated=False,
            group=group,
            chunks={"y": 2048, "x": 2048, "c": -1},
        )
        #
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
        image = self._validate_image_dims(image)
        #
        if not recompute_coords:
            return image
        #
        img_shape = image.shape[-2:]
        # default to 0.5 based coordinates if True
        y_coords = (np.arange(img_shape[0]) + 0.5).astype(np.float64)
        x_coords = (np.arange(img_shape[1]) + 0.5).astype(np.float64)
        # if a tuple was passed, use it as the original shape and compute
        # spacing then recompute coordinates
        if isinstance(recompute_coords, tuple) and len(recompute_coords) == 2:
            spacing = (
                recompute_coords[0] / img_shape[0],
                recompute_coords[1] / img_shape[1],
            )
            y_coords *= spacing[0]
            x_coords *= spacing[1]
        #
        return image.assign_coords({"y": y_coords, "x": x_coords})

    def read(self, **kwargs) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        return self._read(**kwargs)


class DataTreeImageReader(DataArrayImageReader):
    """
    Image reader for zarr stores following the xarray DataTree specification.
    """

    _type = ImageType.DATATREE

    def read(self, **_) -> DataTree:
        """
        Read the image and return as a DataTree.
        """
        z = zarr.open(self._image_path, mode="r")
        #
        scales = [k for k in z.group_keys() if k.startswith("scale")]
        scales = sorted(scales, key=lambda x: int(x.replace("scale", "")))
        #
        if "scale0" != scales[0]:
            raise ValueError(
                "Expected a datatree store with 'scale0' group, "
                f"got {z.group_keys()}. This is likely an internal error, "
                "please report this issue."
            )
        #
        scale0_image = super().read(group="scale0", recompute_coords=True)
        scale0_shape = scale0_image.shape[-2:]
        #
        data_sets = {"scale0": Dataset({"image": scale0_image})}
        #
        for scale in scales[1:]:
            image = super().read(group=scale, recompute_coords=scale0_shape)
            data_sets[scale] = Dataset({"image": image})
        #
        return DataTree.from_dict(data_sets)


#
def _parse_ngff_transform(transform, axes):
    #
    space_axes = [axis["name"] for axis in axes if axis["type"] == "space"]
    #
    if len(space_axes) == len(transform):
        return {axis["name"]: t for axis, t in zip(axes, transform)}
    if len(axes) == len(transform):
        return {
            axis["name"]: t
            for axis, t in zip(axes, transform)
            if axis["type"] == "space"
        }
    raise ValueError(
        f"Could not resolve transformation: {transform} from axes {axes}. ",
        "Expected either a parameter for each axis or only for space axes.",
    )


#
def _parse_ngff_transforms(transforms, axes, offset=None):
    #
    if transforms is None:
        return None
    #
    if not isinstance(transforms, list):
        transforms = [transforms]
    #
    scale = np.ones(len(axes))
    translation = np.zeros(len(axes))
    #
    for transform in transforms:
        if transform["type"] == "scale":
            scale = _parse_ngff_transform(transform["scale"], axes)
        elif transform["type"] == "translation":
            translation = _parse_ngff_transform(transform["translation"], axes)
        elif transform["type"] != "identity":
            raise ValueError(
                f"Unsupported transformation type {transform['type']}"
            )
    #
    if offset is not None:
        translation = {axis: translation[axis] + offset for axis in translation}
    #
    return scale, translation


def _get_astropath_image_version(store):
    z = zarr.open(store, mode="r")
    astropath_version = z.attrs.get("AstroPath", {})
    return astropath_version.get("ImageVersion", "0.0")


class OMEZarrImageReader(ImageReaderBase):
    """
    Image reader for OME-Zarr stores.
    """

    _type = ImageType.OMEZARR

    def read(self, **_) -> DataTree:
        """
        Read the image and return as a DataTree.
        """
        image_loc = ZarrLocation(self._image_path)
        image_node_list = list(Reader(image_loc)())
        #
        if len(image_node_list) != 1:
            raise ValueError(
                f"Expected exactly one root node, found {len(image_node_list)}"
            )
        #
        loaded_node = image_node_list[0].load(Multiscales)
        #
        offset = (
            0.5
            if _get_astropath_image_version(self._image_path) == "1.0"
            else None
        )
        omero_metadata = loaded_node.node.metadata.get("channel_names", None)
        scale_transforms = loaded_node.node.metadata.get(
            "coordinateTransformations", None
        )
        #
        axes = loaded_node.node.metadata.get("axes")
        dims = [axis["name"] for axis in axes]
        axis_units = {
            axis["name"]: axis.get("unit", None)
            for axis in axes
            if axis["type"] == "space"
        }
        #
        data_objects = {}
        for i, scale_data in enumerate(loaded_node.node.data):
            transform = (
                scale_transforms[i]
                if scale_transforms is not None
                else {"type": "identity"}
            )
            scale, translation = _parse_ngff_transforms(
                transform, axes, offset=offset
            )
            data_objects[f"scale{i}"] = Dataset(
                {
                    "image": to_spatial_image(
                        scale_data,
                        dims=dims,
                        scale=scale,
                        translation=translation,
                        c_coords=omero_metadata,
                        axis_units=axis_units,
                    )
                }
            )
        #
        return DataTree.from_dict(data_objects)


IMAGE_READER_REGISTRY = {
    ImageType.DATAARRAY: DataArrayImageReader,
    ImageType.DATATREE: DataTreeImageReader,
    ImageType.OMEZARR: OMEZarrImageReader,
}


class ImageReader:
    """
    Class for reading images from various store formats.
    """

    @classmethod
    def create(cls, image_path: Union[str, Path]) -> ImageReaderBase:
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
            return "ome_zarr"
        #
        zstore = zarr.open(z.path, mode="r")
        #
        array_keys = list(zstore.array_keys())
        if len(array_keys) == 4:
            return "dataarray"
        #
        group_keys = list(zstore.group_keys())
        if group_keys and all(k.startswith("scale") for k in group_keys):
            return "datatree"
        #
        raise ValueError(
            "Could not infer zarr type for the given location: "
            f"{z.path}. Expected an ome-zarr, dataarray, or "
            "datatree store. If the store appears to follow the, "
            "documented specifications please report this issue "
            "on GitHub with a reproducible example."
        )

    def _infer_image_type(self, image_path: Union[str, Path]) -> str:
        #
        if not isinstance(image_path, (str, Path)):
            raise TypeError(
                f"Expected a string or Path, got {type(image_path)}"
            )
        #
        if str(image_path).endswith(".zarr"):
            return self._infer_zarr_type(image_path)
        #
        raise ValueError(
            f"Unsupported image path: {image_path}. "
            "Expected a path to a .zarr store."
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


def infer_image_type(image_path: Union[str, Path]) -> str:
    """
    Infer the type of an image based on its path.

    Args:
        image_path: The path to the image.

    Returns:
        The inferred image type.
    """
    return ImageReader.create(image_path).type


def read_image(image_path: Union[str, Path]) -> DataArray:
    """
    Read an image from the given path and return as a DataArray.

    Args:
        image_path: The path to the image.

    Returns:
        The read image as a DataArray.
    """
    return ImageReader.create(image_path).read()
