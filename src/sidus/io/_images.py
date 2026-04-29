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

from sidus.tools.sdata_utils._images import ImageProperties

DEFAULT_COORDINATE_SYSTEM = "intrinsic"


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


def _parse_transform_to_spatial_axes(
    transform: Mapping,
    transform_type: str,
    axes: list[Mapping],
    spatial_axes: list[Mapping],
):
    """
    Parse the spatial axes from a transformation definition.

    Removes non-spatial parameters from the transformation
    definition uses the input coordinate systems spatial axis ordering.
    Allows for transformations to be defined with parameters for all axes,
    but only the spatial parameters will be used.
    """
    #
    xform = transform.get(transform_type)
    if transform_type in ("scale", "translation"):
        #
        if len(spatial_axes) == len(xform):
            return xform
        #
        if len(axes) == len(xform):
            return [
                t for axis, t in zip(axes, xform) if axis["type"] == "space"
            ]
    #
    if transform_type in ("rotation", "affine"):
        # probably a path input
        if xform is None:
            return None
        #
        if len(spatial_axes) == len(xform[0]):
            return xform[0]
        #
        if len(axes) == len(xform[0]):
            return [
                [
                    t
                    for axis, t in zip(axes, transform_row)
                    if axis["type"] == "space"
                ]
                for transform_row in xform
            ]
        #
    raise ValueError(
        f"Could not resolve transformation: {transform} from axes {axes}. ",
        "Expected a parameter for each spatial axis or all axes.",
    )


def _validate_transform_dict(
    image: Optional[DataArray] = None,
    transform: Optional[dict] = None,
    input_name: Optional[str] = "intrinsic",
    output_name: Optional[str] = "global",
    axes: Optional[list] = None,
) -> dict:
    """
    Get the default coordinate system for the image.

    Args:
        image: The image for which to get the coordinate system.

    Returns:
        A dictionary representing the default coordinate system.
    """
    if axes is None:
        if image is None:
            raise ValueError(
                "Must provide either an image or axes to validate the "
                "transform."
            )
        axes = ImageProperties.from_spatial_image(image).axes
    #
    spatial_axes = [axis for axis in axes if axis.get("type") == "space"]
    if not spatial_axes:
        spatial_axes = [axis for axis in axes if axis.get("name") != "c"]
    #
    if transform is None:
        transform = {"type": "identity"}
    #
    transform_type = transform["type"]
    #
    if transform_type in ("scale", "translation", "rotation", "affine"):
        transform[transform_type] = _parse_transform_to_spatial_axes(
            transform, transform_type, axes, spatial_axes
        )
    elif transform_type == "sequence":
        #
        updated_transforms = []
        for t in transform["transformations"]:
            _type = t["type"]
            if _type in ("scale", "translation", "rotation", "affine"):
                t[_type] = _parse_transform_to_spatial_axes(
                    t, _type, axes, spatial_axes
                )
            updated_transforms.append(t)
        #
        transform["transformations"] = updated_transforms
    #
    if "input" not in transform or isinstance(transform["input"], str):
        transform["input"] = {"name": input_name, "axes": spatial_axes}
    if "output" not in transform or isinstance(transform["output"], str):
        transform["output"] = {"name": output_name, "axes": spatial_axes}
    #
    return transform


def _transform_from_xarray(image: DataArray) -> dict:
    """
    Get the OME transformation from spatial image.

    Args:
        image: The spatial image.
    """
    properties = ImageProperties.from_spatial_image(image)
    prop_dict = properties.as_dict
    #
    transformations = []
    #
    if prop_dict["spacing"] != [1.0] * properties.ndim:
        transform = {
            "type": "scale",
            "scale": [properties.spacing[i] for i in range(properties.ndim)],
        }
        transformations.append(transform)
    #
    if prop_dict["origin"] != [0.5] * properties.ndim:
        transform = {
            "type": "translation",
            "translation": [
                properties.origin[i] for i in range(properties.ndim)
            ],
        }
        transformations.append(transform)
    #
    if not transformations:
        transformations = {"type": "identity"}
    elif len(transformations) > 1:
        transformations = {
            "type": "sequence",
            "transformations": transformations,
        }
    else:
        transformations = transformations[0]
    #
    return _validate_transform_dict(
        axes=properties.axes, transform=transformations, output_name="physical"
    )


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
        self, xarrays: Union[list[DataArray], Mapping], transforms: Mapping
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
        data_tree["scale0"].image.attrs["transform_dict"] = transforms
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

    def _get_transform(self, image: DataArray) -> dict:
        """
        get ome transformation from the xarray coords
        """
        transforms = [
            _transform_from_xarray(image),
            _validate_transform_dict(image),
        ]
        #
        return transforms

    def read(self, **kwargs) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        image = self._read_to_dataarray(**kwargs)
        image.attrs["transform_dict"] = self._get_transform(image)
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
        transforms = self._get_transform(data[0])
        #
        return self._to_data_tree(data, transforms=transforms)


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

    def _get_transform(self, image: DataArray) -> list[dict]:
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
        return [
            _validate_transform_dict(
                image,
                transform={"type": "scale", "scale": scale.tolist()},
                output_name="physical",
            ),
            _validate_transform_dict(image),
        ]

    def read(self, target_scales=10, method=None, **_) -> DataTree:
        #
        data = self._ndpi_to_spatial_images()
        _transforms = self._get_transform(data[0])
        #
        num_scales = len(data)
        if num_scales >= target_scales:
            return self._to_data_tree(data, transforms=_transforms)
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
        return self._to_data_tree(data, transforms=_transforms)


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
        self._multiscale_attrs = self._get_multiscale_attrs()
        self.coordinate_systems = self._get_coordinate_systems()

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
        return multiscale_attrs

    def _get_coordinate_systems(self) -> dict:
        coordinate_systems = self._multiscale_attrs[0].get(
            "coordinateSystems", []
        )
        coordinate_systems = {cs["name"]: cs for cs in coordinate_systems}
        default_coordinate_system = coordinate_systems.get(
            DEFAULT_COORDINATE_SYSTEM
        )
        #
        axes = self._node.metadata.get("axes", None)
        #
        if axes is None and default_coordinate_system is None:
            raise ValueError(
                "No axes defined in metadata or coordinate systems. This is "
                "likely an error in the zarr store."
            )
        if axes is not None and default_coordinate_system is not None:
            if default_coordinate_system["axes"] != axes:
                raise ValueError(
                    "Axes defined in coordinate systems do not match "
                    "axes defined in metadata. This is likely an error in "
                    "the zarr store."
                )
        elif axes is not None and default_coordinate_system is None:
            coordinate_systems[DEFAULT_COORDINATE_SYSTEM] = {
                "name": DEFAULT_COORDINATE_SYSTEM,
                "axes": axes,
            }
        return coordinate_systems

    def _get_coordinate_system_axes(
        self,
        name: Optional[str] = None,
        spatial: bool = False,
        fallback: bool = False,
    ) -> list[dict]:
        """
        Get the axes for a coordinate system by name.

        By default, the intrinsic coordinate system is used if no name is
        provided. ``Fallback`` can be used to use the intrinsic coordinate
        system if the specified coordinate system is not found.
        """
        name = name or DEFAULT_COORDINATE_SYSTEM
        if isinstance(name, str):
            coordinate_system = self.coordinate_systems.get(name, {})
        else:
            coordinate_system = name
        #
        axes = coordinate_system.get("axes", [])
        #
        if not axes and fallback:
            coordinate_system = self.coordinate_systems.get(
                DEFAULT_COORDINATE_SYSTEM, {}
            )
            axes = coordinate_system.get("axes", [])
        #
        if not axes:
            raise ValueError(
                f"Could not find axes for coordinate system {name} in "
                "provided coordinate systems. Please ensure the coordinate "
                "system is defined with axes or provide a default definition."
            )
        #
        if spatial:
            return [axis for axis in axes if axis["type"] == "space"]
        #
        return axes

    def _get_transforms(self) -> dict:
        #
        transforms = self._multiscale_attrs[0].get(
            "coordinateTransformations", []
        )
        if len(transforms) == 1:
            axes = self._get_coordinate_system_axes("physical", fallback=True)
            transforms = [
                _validate_transform_dict(
                    axes=axes, transform=transforms[0], output_name="physical"
                )
            ]
        #
        new_transforms = []
        #
        for transform in transforms:
            #
            if "input" not in transform or "output" not in transform:
                raise ValueError(
                    "Each transform must have 'input' and 'output' "
                    "coordinate systems defined."
                )
            #
            input_axes = self._get_coordinate_system_axes(transform["input"])
            output_axes = self._get_coordinate_system_axes(transform["output"])
            #
            input_name = transform["input"]
            if not isinstance(input_name, str):
                input_name = input_name["name"]
            output_name = transform["output"]
            if not isinstance(output_name, str):
                output_name = output_name["name"]
            #
            if len(input_axes) != len(output_axes):
                raise ValueError(
                    "Input and output coordinate systems for a transform must "
                    "have the same number of axes. Found "
                    f"{len(input_axes)} input axes and {len(output_axes)} "
                    f"output axes for transform with input "
                    f"{transform['input']} and output {transform['output']}."
                )
            #
            new_transforms.append(
                _validate_transform_dict(
                    axes=input_axes,
                    transform=transform,
                    input_name=input_name,
                    output_name=output_name,
                )
            )
        #
        return new_transforms

    def _validate_output_coordinate_systems(
        self, transforms: list[dict]
    ) -> list[dict]:
        """
        Validate the output coordinate systems across all transformations.

        Ensures only one transformation with the 'physical' output
        coordinate system (taken to specify the physical coordinate
        system). All other output coordinate systems must be unique.

        This is necessary because the output coordinate systems are used
        to define the coordinate system names.
        """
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
        #
        if "global" not in output_cs:
            spatial_axes = self._get_coordinate_system_axes(spatial=True)
            global_transform = _validate_transform_dict(
                axes=spatial_axes, output_name="global"
            )
            transforms.append(global_transform)
        #
        return transforms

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
        transforms = self._get_transforms()
        transforms = self._validate_output_coordinate_systems(transforms)
        #
        axes = self._get_coordinate_system_axes()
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
        return self._to_data_tree(data, transforms=transforms)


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
        ome_dict = image["scale0"].image.attrs["transform_dict"]
    else:
        ome_dict = image.attrs["transform_dict"]
    # need to first check for displacement fields in any transformations
    # and store those separately since SpatialData does not yet support
    # displacement fields
    tforms = _get_transformations_from_ngff_dict(ome_dict)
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
