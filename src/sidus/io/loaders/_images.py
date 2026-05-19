"""
Module to hold classes and functions for reading different types of images.
"""

from abc import abstractmethod
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Mapping as MappingType, TypeAlias

import dask.array as da
import nibabel as nib
from nibabel.spatialimages import SpatialImage
import numpy as np
from multiscale_spatial_image import to_multiscale
from ome_zarr.io import ZarrLocation
from ome_zarr.reader import Multiscales, Reader
from spatial_image import to_spatial_image
import tifffile
from xarray import DataArray, DataTree, open_zarr, Dataset
import zarr

from sidus.tools.sdata_utils._images import (
    ImageProperties,
    _compute_coordinates,
    _validate_image_dims,
)

from sidus.io.loaders._transforms import (
    validate_transform_dict,
    _transform_from_xarray,
)

DEFAULT_COORDINATE_SYSTEM = "intrinsic"


class ImageType(str, Enum):
    """Types of images supported."""

    DATAARRAY = "dataarray"
    DATATREE = "datatree"
    OMEZARR = "ome_zarr"
    DISPLACEMENTS = "displacements"
    NDPI = "ndpi"
    NIFTI = "nifti"


ImageInputTypes: TypeAlias = (
    Path | str | DataArray | DataTree | da.Array | np.ndarray
)


class ImageReaderBase:
    """
    Base class for image reading operations.

    Args:
        image_path: The path to the image, which can be a string, Path,
            DataArray, or DataTree.
    """

    _type: ImageType = None
    """The type of image this reader reads."""

    def __init__(self, image_path: ImageInputTypes):
        self._image_path = image_path

    @property
    def type(self) -> ImageType:
        """Image type."""
        return self._type

    def _validate_transform_dict(self, *args, **kwargs) -> dict:
        """
        Validate the transform dict for the image.

        The wrapper is necessary to pass the ``reference_path``
        argument to the validation function, which is needed
        to resolve relative paths in transformations.
        """
        return validate_transform_dict(
            *args, reference_path=self._image_path, **kwargs
        )

    @abstractmethod
    def read(self, **kwargs):
        """Read the image and return as a DataArray."""

    def _to_data_tree(
        self,
        xarrays: list[DataArray] | MappingType[str, DataArray],
        transforms: MappingType[str, Any],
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
            data_sets[scale_name] = _compute_coordinates(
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

    Args:
        image_path: The path to the image, which can be a string, Path,
            DataArray, or Dataset.
    """

    _type = ImageType.DATAARRAY

    def __init__(self, image_path: str | Path | DataArray | Dataset):
        super().__init__(image_path)

    def _parse_xarray(self, image: DataArray | Dataset) -> DataArray:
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
        return _validate_image_dims(image)

    def _read_to_dataarray(self, group: str | None = None, **_) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        #
        if isinstance(self._image_path, (str, Path)):
            image = open_zarr(
                Path(self._image_path),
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
            self._validate_transform_dict(
                image,
                transform=_transform_from_xarray(image),
                output_name="physical",
            ),
            self._validate_transform_dict(image),
        ]
        #
        return transforms

    def read(self, **kwargs) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        image = self._read_to_dataarray(**kwargs)
        image.attrs["transform_dict"] = self._get_transform(image)
        return _compute_coordinates(image)


class DataTreeImageReader(DataArrayImageReader):
    """
    Image reader for zarr stores following the xarray DataTree specification.

    Args:
        image_path: The path to the image, which can be a string, Path,
            or DataTree.
    """

    _type = ImageType.DATATREE

    def __init__(self, image_path: DataTree | str | Path):
        super().__init__(image_path)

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
        z = zarr.open(Path(self._image_path), mode="r")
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


class NIFTIImageReader(ImageReaderBase):
    """
    Image reader for nifti images.

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.NIFTI

    def __init__(self, image_path: str | Path):
        super().__init__(image_path)

    def _to_spatial_image(self, image: SpatialImage) -> DataArray:
        properties = ImageProperties.from_ras_affine(
            image.affine, zooms=image.header.get_zooms()
        )
        #
        image = _validate_image_dims(image, input_dims=("y", "x", "c"))
        #
        scale = dict(zip(["y", "x"], properties.spacing))
        origin = dict(zip(["y", "x"], properties.origin))
        #
        if image.ndim == 2:
            dims = ("y", "x")
        else:
            dims = ("c", "y", "x")
        #
        image: DataArray = to_spatial_image(
            image, dims=dims, scale=scale, translation=origin
        )
        #
        image.attrs["transform_dict"] = [self._validate_transform_dict(image)]
        #
        return image

    def _from_nifti(self, filepath: str) -> DataArray:
        #
        nib_image: SpatialImage = nib.load(filepath)
        ndim = nib_image.ndim
        #
        if ndim not in (3, 5):
            raise ValueError("Conversion only supported for 3D, or 5D images")
        #
        image = da.from_array(
            nib_image.get_fdata(caching="unchanged", dtype=np.float64),
            chunks="auto",
        )
        #
        if ndim == 5:
            image = da.squeeze(image)
        #
        return self._to_spatial_image(image)

    def read(self, **_) -> DataArray:
        """
        Read the image and return as a DataArray.
        """
        return self._from_nifti(str(self._image_path))


class NDPIImageReader(ImageReaderBase):
    """
    Image reader for ndpi images.

    Args:
        image_path: The path to the image, which can be a string or Path.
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

    def __init__(self, image_path: str | Path):
        super().__init__(image_path)

    def _ndpi_to_spatial_images(self):
        #
        dims = ["c", "y", "x"]
        data = []
        #
        with tifffile.TiffFile(str(self._image_path)) as ndpi_tiff:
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
                    str(self._image_path), aszarr=True, series=0, level=i
                )
                scale_data = da.moveaxis(da.from_zarr(store), 2, 0)
                #
                data.append(to_spatial_image(scale_data, dims=dims))
        #
        return data

    def _get_transform(self, image: DataArray) -> list[dict]:
        # get level 0 tags to compute scale
        with tifffile.TiffFile(str(self._image_path)) as ndpi_tiff:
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
            self._validate_transform_dict(
                image,
                transform={"type": "scale", "scale": scale.tolist()},
                output_name="physical",
            ),
            self._validate_transform_dict(image),
        ]

    def read(
        self, target_scales: int = 10, method: str | None = None, **_
    ) -> DataTree:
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

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.OMEZARR

    def __init__(self, image_path: str | Path):
        super().__init__(image_path)
        #
        image_loc = ZarrLocation(Path(self._image_path))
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
        name: str | None = None,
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
            transform = transforms[0]
            transform.setdefault("input", DEFAULT_COORDINATE_SYSTEM)
            transform.setdefault("output", "physical")
            transforms = [transform]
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
            output_axes = self._get_coordinate_system_axes(
                transform["output"], fallback=transform["output"] == "physical"
            )
            #
            if len(input_axes) != len(output_axes):
                raise ValueError(
                    "Input and output coordinate systems for a transform must "
                    "have the same number of axes. Found "
                    f"{len(input_axes)} input axes and {len(output_axes)} "
                    f"output axes for transform {transform}."
                )
            #
            new_transforms.append(
                self._validate_transform_dict(
                    axes=input_axes, transform=transform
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
            global_transform = self._validate_transform_dict(
                axes=spatial_axes, output_name="global"
            )
            transforms.append(global_transform)
        #
        return transforms

    def _get_image_data(self) -> list[DataArray]:
        #
        labels = self._node.metadata.get("channel_names", None)
        #
        axes = self._get_coordinate_system_axes()
        dims = [axis["name"] for axis in axes]
        units = {
            axis["name"]: axis.get("unit", None)
            for axis in axes
            if axis["type"] == "space"
        }
        #
        kw = {"dims": dims, "c_coords": labels, "axis_units": units}
        #
        return [to_spatial_image(sc_data, **kw) for sc_data in self._node.data]

    def read(self, **_) -> DataTree:
        """
        Read the image and return as a DataTree.
        """
        if _get_astropath_image_version(self._image_path) != "1.0":
            raise ValueError(
                "Unsupported AstroPath ImageVersion. Expected '1.0', got "
                f"{_get_astropath_image_version(self._image_path)} (Note a "
                "value of 0.0 may indicate this is not an AstroPath OME ZARR "
                "image which is not yet implemented)."
            )
        #
        transforms = self._get_transforms()
        transforms = self._validate_output_coordinate_systems(transforms)
        #
        data = self._get_image_data()
        #
        return self._to_data_tree(data, transforms=transforms)


class OMEZarrDisplacementFieldReader(ImageReaderBase):
    """
    Reader for OME-Zarr displacement-field stores.

    Returns a DataArray with dims such as ("y", "x", "d").

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.DISPLACEMENTS

    def __init__(self, image_path: str | Path):
        super().__init__(image_path)
        #
        array = zarr.open(Path(self._image_path), mode="r")
        self.attrs = array.attrs.get("ome")

    def _get_coordinate_system(self) -> tuple[str, list[dict]]:
        #
        coordinate_systems = self.attrs.get("coordinateSystems", [])
        if not coordinate_systems:
            raise ValueError(
                "No coordinate transformations found in attributes. This is "
                "required to define the coordinate system for a displacement "
                "field store."
            )
        if len(coordinate_systems) > 1:
            raise ValueError(
                "Multiple coordinate transformations found in attributes. "
                "This is not currently supported for displacement field "
                "images."
            )
        #
        coordinate_system = coordinate_systems[0]
        # replace the displacement axis with name = 'c' and type = 'channel'
        for axis in coordinate_system["axes"]:
            if axis.get("type") == "displacement":
                axis["name"] = "c"
                axis["type"] = "channel"
        #
        displacement_axes = [
            axis
            for axis in coordinate_system["axes"]
            if axis.get("type") == "channel"
        ]
        #
        if len(displacement_axes) != 1:
            raise ValueError(
                "Expected exactly one displacement axis. "
                f"Found {len(displacement_axes)}."
            )
        return coordinate_system

    def _get_transform_to_coordinate_system(self) -> list:
        #
        transforms = self.attrs.get("coordinateTransformations", [])
        #
        if len(transforms) > 1:
            raise ValueError(
                "Multiple coordinate transformations found in attributes. "
                "This is not currently supported for displacement field "
                "images."
            )
        #
        if not transforms:
            return [{}]
        #
        transform = transforms[0]
        #
        if transform.get("type") != "sequence":
            return [transform] if transform else []
        #
        return (
            transform.get("transformations")
            or transform.get("transformation")
            or []
        )

    def _get_scale_translation(
        self, transform: dict, spatial_axes: list[dict]
    ) -> tuple[list[float], list[float]]:
        #
        ndim = len(spatial_axes)
        #
        scale = [1.0] * ndim
        translation = [0.5] * ndim
        #
        for step in transform:
            if step.get("type") == "scale":
                scale = list(step["scale"])
            elif step.get("type") == "translation":
                translation = list(step["translation"])

        if len(scale) != ndim or len(translation) != ndim:
            raise ValueError(
                "Scale and translation must have one value per spatial axis."
            )
        #
        translation = [t + 0.5 for t in translation]
        spatial_axes_names = [axis["name"] for axis in spatial_axes]
        #
        spacing = dict(zip(spatial_axes_names, scale))
        origin = dict(zip(spatial_axes_names, translation))

        return spacing, origin

    def read(self, **_) -> DataArray:
        #
        data = da.from_zarr(Path(self._image_path))
        #
        coordinate_system = self._get_coordinate_system()
        #
        dims = [axis["name"] for axis in coordinate_system["axes"]]
        spatial_axes = [
            axis
            for axis in coordinate_system["axes"]
            if axis.get("type") == "space"
        ]
        #
        if data.ndim != len(dims):
            raise ValueError(
                f"Data has {data.ndim} dimensions but metadata defines "
                f"{len(dims)} axes: {dims}."
            )
        #
        data = _validate_image_dims(data, input_dims=dims)
        #
        transform = self._get_transform_to_coordinate_system()
        spacing, origin = self._get_scale_translation(
            transform, spatial_axes=spatial_axes
        )
        #
        data = to_spatial_image(
            data, dims=("c", "y", "x"), scale=spacing, translation=origin
        )
        #
        data.attrs["transform_dict"] = [
            self._validate_transform_dict(data),
        ]
        #
        return data


IMAGE_READER_REGISTRY = {
    ImageType.DATAARRAY: DataArrayImageReader,
    ImageType.DATATREE: DataTreeImageReader,
    ImageType.NIFTI: NIFTIImageReader,
    ImageType.NDPI: NDPIImageReader,
    ImageType.OMEZARR: OMEZarrImageReader,
    ImageType.DISPLACEMENTS: OMEZarrDisplacementFieldReader,
}


class ImageReader:
    """
    Class for reading images from various store formats.
    """

    @classmethod
    def create(cls, image_path: ImageInputTypes) -> ImageReaderBase:
        """
        Create an image reader based on the type of the input image.

        Args:
            image_path: The path to the image, which can be a string, Path,
                DataArray, or DataTree.
        """
        instance = cls()
        #
        inferred_reader = instance._infer_image_type(image_path)
        reader_class = instance.get_image_reader(inferred_reader)
        #
        return reader_class(image_path)

    def _infer_zarr_type(self, image_path: str | Path) -> str:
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
        """
        Infer the type of the input image based on its type and structure.

        Args:
            image_path: The path to the image, which can be a string, Path,
                DataArray, or DataTree.
        """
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
        suf = "".join(Path(image_path).suffixes).lower()
        #
        if suf.endswith((".nii", ".nii.gz")):
            return ImageType.NIFTI
        #
        if suf.endswith(".ndpi"):
            return ImageType.NDPI
        #
        if suf.endswith(".zarr"):
            return self._infer_zarr_type(image_path)
        # look for zarr.json file to indicate displacements zarr
        if (Path(image_path) / "zarr.json").is_file():
            return ImageType.DISPLACEMENTS

        #
        raise ValueError(
            f"Unsupported image path: {image_path}. "
            "Expected a path to a .zarr store or .ndpi file."
        )

    def get_image_reader(self, reader_type: str) -> ImageReaderBase:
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


def read_image(image_path: ImageInputTypes) -> DataArray | DataTree:
    """
    Read an image from the given path and return as a DataArray or DataTree.

    Args:
        image_path: The path to the image.

    Returns:
        The read image as a DataArray or DataTree.
    """
    return ImageReader.create(image_path).read()
