"""Module for classes and functions for reading different types of images."""

import warnings
import weakref
from abc import abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

import dask.array as da
import nibabel as nib
import numpy as np
import tifffile
import zarr
from multiscale_spatial_image import to_multiscale
from nibabel.spatialimages import SpatialImage
from ome_zarr.io import ZarrLocation
from ome_zarr.reader import Multiscales, Reader
from spatial_image import to_spatial_image
from xarray import DataArray, Dataset, DataTree, open_zarr

from sidus.io.loaders._transforms import _transform_from_xarray, validate_transform_dict
from sidus.logging.exceptions import TIFFReadError, _image_io_errors
from sidus.logging.warnings import WARN, sidus_warning
from sidus.shared._constants import (
    AstroPathCONST,
    ColorCONST,
    ImageIOCONST,
    SpatialCONST,
    SpatialDataCONST,
    SpatialImageCONST,
    TransformCONST,
)
from sidus.shared._constants.dataconst import ColorShapes
from sidus.shared._types import ImageInputTypes
from sidus.utils._images import ImageProperties, _compute_coordinates, _validate_image_dims


class ImageType(StrEnum):
    """Types of images supported."""

    DATAARRAY = "dataarray"
    DATATREE = "datatree"
    OMEZARR = "ome_zarr"
    DISPLACEMENTS = "displacements"
    NDPI = "ndpi"
    OMETIFF = "ome_tiff"
    NIFTI = "nifti"


class ImageReaderBase:
    """Base class for image reading operations.

    Args:
        image_path: The path to the image, which can be a string, Path, DataArray, or
            DataTree.
    """

    _type: ImageType = None
    """The type of image this reader reads."""

    def __init__(self, image_path: ImageInputTypes) -> None:
        self._image_path = image_path

    @property
    def type_of(self) -> ImageType:
        """Image type."""
        return self._type

    def _validate_transform_dict(self, *args, **kwargs) -> dict:
        """Validate the transform dict for the image. Extracts the valid transforms."""
        return validate_transform_dict(*args, reference_path=self._image_path, **kwargs)

    @abstractmethod
    def read(self, **kwargs) -> DataArray:
        """Read the image and return as a DataArray."""

    def _to_data_tree(
        self,
        xarrays: list[DataArray] | Mapping[str, DataArray],
        transforms: Mapping[str, Any],
    ) -> DataTree:
        """Convert a list of xarrays to a datatree, and add transformations."""
        if isinstance(xarrays, Mapping):
            xarrays = list(xarrays.values())
        #
        if not all(isinstance(arr, DataArray) for arr in xarrays):
            raise _image_io_errors.UnknownXarrayTypeError(xarrays)
        #
        ref_shape = xarrays[0].shape[-2:]
        #
        data_sets = {
            f"{SpatialCONST.SCALE}{i}": _compute_coordinates(
                level, reference_shape=ref_shape
            ).to_dataset(name=SpatialImageCONST.IMAGE_KEY)
            for i, level in enumerate(xarrays)
        }
        #
        data_tree = DataTree.from_dict(data_sets)
        #
        image = data_tree[SpatialImageCONST.SCALE0][SpatialImageCONST.IMAGE_KEY]
        image.attrs[SpatialCONST.TRANSFORM_DICT] = transforms
        #
        return data_tree


class DataArrayImageReader(ImageReaderBase):
    """Image reader for zarr stores following xarray DataArray specification.

    Args:
        image_path: The path to the image, which can be a string, Path, DataArray,
            or Dataset.
    """

    _type = ImageType.DATAARRAY

    def __init__(self, image_path: str | Path | DataArray | Dataset) -> None:
        super().__init__(image_path)

    def _parse_xarray(self, image: DataArray | Dataset) -> DataArray:
        """Parse an xarray object to get the image dataarray."""
        if isinstance(image, Dataset):
            image = image[SpatialImageCONST.IMAGE_KEY]
        #
        if not isinstance(image, DataArray):
            raise _image_io_errors.UnknownXarrayTypeError(image)
        #
        return _validate_image_dims(image)

    def _read_to_dataarray(self, group: str | None = None, **_) -> DataArray:
        """Read the image and return as a DataArray."""
        #
        if isinstance(self._image_path, (str, Path)):
            image = open_zarr(
                Path(self._image_path),
                consolidated=False,
                group=group,
                chunks={
                    SpatialCONST.Y: ImageIOCONST.CHUNK_SIZE,
                    SpatialCONST.X: ImageIOCONST.CHUNK_SIZE,
                    SpatialCONST.C: -1,
                },
            )
        else:
            image = self._image_path
        #
        return self._parse_xarray(image)

    def _get_transform(self, image: DataArray) -> dict:
        """Get ome transformation from the xarray coords."""
        return [
            self._validate_transform_dict(
                image,
                transform=_transform_from_xarray(image),
                output_name=SpatialCONST.PHYSICAL,
            ),
            self._validate_transform_dict(image),
        ]

    def read(self, **kwargs) -> DataArray:
        """Read the image and return as a DataArray."""
        image = self._read_to_dataarray(**kwargs)
        image.attrs[SpatialCONST.TRANSFORM_DICT] = self._get_transform(image)
        return _compute_coordinates(image)


class DataTreeImageReader(DataArrayImageReader):
    """Image reader for zarr stores following the xarray DataTree specification.

    Args:
        image_path: The path to the image, which can be a string, Path,
            or DataTree.
    """

    _type = ImageType.DATATREE

    def __init__(self, image_path: DataTree | str | Path) -> None:
        super().__init__(image_path)

    def _read_to_dataarrays(self) -> list[DataArray]:
        """Read the image and return as a list of xarrays."""
        #
        if isinstance(self._image_path, DataTree):
            return [
                self._parse_xarray(scale[SpatialImageCONST.IMAGE_KEY])
                for scale in self._image_path.children.values()
            ]
        #
        z = zarr.open(Path(self._image_path), mode="r")
        #
        scales = [k for k in z.group_keys() if k.startswith(SpatialCONST.SCALE)]
        #
        if not scales:
            raise _image_io_errors.UnknownXarrayTypeError(z.group_keys())
        #
        scales = sorted(scales, key=lambda x: int(x.replace(SpatialCONST.SCALE, "")))
        #
        return [self._read_to_dataarray(group=scale) for scale in scales]

    def read(self, **_) -> DataTree:
        """Read the image and return as a DataTree."""
        data = self._read_to_dataarrays()
        #
        transforms = self._get_transform(data[0])
        #
        return self._to_data_tree(data, transforms=transforms)


class NIFTIImageReader(ImageReaderBase):
    """Image reader for nifti images.

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.NIFTI

    def __init__(self, image_path: str | Path) -> None:
        super().__init__(image_path)

    def _to_spatial_image(self, image: SpatialImage, properties: ImageProperties) -> DataArray:
        #
        image = _validate_image_dims(image, input_dims=ImageIOCONST.NIFTI_DIMS)
        #
        scale = dict(zip(SpatialCONST.LABEL_DIMS_2D, properties.spacing, strict=True))
        origin = dict(zip(SpatialCONST.LABEL_DIMS_2D, properties.origin, strict=True))
        #
        dims = (
            SpatialCONST.LABEL_DIMS_2D
            if image.ndim == SpatialCONST.LABEL_NDIMS_2D
            else SpatialCONST.IMAGE_DIMS_2D
        )
        #
        image: DataArray = to_spatial_image(image, dims=dims, scale=scale, translation=origin)
        #
        image.attrs[SpatialCONST.TRANSFORM_DICT] = [self._validate_transform_dict(image)]
        #
        return image

    def _from_nifti(self, filepath: str) -> DataArray:
        #
        nib_image: SpatialImage = nib.load(filepath)
        ndim = nib_image.ndim
        #
        if ndim not in (SpatialCONST.NDIMS_2D, ImageIOCONST.NIFTI_NDIMS):
            msg = (
                f"Conversion only supported for {SpatialCONST.NDIMS_2D}D or "
                f"{ImageIOCONST.NIFTI_NDIMS}D images, got {ndim}D."
            )
            raise NotImplementedError(msg)
        #
        image = da.from_array(
            nib_image.get_fdata(caching="unchanged", dtype=np.float64), chunks="auto"
        )
        #
        if ndim == ImageIOCONST.NIFTI_NDIMS:
            image = da.squeeze(image)
        #
        properties = ImageProperties.from_ras_affine(
            nib_image.affine, zooms=nib_image.header.get_zooms()
        )
        return self._to_spatial_image(image, properties)

    def read(self, **_) -> DataArray:
        """Read the image and return as a DataArray."""
        return self._from_nifti(str(self._image_path))


class _TIFFLevel:
    """One stored level of a TIFF's first series, read through tifffile's zarr view.

    Pickles by path and reopens on unpickle; the file closes when the level is collected.
    """

    def __init__(self, path: Path, level: int) -> None:
        self.path = path
        self.level = level
        tiff = tifffile.TiffFile(path)
        weakref.finalize(self, tiff.close)
        self._array = zarr.open_array(tiff.series[0].aszarr(level=level), mode="r")
        self.shape: tuple[int, ...] = self._array.shape
        self.ndim: int = self._array.ndim
        self.dtype: np.dtype = self._array.dtype
        self.chunks: tuple[int, ...] = self._array.chunks

    def __reduce__(self) -> tuple[type, tuple[Path, int]]:
        return type(self), (self.path, self.level)

    def __getitem__(self, key: Any) -> np.ndarray:
        return self._array[key]


class TIFFImageReader(ImageReaderBase):
    """Base image reader for the pyramid levels a TIFF's first series stores.

    Each level keeps the stored tiles as chunks and the stored values. RGB samples become the
    channels ``r``, ``g``, and ``b``, and other channels take the file's names; a series whose
    OME XML links one file per channel is read through its first file.

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    def __init__(self, image_path: str | Path) -> None:
        super().__init__(image_path)

    def _read_levels(self) -> list[DataArray]:
        """Read each stored level lazily and channel-first, refusing any other axes first."""
        path = Path(self._image_path)
        with tifffile.TiffFile(path) as tiff:
            series = tiff.series[0]
            n_levels, axes = len(series.levels), series.axes
            if axes == ImageIOCONST.TIFF_RGB_AXES and series.shape[-1] == ColorShapes.RGB:
                channels = list(ColorCONST.RGB)
            elif axes in ImageIOCONST.TIFF_CHANNEL_FIRST_AXES:
                channels = tiff.series(squeeze=False)[0].coords[ImageIOCONST.TIFF_CHANNEL_AXIS]
            else:
                raise TIFFReadError(TIFFReadError.UNSUPPORTED_AXES, path, axes, series.shape)
        #
        levels = []
        for i in range(n_levels):
            level = _TIFFLevel(path, i)
            data = da.from_array(level, chunks=level.chunks)
            # RGB samples move to the front, and a lone channel tifffile squeezed out returns
            if axes == ImageIOCONST.TIFF_RGB_AXES:
                data = da.moveaxis(data, -1, 0)
            elif ImageIOCONST.TIFF_CHANNEL_AXIS not in axes:
                data = data[np.newaxis]
            levels.append(
                to_spatial_image(
                    data, dims=SpatialCONST.IMAGE_DIMS_2D, c_coords=list(channels)
                )
            )
        #
        return levels

    def _get_transform(self, image: DataArray) -> list[dict]:
        """Get the identity transformation into the ``global`` coordinate system."""
        return [self._validate_transform_dict(image)]

    def read(self, **_) -> DataTree:
        """Read the image and return as a DataTree."""
        data = self._read_levels()
        return self._to_data_tree(data, transforms=self._get_transform(data[0]))


class NDPIImageReader(TIFFImageReader):
    """Image reader for ndpi images.

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.NDPI

    def _read_levels(self) -> list[DataArray]:
        """Read each stored level, warning for one that holds more than one page."""
        with tifffile.TiffFile(self._image_path) as ndpi_tiff:
            for i, level in enumerate(ndpi_tiff.series[0].levels):
                if len(level.pages) != 1:
                    with sidus_warning():
                        msg = WARN.NDPI_LEVEL_PAGES % (i, len(level.pages))
                        warnings.warn(msg, UserWarning, stacklevel=2)
        #
        return super()._read_levels()

    def _get_transform(self, image: DataArray) -> list[dict]:
        """Get the scale into microns from level 0's resolution tags, then the identity."""
        with tifffile.TiffFile(self._image_path) as ndpi_tiff:
            page = ndpi_tiff.series[0].levels[0].pages[0]
            tags = page.tags
            # tifffile gives the resolution as pixels per unit in x, y order
            scale = np.array(page.resolution[::-1])
        #
        if ImageIOCONST.TIFF_RESOLUTION_UNIT in tags:
            axes_unit = tags[ImageIOCONST.TIFF_RESOLUTION_UNIT].value
            cf = ImageIOCONST.TIFF_RESOLUTION_UNIT_TO_UM.get(axes_unit, None)
            if cf is not None:
                scale = cf / scale
        #
        physical = self._validate_transform_dict(
            image,
            transform={
                TransformCONST.TYPE: TransformCONST.SCALE,
                TransformCONST.SCALE: scale.tolist(),
            },
            output_name=SpatialCONST.PHYSICAL,
        )
        return [physical, *super()._get_transform(image)]

    def read(
        self,
        target_scales: int = ImageIOCONST.PYRAMID_SCALES,
        method: str | None = None,
        **_,
    ) -> DataTree:
        """Read the image as a DataTree whose pyramid is extended to ``target_scales`` levels.

        Args:
            target_scales: The number of levels to return; a file that stores fewer has the
                rest computed from its coarsest level.
            method: The downsampling method for the computed levels.
        """
        data = self._read_levels()
        _transforms = self._get_transform(data[0])
        #
        if len(data) >= target_scales:
            return self._to_data_tree(data, transforms=_transforms)
        #
        sf = np.repeat(ImageIOCONST.PYRAMID_SCALE_FACTOR, target_scales - len(data)).tolist()
        extra_scales = to_multiscale(data[-1], scale_factors=sf, method=method)
        #
        for scale_data in list(extra_scales.values())[1:]:
            data.append(scale_data[SpatialImageCONST.IMAGE_KEY])
        #
        return self._to_data_tree(data, transforms=_transforms)


class OMETIFFImageReader(TIFFImageReader):
    """Image reader for OME-TIFF images.

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.OMETIFF


def _check_astropath_image_version(store: str | Path) -> None:
    """Checks the AstroPath ImageVersion from the zarr store."""
    z = zarr.open(store, mode="r")
    astropath_version = z.attrs.get(AstroPathCONST.IMAGE_ATTRS, {})
    image_version = astropath_version.get(
        AstroPathCONST.IMAGE_VERSION, AstroPathCONST.IMAGE_VERSION_UNSET
    )
    if image_version != AstroPathCONST.IMAGE_VERSION_SUPPORTED:
        with sidus_warning():
            msg = WARN.UNSUPPORTED_ASTROPATH_IMAGE_VERSION % image_version
            warnings.warn(msg, UserWarning, stacklevel=2)


class OMEZarrImageReader(ImageReaderBase):
    """Image reader for OME-Zarr stores.

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.OMEZARR

    def __init__(self, image_path: str | Path) -> None:
        super().__init__(image_path)
        #
        image_loc = ZarrLocation(Path(self._image_path))
        image_node_list = list(Reader(image_loc)())
        #
        if len(image_node_list) != 1:
            error_type = "root node"
            raise _image_io_errors.OMEZarrReadError(
                self._image_path, (error_type, len(image_node_list))
            )
        #
        self._loaded_node = image_node_list[0].load(Multiscales)
        if self._loaded_node is None:
            error_type = "multiscale definition"
            raise _image_io_errors.OMEZarrReadError(self._image_path, (error_type, 0))
        self._node = self._loaded_node.node
        self._multiscale_attrs = self._get_multiscale_attrs()
        self.coordinate_systems = self._get_coordinate_systems()

    def _get_multiscale_attrs(self) -> list[dict, dict]:
        #
        multiscale_attrs = self._loaded_node.zarr.root_attrs.get(
            ImageIOCONST.MULTISCALES, None
        )
        #
        if len(multiscale_attrs) != 1:
            error_type = "multiscale definition"
            raise _image_io_errors.OMEZarrReadError(
                self._image_path, (error_type, len(multiscale_attrs))
            )
        return multiscale_attrs

    def _get_coordinate_systems(self) -> dict:
        coordinate_systems = self._multiscale_attrs[0].get(
            TransformCONST.COORDINATE_SYSTEMS, []
        )
        coordinate_systems = {cs[TransformCONST.NAME]: cs for cs in coordinate_systems}
        default_coordinate_system = coordinate_systems.get(SpatialCONST.INTRINSIC)
        #
        axes = self._node.metadata.get(TransformCONST.AXES, None)
        #
        if axes is None and default_coordinate_system is None:
            error_type = "transform"
            raise _image_io_errors.OMEZarrReadError(self._image_path, (error_type, 0))
        #
        if axes is not None and default_coordinate_system is not None:
            if default_coordinate_system[TransformCONST.AXES] != axes:
                raise _image_io_errors.OMEZarrTransformError(default_coordinate_system)
        elif axes is not None and default_coordinate_system is None:
            coordinate_systems[SpatialCONST.INTRINSIC] = {
                TransformCONST.NAME: SpatialCONST.INTRINSIC,
                TransformCONST.AXES: axes,
            }
        return coordinate_systems

    def _get_coordinate_system_axes(
        self,
        name: str | None = None,
        *,
        spatial: bool = False,
        fallback: bool = False,
    ) -> list[dict]:
        """Get the axes for a coordinate system by name.

        By default, the intrinsic coordinate system is used if no name is
        provided. ``Fallback`` can be used to use the intrinsic coordinate
        system if the specified coordinate system is not found.
        """
        name = name or SpatialCONST.INTRINSIC
        coordinate_system = (
            self.coordinate_systems.get(name, {}) if isinstance(name, str) else name
        )
        #
        axes = coordinate_system.get(TransformCONST.AXES, [])
        #
        if not axes and fallback:
            coordinate_system = self.coordinate_systems.get(SpatialCONST.INTRINSIC, {})
            axes = coordinate_system.get(TransformCONST.AXES, [])
        #
        if not axes:
            raise _image_io_errors.OMEZarrTransformError(coordinate_system)
        #
        if spatial:
            return [axis for axis in axes if axis[TransformCONST.TYPE] == TransformCONST.SPACE]
        #
        return axes

    def _get_transforms(self) -> dict:
        #
        transforms = self._multiscale_attrs[0].get(
            TransformCONST.COORDINATE_TRANSFORMATIONS, []
        )
        if len(transforms) == 1:
            transform = transforms[0]
            transform.setdefault(TransformCONST.INPUT, SpatialCONST.INTRINSIC)
            transform.setdefault(TransformCONST.OUTPUT, SpatialCONST.PHYSICAL)
            transforms = [transform]
        #
        new_transforms = []
        #
        for transform in transforms:
            #
            if TransformCONST.INPUT not in transform or TransformCONST.OUTPUT not in transform:
                raise _image_io_errors.OMEZarrTransformError(transform)
            #
            input_axes = self._get_coordinate_system_axes(transform[TransformCONST.INPUT])
            output_axes = self._get_coordinate_system_axes(
                transform[TransformCONST.OUTPUT],
                fallback=transform[TransformCONST.OUTPUT] == SpatialCONST.PHYSICAL,
            )
            #
            if len(input_axes) != len(output_axes):
                raise _image_io_errors.OMEZarrTransformError(transform)
            #
            new_transforms.append(
                self._validate_transform_dict(axes=input_axes, transform=transform)
            )
        #
        return new_transforms

    def _validate_output_coordinate_systems(self, transforms: list[dict]) -> list[dict]:
        """Validate the output coordinate systems across all transformations.

        Ensures only one transformation with the 'physical' output
        coordinate system (taken to specify the physical coordinate
        system). All other output coordinate systems must be unique.

        This is necessary because the output coordinate systems are used
        to define the coordinate system names.
        """
        output_cs = [t[TransformCONST.OUTPUT][TransformCONST.NAME] for t in transforms]
        #
        if output_cs.count(SpatialCONST.PHYSICAL) > 1 or len(set(output_cs)) != len(output_cs):
            raise _image_io_errors.OMEZarrTransformError(transforms)
        #
        if SpatialDataCONST.GLOBAL_CS not in output_cs:
            spatial_axes = self._get_coordinate_system_axes(spatial=True)
            global_transform = self._validate_transform_dict(
                axes=spatial_axes, output_name=SpatialDataCONST.GLOBAL_CS
            )
            transforms.append(global_transform)
        #
        return transforms

    def _get_image_data(self) -> list[DataArray]:
        #
        labels = self._node.metadata.get(ImageIOCONST.CHANNEL_NAMES, None)
        #
        axes = self._get_coordinate_system_axes()
        dims = [axis[TransformCONST.NAME] for axis in axes]
        units = {
            axis[TransformCONST.NAME]: axis.get(TransformCONST.UNIT, None)
            for axis in axes
            if axis[TransformCONST.TYPE] == TransformCONST.SPACE
        }
        #
        return [
            to_spatial_image(sc_data, dims=dims, c_coords=labels, axis_units=units)
            for sc_data in self._node.data
        ]

    def read(self, **_) -> DataTree:
        """Read the image and return as a DataTree."""
        _check_astropath_image_version(self._image_path)
        #
        transforms = self._get_transforms()
        transforms = self._validate_output_coordinate_systems(transforms)
        #
        data = self._get_image_data()
        #
        return self._to_data_tree(data, transforms=transforms)


class OMEZarrDisplacementFieldReader(ImageReaderBase):
    """Reader for OME-Zarr displacement-field stores.

    Returns a DataArray with dims such as ("y", "x", "d").

    Args:
        image_path: The path to the image, which can be a string or Path.
    """

    _type = ImageType.DISPLACEMENTS

    def __init__(self, image_path: str | Path) -> None:
        super().__init__(image_path)
        #
        array = zarr.open(Path(self._image_path), mode="r")
        self.attrs = array.attrs.get(ImageIOCONST.OME)

    def _get_coordinate_system(self) -> tuple[str, list[dict]]:
        #
        coordinate_systems = self.attrs.get(TransformCONST.COORDINATE_SYSTEMS, [])
        if not coordinate_systems or len(coordinate_systems) > 1:
            error_type = "one 'coordinateSystems' entry"
            raise _image_io_errors.DisplacementFieldReadError(
                error_type, len(coordinate_systems), self._image_path
            )
        #
        coordinate_system = coordinate_systems[0]
        # replace the displacement axis with name = 'c' and type = 'channel'
        for axis in coordinate_system[TransformCONST.AXES]:
            if axis.get(TransformCONST.TYPE) == TransformCONST.DISPLACEMENT:
                axis[TransformCONST.NAME] = SpatialCONST.C
                axis[TransformCONST.TYPE] = SpatialCONST.CHANNEL
        #
        displacement_axes = [
            axis
            for axis in coordinate_system[TransformCONST.AXES]
            if axis.get(TransformCONST.TYPE) == SpatialCONST.CHANNEL
        ]
        #
        if len(displacement_axes) != 1:
            error_type = "one 'displacement axis' entry"
            raise _image_io_errors.DisplacementFieldReadError(
                error_type, len(displacement_axes), self._image_path
            )
        return coordinate_system

    def _get_transform_to_coordinate_system(self) -> list:
        #
        transforms = self.attrs.get(TransformCONST.COORDINATE_TRANSFORMATIONS, [])
        #
        if len(transforms) > 1:
            error_type = "one 'coordinateTransformations' entry"
            raise _image_io_errors.DisplacementFieldReadError(
                error_type, len(transforms), self._image_path
            )
        #
        if not transforms:
            return [{}]
        #
        transform = transforms[0]
        #
        if transform.get(TransformCONST.TYPE) != TransformCONST.SEQUENCE:
            return [transform] if transform else []
        #
        return (
            transform.get(TransformCONST.TRANSFORMATIONS)
            or transform.get(TransformCONST.TRANSFORMATION)
            or []
        )

    def _get_scale_translation(
        self, transform: dict, spatial_axes: list[dict]
    ) -> tuple[list[float], list[float]]:
        #
        ndim = len(spatial_axes)
        #
        scale = [1.0] * ndim
        translation = [0.0] * ndim
        #
        for step in transform:
            if step.get(TransformCONST.TYPE) == TransformCONST.SCALE:
                scale = list(step[TransformCONST.SCALE])
            elif step.get(TransformCONST.TYPE) == TransformCONST.TRANSLATION:
                translation = list(step[TransformCONST.TRANSLATION])

        if len(scale) != ndim or len(translation) != ndim:
            error_type = "scale and translation to match spatial axes"
            found = f"{scale=}', '{translation=}', and '{ndim=}"
            raise _image_io_errors.DisplacementFieldReadError(
                error_type, found, self._image_path
            )
        #
        translation = [t + SpatialCONST.PIXEL_CENTER for t in translation]
        spatial_axes_names = [axis[TransformCONST.NAME] for axis in spatial_axes]
        #
        spacing = dict(zip(spatial_axes_names, scale, strict=True))
        origin = dict(zip(spatial_axes_names, translation, strict=True))

        return spacing, origin

    def read(self, **_) -> DataArray:
        #
        data = da.from_zarr(Path(self._image_path))
        #
        coordinate_system = self._get_coordinate_system()
        #
        dims = [axis[TransformCONST.NAME] for axis in coordinate_system[TransformCONST.AXES]]
        spatial_axes = [
            axis
            for axis in coordinate_system[TransformCONST.AXES]
            if axis.get(TransformCONST.TYPE) == TransformCONST.SPACE
        ]
        #
        if data.ndim != len(dims):
            error_type = "displacement field spatial dims to match coordinate system"
            found = f"{data.ndim=}' and '{dims=}"
            raise _image_io_errors.DisplacementFieldReadError(
                error_type, found, self._image_path
            )
        #
        data = _validate_image_dims(data, input_dims=dims)
        #
        transform = self._get_transform_to_coordinate_system()
        spacing, origin = self._get_scale_translation(transform, spatial_axes=spatial_axes)
        #
        data = to_spatial_image(
            data, dims=SpatialCONST.IMAGE_DIMS_2D, scale=spacing, translation=origin
        )
        #
        data.attrs[SpatialCONST.TRANSFORM_DICT] = [
            self._validate_transform_dict(data),
        ]
        #
        return data


IMAGE_READER_REGISTRY = {
    ImageType.DATAARRAY: DataArrayImageReader,
    ImageType.DATATREE: DataTreeImageReader,
    ImageType.NIFTI: NIFTIImageReader,
    ImageType.NDPI: NDPIImageReader,
    ImageType.OMETIFF: OMETIFFImageReader,
    ImageType.OMEZARR: OMEZarrImageReader,
    ImageType.DISPLACEMENTS: OMEZarrDisplacementFieldReader,
}


class ImageReader:
    """Class for reading images from various store formats."""

    @classmethod
    def create(cls, image_path: ImageInputTypes) -> ImageReaderBase:
        """Create an image reader based on the type of the input image.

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
        """Infer the type of a zarr store based on its structure."""
        z = ZarrLocation(image_path)
        #
        if not z.exists():
            raise _image_io_errors.OMEZarrReadError(image_path)
        #
        if z.zgroup:
            return ImageType.OMEZARR
        #
        zstore = zarr.open(z.path, mode="r")
        #
        array_keys = list(zstore.array_keys())
        if len(array_keys) == ImageIOCONST.DATAARRAY_ZARR_NARRAYS:
            return ImageType.DATAARRAY
        #
        group_keys = list(zstore.group_keys())
        if group_keys and all(k.startswith(SpatialCONST.SCALE) for k in group_keys):
            return ImageType.DATATREE
        #
        raise _image_io_errors.OMEZarrReadError(image_path)

    def _infer_image_type(self, image_path: ImageInputTypes) -> str:
        """Infer the type of the input image based on its type and structure.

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
            raise _image_io_errors.ImageReadInputError(image_path)
        suf = "".join(Path(image_path).suffixes).lower()
        #
        if suf.endswith(ImageIOCONST.NIFTI_SUFFIXES):
            return ImageType.NIFTI
        #
        if suf.endswith(ImageIOCONST.NDPI_SUFFIX):
            return ImageType.NDPI
        #
        if suf.endswith(ImageIOCONST.OME_TIFF_SUFFIXES):
            return ImageType.OMETIFF
        #
        if suf.endswith(ImageIOCONST.ZARR_SUFFIX):
            return self._infer_zarr_type(image_path)
        # look for zarr.json file to indicate displacements zarr
        if (Path(image_path) / ImageIOCONST.ZARR_METADATA_FILE).is_file():
            return ImageType.DISPLACEMENTS

        #
        raise _image_io_errors.ImageReadInputError(image_path)

    def get_image_reader(self, reader_type: str) -> ImageReaderBase:
        """Get the appropriate image reader class based on the inferred type.

        Args:
            reader_type: The type of the image reader.

        Returns:
            The class implementing the image reader.
        """
        reader_class = IMAGE_READER_REGISTRY.get(reader_type)
        if reader_class is None:
            raise _image_io_errors.ImageReadInputError(reader_type, is_reader=True)
        return reader_class


def read_image(image_path: ImageInputTypes, **kwargs) -> DataArray | DataTree:
    """Read an image from the given path and return as a DataArray or DataTree.

    Args:
        image_path: The path to the image.
        **kwargs: Keyword arguments for the reader of the image's type. An NDPI image
            takes ``target_scales``, the number of pyramid levels to return, and
            ``method``, the downsampling method for the levels its file does not store.

    Returns:
        The read image as a DataArray or DataTree.
    """
    return ImageReader.create(image_path).read(**kwargs)
