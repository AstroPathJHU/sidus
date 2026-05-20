"""
Access and utility functions for working with images.

Most methods access images from the xarray.DataTree and xarray.DataArray
format from SpatialData instances.
"""

from typing import Sequence

import dask.array as da
import numpy as np
from spatialdata import SpatialData
from spatialdata.models import Image2DModel
from spatialdata.transformations import Identity
from xarray import DataTree, DataArray

from sidus.shared._constants import SpatialDataCONST as SDCONST
from sidus.shared._docs import _docstring
from sidus.tools.sdata_utils._handler_base import DataHandlerBase
from sidus.tools.sdata_utils._elements import DataElementType
from sidus.tools.sdata_utils._utils import BBox


def add_image(
    sdata: SpatialData, image: DataArray | DataTree, label: str, **kwargs
):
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


def _compute_coordinates(
    image: DataArray, reference_shape: tuple | None = None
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


def _validate_image_dims(
    image: np.ndarray | da.Array | DataArray,
    input_dims: list | None = None,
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


def _validate_image_scale(
    image: DataTree | DataArray | list | tuple,
    scale: str | int | None = None,
) -> str:
    """
    Helper function to find a scale in multiscale image groups.

    Args:
        image: The image (DataArray or DataTree) to find the scale in.
            If DataArray, it will return None. Can also be a list of scales.
        scale: The scale to find. If None, it will return None.
    """
    if scale is None or not isinstance(image, (DataTree, list, tuple)):
        return None
    #
    if scale is None:
        raise ValueError(
            "Scale must be provided for multiscale images. "
            f"image has scales: {list(image.groups)}"
        )
    #
    if isinstance(image, (list, tuple)):
        groups = image
    else:
        groups = image.groups
    #
    x_str = str(scale)
    if x_str not in groups:
        x_str = "/scale" + str(scale)
    if x_str not in groups:
        x_str = "scale" + str(scale)
    if x_str not in groups:
        raise ValueError(
            f"scale {scale} not found in scales. Possible scales: {groups}"
        )
    return x_str


class ImageProperties:
    """
    Class to hold image properties.

    Args:
        spacing: The spacing of the image (tuple of two floats).
        origin: The origin of the image.
        direction: The direction of the image (2x2 matrix).
        ndim: The number of dimensions (default is 2).
    """

    def __init__(self, spacing=None, origin=None, direction=None, ndim=2):
        self.ndim = ndim
        self.spacing = spacing
        self.origin = origin
        self.direction = direction

    def __repr__(self):
        return (
            "ImageProperties(\n"
            f"  ndim={self.ndim},\n"
            f"  spacing={self.spacing},\n"
            f"  origin={self.origin},\n"
            f"  direction={self.direction}\n)"
        )

    @classmethod
    def from_affine(cls, affine, zooms=None, ndim=2, origin=None):
        """
        Create ImageProperties from an affine matrix.

        Args:
            affine: The affine matrix.
            zooms: Optional zooms to verify spacing against.
            ndim: The number of dimensions (default is 2).
        """
        _affine = affine[:3, :3]
        spacing = np.array([np.linalg.norm(_affine[:, i]) for i in range(3)])
        spacing = np.where(spacing > 0, spacing, 1.0).tolist()
        #
        if zooms is not None:
            for i in range(3):
                if not np.isclose(spacing[i], zooms[i]):
                    raise ValueError(
                        f"Extracted spacing {spacing[i]} does not "
                        f"match header zooms {zooms[i]} along dimension {i}"
                    )
        #
        direction = _affine / np.array(spacing)[:, np.newaxis]
        #
        if origin is None:
            if affine.shape == (3, 3):
                origin = np.zeros(3).tolist()
            else:
                origin = affine[:3, 3].tolist()
        #
        return cls(spacing, origin, direction, ndim)

    @classmethod
    def from_ras_affine(cls, affine, zooms=None, ndim=2):
        """
        Create ImageProperties from a RAS affine matrix.

        First, convert an index, RAS affine to index, LPS
        Done by left-multiplying diag([-1,-1,1,1]).

        Args:
            affine: The RAS affine matrix.
            zooms: Optional zooms to verify spacing against.
            ndim: The number of dimensions (default is 2).
        """
        lps_affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
        return cls.from_affine(lps_affine, zooms, ndim)

    @classmethod
    def from_spatial_image(cls, image: DataArray):
        """
        Create ImageProperties from spatial image.

        order of properties is determined by the order of
        dimensions in the image.

        Args:
            image: The spatial image.
        """
        #
        dims = [d for d in image.dims if d != "c"]
        origin = [image[i].values[0] for i in dims]
        #
        spacing = [
            (
                image[i].values[1] - image[i].values[0]
                if len(image[i].values) > 1
                else 1.0
            )
            for i in dims
        ]
        #
        ndim = image.ndim - 1
        #
        if np.allclose(np.array(origin), np.array([0.0] * ndim)):
            origin = [0.5] * ndim
        #
        return cls(spacing, origin, ndim=ndim)

    @property
    def spacing(self) -> np.ndarray:
        """Get the spacing of the image."""
        return self.__spacing

    @spacing.setter
    def spacing(self, value):
        self.__spacing = self.__parse_input_to_array(
            value, default=[1.0] * self.ndim, element_name="Spacing"
        )

    @property
    def origin(self) -> np.ndarray:
        """Get the origin of the image."""
        return self.__origin

    @origin.setter
    def origin(self, value):
        self.__origin = self.__parse_input_to_array(
            value, default=[0.0] * self.ndim, element_name="Origin"
        )

    @property
    def direction(self) -> np.ndarray:
        """Get the direction of the image."""
        return self.__direction

    @direction.setter
    def direction(self, value):
        if value is None:
            value = np.eye(self.ndim)
        #
        if isinstance(value, (list, tuple)):
            value = np.array(value)
        #
        if (
            not isinstance(value, np.ndarray)
            or value.shape[0] < self.ndim
            or value.shape[1] < self.ndim
        ):
            raise ValueError(
                "Direction must be None, a numpy array, list, or tuple with "
                "shape at least (ndim, ndim)."
            )
        self.__direction = value[: self.ndim, : self.ndim]

    @property
    def as_dict(self) -> dict:
        """
        Get the image properties as a dictionary.
        """
        return {
            "spacing": self.spacing.tolist(),
            "origin": self.origin.tolist(),
            "direction": self.direction.tolist(),
        }

    @property
    def affine(self) -> np.ndarray:
        """
        Get the affine matrix from the image properties.
        """
        affine = np.eye(self.ndim + 1)
        for i in range(self.ndim + 1):
            for j in range(self.ndim + 1):
                affine[i, j] = self.direction[i][j] * self.spacing[j]
            # affine[i, self.ndim] = self.origin[i]
        return affine

    @property
    def axes(self) -> list[str]:
        """
        Get the axes names for the image properties.
        """
        axes = [{"name": "c", "type": "channel"}]
        #
        if self.ndim == 3:
            axes.append({"name": "z", "type": "space", "unit": "micrometer"})

        axes.extend(
            [
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ]
        )
        #
        return axes

    def __parse_input_to_array(
        self, value, default, element_name, dtype=np.float64
    ):
        """
        Parse input value to a list of length ndim.
        """
        if value is None:
            return default
        #
        if (
            not isinstance(value, (tuple, list, np.ndarray))
            or len(value) < self.ndim
        ):
            raise ValueError(
                f"{element_name} must be None, a numpy array, list, or tuple "
                f"of at least ndim ({self.ndim}) elements."
            )
        #
        return np.asarray(value, dtype=dtype)[: self.ndim]


@_docstring.interpd
class ImageHandler(DataHandlerBase):
    """
    Handle the image when needed, mainly used by plotting methods.

    Args:
        data: The :class:`~spatialdata.SpatialData` instance,
            :class:`~xarray.DataTree`, or :class:`~xarray.DataArray`
            containing the image data.
        %(element_sampleid)s
        element_id: The element id for the image. This can be a
            string, a list of strings, or a :class:`~xarray.DataArray`
            containing the image data with an index that matches the
            element id.
        bb: The bounding box for the images. If None, it will be determined
            automatically based on the images and the coordinate system.
        %(element_coordinate_system)s
    """

    element_type = DataElementType.IMAGES

    def _image_at_scale(
        self,
        element: DataArray | DataTree,
        element_id: str | None = None,
        scale: str | int | None = None,
    ) -> DataArray:
        """
        Get the full size image at the selected scale

        Args:
            element_id: The element id to use. If None, will use the first
                element if only one is available, otherwise will raise an
                error. Can also be a DataArray or DataTree, in which case
                it will be returned directly.
            scale: The scale to use. If None, will use the default scale if
                available, otherwise will raise an error.
        """
        scale = self.get_scale(element_id, scale)
        _validate_image_scale(element, scale)
        return element if scale is None else element[scale]["image"]

    def _image_from_channels(
        self,
        element: DataArray | DataTree,
        element_id: str | None = None,
        channels: str | int | Sequence[str | int] | None = None,
    ) -> DataArray:
        """
        Get the image with only the selected channels.

        Args:
            element: The image element to select channels from.
            channels: The channels to select. If None, will use all channels.
                Can be a string, an int, or a list of strings or ints.
        """
        channels = self.get_attr("channels", channels, element_id=element_id)
        if channels is None:
            return element
        if isinstance(channels, int):
            return element.isel(c=channels)
        if isinstance(channels, str):
            return element.sel(c=channels)
        if not isinstance(channels, (list, tuple)):
            raise ValueError(
                f"Channels must be an int, string, or list of ints or strings. "
                f"Got {channels} of type {type(channels)}."
            )
        if all(isinstance(c, int) for c in channels):
            return element.isel(c=channels)
        if all(isinstance(c, str) for c in channels):
            return element.sel(c=channels)
        raise ValueError(
            "Channels must be all integers or all strings. Got "
            f"{channels} of types {[type(c) for c in channels]}"
        )

    def get_image(
        self,
        element_id: str | None = None,
        scale: str | int | None = None,
        bbox: (
            dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
            | bool
        ) = None,
        channels: str | int | Sequence[str | int] | None = None,
    ) -> DataArray:
        """
        Crop the image to the bounding box and return the cropped image.

        Args:
            element_id: The element id to use. If None, will use the first
                element if only one is available, otherwise will raise an
                error. Can also be a DataArray or DataTree, in which case
                it will be returned directly.
            scale: The scale to use. If None, will use the default scale if
                available, otherwise will raise an error.
        """
        element = self.get_element(element_id)
        element = self._image_at_scale(element, element_id, scale)
        element = self._image_from_channels(element, element_id, channels)
        #
        if bbox is False:
            return element
        #
        bbox: BBox | None = self.get_bbox(element_id=element_id, bbox=bbox)
        if bbox is None:
            return element
        #
        return element.sel(
            y=slice(bbox.ymin, bbox.ymax), x=slice(bbox.xmin, bbox.xmax)
        )
