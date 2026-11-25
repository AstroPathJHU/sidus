"""Module that holds methods to get the image properties from images.

Also holds the ImageProperties class which is a useful utility to get the
image origin, shape, spacing, etc. for an image.
"""

from collections.abc import Callable, Generator
from itertools import islice
from typing import Self

import cv2
import dask
import dask.array as da
import numpy as np
from xarray import DataArray, DataTree

from sidus.logging.exceptions import ChunkBatchSizeError, ImageDimensionalityError
from sidus.shared._constants.dataconst import ColorShapes, SpatialCONST, TransformCONST
from sidus.utils._math import _deshear_affine
from sidus.utils._utils import _as_2d


class ImageProperties:
    """Class to hold image properties.

    Note, these are not the transformations. This class holds the intrinsic representation
    of an image. The transformation is read from the images in the :mod:`~.io.loaders._images`
    and :mod:`~.io.loaders._transforms` and stored separately. The intrinsic representation
    of the image is based on it's size and starts at (0.5, 0.5). This is not necessarily a
    pixel index representation, but an image representation. Transforming it with it's
    corresponding intrinsic coordinate transformation should effectively put it in "physical"
    coordinates.

    The package uses ``y`` / ``x`` coordinates and the affine matrix representation

    Args:
        spacing: The spacing of the image (tuple of two floats).
        origin: The origin of the image.
        direction: The direction of the image (2x2 matrix).
        ndim: The spatial dimensionality of the image, excluding any channel
            dimension. Supported values are 2 and 3 (default is 2).
        shape: The pixel shape of the image, one entry per dimension.
        channels: The number of channels, or the channel coordinate values.

    .. note::

        The 3D representation is not fully supported throughout the package. And
        support for 3D representations should be tested before trusted.
    """

    def __init__(
        self,
        spacing: tuple[float, float] | None = None,
        origin: list[float] | None = None,
        direction: list[list[float]] | None = None,
        ndim: int = 2,
        shape: tuple[int, int] | None = None,
        channels: int | None = None,
    ) -> None:
        self.ndim = ndim
        self.spacing = spacing
        self.origin = origin
        self.direction = direction
        self.channels = channels
        self.shape = shape

    def __repr__(self) -> str:
        return (
            "ImageProperties(\n"
            f"  ndim={self.ndim},\n"
            f"  spacing={self.spacing},\n"
            f"  origin={self.origin},\n"
            f"  direction={self.direction},\n"
            f"  shape={self.shape},\n"
            f"  channels={self.channels}\n)"
        )

    @classmethod
    def from_affine(
        cls,
        affine: np.ndarray,
        zooms: list[float] | None = None,
        ndim: int = 2,
        origin: list[float] | None = None,
    ) -> Self:
        """From the 3x3 part of an index->world affine, returns spacing and directions.

        Spacing -> norms of columns and the directions are the unit direction columns
        (3x3).

        Args:
            affine: The affine matrix.
            zooms: Optional zooms to verify spacing against.
            ndim: The number of dimensions (default is 2).
            origin: Optional origin to use instead of extracting from affine.
            max_angle: angle of allowed shear in the affine matrix.
        """
        _affine = _deshear_affine(affine)
        #
        a = _affine[:3, :3]
        spacing = np.array([np.linalg.norm(a[:, i]) for i in range(3)])
        spacing = np.where(spacing > 0, spacing, 1.0).tolist()
        if zooms is not None:
            for i in range(3):
                if not np.isclose(spacing[i], zooms[i]):
                    msg = (
                        f"Extracted spacing {spacing[i]} does not "
                        f"match header zooms {zooms[i]} along dimension {i}"
                    )
                    raise ValueError(msg)
        #
        direction = a / np.array(spacing)[np.newaxis, :]

        if origin is None:
            origin = (
                np.zeros(3).tolist() if _affine.shape == (3, 3) else _affine[:3, 3].tolist()
            )
        #
        return cls(spacing, origin, direction, ndim)

    @classmethod
    def from_ras_affine(
        cls, affine: np.ndarray, zooms: list[float] | None = None, ndim: int = 2
    ) -> Self:
        """Create ImageProperties from a RAS affine matrix.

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
    def from_spatial_image(cls, image: DataArray | None) -> Self:
        """Create ImageProperties from spatial image.

        Order of properties is determined by the order of
        dimensions in the image.

        The coordinates for a pixel is it's center. For an image in its intrinsic coordinate
        system the origin is then (0.5, 0.5). The transforms should be stored separately and
        reference an images intrinsic coordinate system. An image at (0,0) is assumed to be
        in it's intrinsic coordinate system and is set to (0.5, 0.5) automatically.

        Args:
            image: The spatial image.

        .. seealso::

            OME-Zarr specification of true coordinates vs. pixel coordinates (which is similar
            and cites the ITK conventions) -
            https://ngff.openmicroscopy.org/specifications/dev/index.html#coordinate-convention.
        """
        if image is None:
            return cls()
        #
        dims = [d for d in image.dims if d != SpatialCONST.C]
        origin = [image[i].values[0] for i in dims]
        #
        spacing = [
            (image[i].values[1] - image[i].values[0] if len(image[i].values) > 1 else 1.0)
            for i in dims
        ]
        #
        ndim = len(dims)
        #
        if np.allclose(np.array(origin), np.array([0.0] * ndim)):
            origin = [SpatialCONST.PIXEL_CENTER] * ndim
        #
        shape = tuple(image.sizes[d] for d in dims)
        #
        if SpatialCONST.C in image.dims and SpatialCONST.C in image.coords:
            channels = tuple(image.coords[SpatialCONST.C].values.tolist())
        elif SpatialCONST.C in image.dims:
            channels = tuple(range(image.sizes[SpatialCONST.C]))
        else:
            channels = None
        #
        return cls(spacing, origin, ndim=ndim, shape=shape, channels=channels)

    @property
    def ndim(self) -> int:
        """Get the spatial dimensionality of the image, excluding any channel dimension."""
        return self.__ndim

    @ndim.setter
    def ndim(self, value: int) -> None:
        if value not in SpatialCONST.SPATIAL_NDIMS_ALLOW:
            raise ImageDimensionalityError(value)
        self.__ndim = value

    @property
    def spacing(self) -> np.ndarray:
        """Get the spacing of the image."""
        return self.__spacing

    @spacing.setter
    def spacing(self, value: tuple | list | np.ndarray) -> None:
        self.__spacing = self.__parse_input_to_array(
            value, default=[1.0] * self.ndim, element_name="Spacing"
        )

    @property
    def origin(self) -> np.ndarray:
        """Get the origin of the image."""
        return self.__origin

    @origin.setter
    def origin(self, value: tuple | list | np.ndarray) -> None:
        self.__origin = self.__parse_input_to_array(
            value, default=[0.0] * self.ndim, element_name="Origin"
        )

    @property
    def direction(self) -> np.ndarray:
        """Get the direction of the image."""
        return self.__direction

    @direction.setter
    def direction(self, value: tuple | list | np.ndarray | None) -> None:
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
            msg = (
                "Direction must be None, a numpy array, list, or tuple with "
                "shape at least (ndim, ndim)."
            )
            raise ValueError(msg)
        self.__direction = value[: self.ndim, : self.ndim]

    @property
    def as_dict(self) -> dict:
        """Get the image properties as a dictionary."""
        return {
            SpatialCONST.SPACING: self.spacing.tolist(),
            SpatialCONST.ORIGIN: self.origin.tolist(),
            SpatialCONST.DIRECTION: self.direction.tolist(),
        }

    @property
    def axes(self) -> list[dict[str, str]]:
        """Get the axes names for the image properties."""
        axes = [
            {TransformCONST.NAME: SpatialCONST.C, TransformCONST.TYPE: SpatialCONST.CHANNEL}
        ]
        #
        spatial_dims = SpatialCONST.LABEL_DIMS_2D
        if self.ndim == SpatialCONST.NDIMS_3D - 1:
            spatial_dims = SpatialCONST.LABEL_DIMS_3D
        #
        axes.extend(
            {
                TransformCONST.NAME: dim,
                TransformCONST.TYPE: TransformCONST.SPACE,
                TransformCONST.UNIT: TransformCONST.MICROMETER,
            }
            for dim in spatial_dims
        )
        #
        return axes

    @property
    def shape(self) -> tuple[int, int] | tuple[int, int, int] | None:
        """Get the pixel shape of the image, one entry per dimension."""
        return self.__shape

    @shape.setter
    def shape(self, value: tuple[int, int] | tuple[int, int, int] | None) -> None:
        if value is None:
            self.__shape = None
            return
        if not isinstance(value, (tuple, list)) or len(value) != self.ndim:
            msg = (
                f"Shape must be a tuple or list of length {self.ndim}. "
                f"Got {value} of type {type(value)}."
            )
            raise ValueError(msg)
        self.__shape = tuple(value)

    @property
    def bbox_physical(self) -> np.ndarray:
        """Get the bounding box of the image in physical coordinates.

        Returns:
            A numpy array of shape (ndim, 2) containing the min and max physical
            coordinates along each dimension.
        """
        if self.shape is None:
            msg = "Shape must be set to compute physical bounding box."
            raise ValueError(msg)
        #
        bbox_min = self.origin - self.spacing / 2.0
        shape = np.array(self.shape)
        bbox_max = self.origin + self.spacing * (shape - 0.5)
        #
        return np.stack([bbox_min, bbox_max], axis=1)

    @property
    def bbox_pixel(self) -> np.ndarray:
        """Get the bounding box of the image in pixel coordinates.

        Returns:
            A numpy array of shape (ndim, 2) containing the min and max pixel
            coordinates along each dimension.
        """
        if self.shape is None:
            msg = "Shape must be set to compute pixel bounding box."
            raise ValueError(msg)
        return np.array([[0, self.shape[i]] for i in range(self.ndim)])

    @property
    def affine(self) -> np.ndarray:
        """Build the affine matrix for the instrinic coordinate system.

        When the transformation is take from the original image this is the
        correct affine. Typically the image is then set to take a regular
        origin and spacing and a transformation is extracted from it. Meaning
        that this information does not hold the entire transformation contract
        without the affine transformation that the images hold in their
        SpatialData attributes.

        This is here as a compatibility legacy property. It will be removed in the
        future. The correct transformation is on the image in the attrs `transform`
        SpatialData key.
        """
        ndim = self.ndim
        affine = np.eye(ndim + 1)
        affine[:ndim, :ndim] = self.direction * self.spacing[np.newaxis, :]
        affine[:ndim, ndim] = self.origin
        return affine

    def __parse_input_to_array(
        self,
        value: tuple | list | np.ndarray | None,
        default: list | np.ndarray,
        element_name: str,
        dtype: np.dtype = np.float64,
    ) -> np.ndarray:
        """Parse input value to a list of length ndim."""
        if value is None:
            return np.asarray(default, dtype=dtype)
        #
        if not isinstance(value, (tuple, list, np.ndarray)) or len(value) < self.ndim:
            msg = (
                f"{element_name} must be None, a numpy array, list, or tuple "
                f"of at least ndim ({self.ndim}) elements."
            )
            raise ValueError(msg)
        #
        return np.asarray(value, dtype=dtype)[: self.ndim]


def _compute_coordinates(image: DataArray, reference_shape: tuple | None = None) -> DataArray:
    """Compute coordinates for the image based on its shape and a reference.

    Args:
        image: The image to compute coordinates for.
        reference_shape: An optional shape to use as a reference
            for computing coordinates.

    Returns:
        The image with `y`/`x` pixel-center coordinates assigned.
    """
    img_shape = image.shape[-2:]
    # default to 0.5 based coordinates
    y_coords = (np.arange(img_shape[0]) + SpatialCONST.PIXEL_CENTER).astype(np.float64)
    x_coords = (np.arange(img_shape[1]) + SpatialCONST.PIXEL_CENTER).astype(np.float64)
    # if a tuple was passed, use it as the original shape and compute
    # spacing then recompute coordinates
    if reference_shape is not None and len(reference_shape) == SpatialCONST.LABEL_NDIMS_2D:
        spacing = (
            reference_shape[0] / img_shape[0],
            reference_shape[1] / img_shape[1],
        )
        y_coords *= spacing[0]
        x_coords *= spacing[1]
    #
    return image.assign_coords({SpatialCONST.Y: y_coords, SpatialCONST.X: x_coords})


def _validate_image_dims(
    image: np.ndarray | da.Array | DataArray,
    input_dims: list | None = None,
) -> DataArray | np.ndarray | da.Array:
    """Check for the correct number of and the channel dimension is first.

    If the channel dimension is not first, move it to the front.

    Args:
        image: The image to check.
        input_dims: The expected dimensions of the image. If None, will
            attempt to infer the channel dimension as the smallest
            dimension.
    """
    if image.ndim < SpatialCONST.LABEL_NDIMS_2D or image.ndim > SpatialCONST.NDIMS_3D:
        msg = (
            "Unsupported image shape. Must be 2D or 3D with channel "
            f"dimension or 4D with z dimension. Got shape {image.shape}."
        )
        raise ValueError(msg)
    #
    if image.ndim == SpatialCONST.LABEL_NDIMS_2D:
        return image
    #
    if isinstance(image, DataArray):
        #
        if image.ndim == SpatialCONST.NDIMS_2D:
            if image.dims == SpatialCONST.IMAGE_DIMS_2D:
                return image
            return image.transpose(*SpatialCONST.IMAGE_DIMS_2D)
        #
        if image.ndim == SpatialCONST.NDIMS_3D:
            if image.dims == SpatialCONST.IMAGE_DIMS_3D:
                return image
            return image.transpose(*SpatialCONST.IMAGE_DIMS_3D)
    #
    if not isinstance(image, (np.ndarray, da.Array)):
        msg = (
            f"Unsupported image type {type(image)}. Expected a numpy "
            "array, dask array, or xarray DataArray."
        )
        raise TypeError(msg)
    #
    channel_axis = (
        np.argmin(np.array(image.shape))
        if input_dims is None
        else input_dims.index(SpatialCONST.C)
    )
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
) -> str | None:
    """Helper function to find a scale in multiscale image groups.

    Args:
        image: The image (DataArray or DataTree) to find the scale in.
            If DataArray, it will return None. Can also be a list of scales.
        scale: The scale to find. If None, it will return None.

    Returns:
        The resolved scale name, or None if `image` is not multiscale or
        `scale` is None.
    """
    if scale is None or not isinstance(image, (DataTree, list, tuple)):
        return None
    #
    groups = image if isinstance(image, (list, tuple)) else image.groups
    #
    x_str = str(scale)
    #
    if x_str not in groups and SpatialCONST.SCALE in x_str:
        x_str = SpatialCONST.DATATREE_SEPARATOR + str(scale)
    if x_str not in groups:
        x_str = SpatialCONST.DATATREE_SEPARATOR + SpatialCONST.SCALE + str(scale)
    if x_str not in groups:
        x_str = SpatialCONST.SCALE + str(scale)
    #
    if x_str not in groups:
        msg = f"scale {scale} not found in scales. Possible scales: {groups}"
        raise ValueError(msg)
    return x_str


def cache_display_limits(image: DataArray) -> DataArray:
    """Cache limits for channels as coordinates on the channel dimension."""
    spatial_dims = [dim for dim in image.dims if dim != SpatialCONST.C]
    vmin = image.min(dim=spatial_dims).compute()
    vmax = image.max(dim=spatial_dims).compute()

    return image.assign_coords(
        {
            "vmin": (SpatialCONST.C, vmin.data),
            "vmax": (SpatialCONST.C, vmax.data),
        }
    )


type ChunkGeneric = type
"""The type of a chunk, either a numpy array or a dask array."""


# pylint: disable=redefined-outer-name
def _map_chunks[ChunkGeneric: type](
    labels: DataArray | da.Array,
    func: Callable[..., ChunkGeneric],
    *args: object,
    batch_size: int = 8,
) -> Generator[ChunkGeneric]:
    """Yield ``func(chunk, y0, x0, *args)`` for each chunk, run as one dask task per chunk.

    ``(y0, x0)`` is the chunk's pixel offset in the whole raster. Tasks are computed
    ``batch_size`` at a time in one dask call, in row-major order.
    """
    labels = da.asarray(labels.data if isinstance(labels, DataArray) else labels)
    #
    if batch_size < 1:
        raise ChunkBatchSizeError(batch_size)
    #
    blocks = labels.to_delayed()
    ys = np.cumsum((0, *labels.chunks[0]))
    xs = np.cumsum((0, *labels.chunks[1]))
    tasks = (
        dask.delayed(func)(blocks[i, j], int(ys[i]), int(xs[j]), *args)
        for i, j in np.ndindex(blocks.shape)
    )
    #
    while batch := list(islice(tasks, batch_size)):
        yield from dask.compute(*batch)


def mask_bbox(
    chunk: np.ndarray, background: int = 0
) -> dict[int, tuple[int, int, int, int, int]]:
    """Compute the pixel count and bounding box of every label in one raster chunk.

    Args:
        chunk: A 2-D integer array, such as one chunk of a labels element.
        background: The label value that is not a region and is left out.

    Returns:
        A mapping from label to ``(count, y0, x0, y1, x1)``: the number of pixels holding
        the label and its bounding box in chunk-local pixel indices, with exclusive maxima.
        A chunk holding only the background returns an empty mapping.
    """
    ys, xs = np.nonzero(chunk != background)
    if not ys.size:
        return {}
    #
    labels, inverse, counts = np.unique(chunk[ys, xs], return_inverse=True, return_counts=True)
    #
    n = len(labels)
    ymin = np.full(n, chunk.shape[0], dtype=np.int64)
    xmin = np.full(n, chunk.shape[1], dtype=np.int64)
    ymax = np.zeros(n, dtype=np.int64)
    xmax = np.zeros(n, dtype=np.int64)
    #
    np.minimum.at(ymin, inverse, ys)
    np.minimum.at(xmin, inverse, xs)
    np.maximum.at(ymax, inverse, ys + 1)
    np.maximum.at(xmax, inverse, xs + 1)
    #
    return {
        int(lab): (int(count), int(y0), int(x0), int(y1), int(x1))
        for lab, count, y0, x0, y1, x1 in zip(
            labels, counts, ymin, xmin, ymax, xmax, strict=True
        )
    }


def _chunk_bounds(
    chunk: np.ndarray, y0: int, x0: int, background: int
) -> dict[int, tuple[int, int, int, int, int]]:
    """Return :func:`mask_bbox` of one chunk with its boxes offset into whole-raster indices."""
    return {
        lab: (count, r0 + y0, c0 + x0, r1 + y0, c1 + x0)
        for lab, (count, r0, c0, r1, c1) in mask_bbox(chunk, background).items()
    }


def label_bounds(
    labels: DataArray | da.Array, background: int = 0, batch_size: int = 8
) -> dict[int, tuple[int, int, int, int, int]]:
    """Compute the pixel count and bounding box of every label in a raster.

    The raster is visited one batch of chunks at a time, so a labels element larger than
    memory is measured without being loaded whole.

    Args:
        labels: A 2-D integer raster, as a labels element or a dask array.
        background: The label value that is not a region and is left out.
        batch_size: The number of chunks computed together in one dask call.

    Raises:
        ChunkBatchSizeError: If ``batch_size`` is less than one.

    Returns:
        A mapping from label to ``(count, y0, x0, y1, x1)``: the number of pixels holding
        the label and its bounding box in pixel indices, with exclusive maxima.
    """
    bounds = {}
    for boxes in _map_chunks(labels, _chunk_bounds, background, batch_size=batch_size):
        for lab, (count, r0, c0, r1, c1) in boxes.items():
            n, y0, x0, y1, x1 = bounds.get(lab, (0, r0, c0, r1, c1))
            bounds[lab] = (n + count, min(y0, r0), min(x0, c0), max(y1, r1), max(x1, c1))
    #
    return bounds


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an RGB or RGBA image to grayscale.

    Args:
        image: A numpy array representing the RGB or RGBA image.
    """
    if image.ndim < SpatialCONST.NDIMS_2D:
        return image
    cc = [i for i, s in enumerate(image.shape) if s <= ColorShapes.RGBA]
    channel_axis = np.argmin(image.shape) if not cc else cc[0] if len(cc) == 1 else 0
    if image.shape[channel_axis] == ColorShapes.RGB:
        weights = np.array([0.2989, 0.5870, 0.1140])
    elif image.shape[channel_axis] == ColorShapes.RGBA:
        weights = np.array([0.2989, 0.5870, 0.1140, 0.0])
    else:
        msg = "Unsupported number of channels for RGB to grayscale conversion."
        raise ValueError(msg)
    # Move channel axis to the last position
    image = np.moveaxis(image, channel_axis, -1)
    return np.tensordot(image, weights, axes=([-1], [0]))


def get_image_polarity(
    img: np.ndarray,
    tol: int = 50,
    min_bkg_fraction: float = 0.2,
    max_pixels: int = 1_000_000_000,
    rng: np.random.Generator | int | None = None,
    image_polarity: str | None = None,
) -> str:
    """Classify an image as bright (white background) or dark (black).

    Supports 0 to 255 images and very large images via subsampling.

    Args:
        img: image, Values may be 0 to 255 uint8.
        tol: Tolerance around background levels (0 and 1 AFTER normalization).
            Values in [0, tol] -> black; [1 - tol, 1] -> white.
        min_bkg_fraction: Minimum fraction of pixels near 0 or 1 required for
            confident classification.
        max_pixels: Max number of pixels to use for classification. If image is
            larger, a random subset of this size is sampled.
        rng: Random generator or seed for reproducible sampling. If None, uses
            a default seed.
        image_polarity: If provided, must be 'bright' or 'dark'. If not None,
            this value is returned directly without analysis.

    """
    if image_polarity is not None:
        if image_polarity not in ("bright", "dark"):
            msg = "image_polarity must be either 'bright' or 'dark'."
            raise ValueError(msg)
        return image_polarity
    #
    img_gray = rgb_to_gray(img)
    #
    # Randomly sample pixels if image is huge
    #
    flat = img_gray.ravel()
    n_pixels = flat.size

    if n_pixels > max_pixels:
        #
        if rng is None or isinstance(rng, int):
            rng = np.random.default_rng(rng if isinstance(rng, int) else 0)
        #
        idx = rng.choice(n_pixels, size=max_pixels, replace=False)
        samples = flat[idx]
    else:
        samples = flat
    #
    # Compute background fractions on sampled pixels
    #
    near_black = float(np.mean(samples <= tol))
    near_white = float(np.mean(samples >= (255.0 - tol)))
    #
    # Classification logic
    #
    if max(near_black, near_white) < min_bkg_fraction:
        msg = "Image background is ambiguous; cannot classify as bright or dark."
        raise ValueError(msg)
    if near_white > near_black:
        return "bright"
    return "dark"


def imsize_filter(im: np.ndarray, size: int = 500) -> np.ndarray:
    """Perform a size filter on an image.

    https://www.geeksforgeeks.org/python-opencv-connected-component-labeling-and-analysis/

    Args:
        im: the image
        size: the minimum size of objects allowed
    """
    _, label_id, values, _ = cv2.connectedComponentsWithStats(
        im.astype(np.uint8), connectivity=4
    )
    #
    keep = values[:, cv2.CC_STAT_AREA] >= size
    keep[0] = False  # background label is never kept
    #
    return keep[label_id].astype(np.uint8)


def _ostu_threshold(image: np.ndarray, image_polarity: str) -> np.ndarray:
    """Compute Otsu's threshold for an image based on its polarity.

    Args:
        image: The input grayscale image.
        image_polarity: The polarity of the image, either 'bright' or 'dark'.
    """
    if image_polarity == "bright":
        operation = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    else:
        operation = cv2.THRESH_BINARY + cv2.THRESH_OTSU
    _, mask = cv2.threshold(image, 0, 1, operation)
    return mask


def rescale_image(
    image: np.ndarray,
    output_shape: tuple[int, int] | None = None,
    input_scale: float | tuple[float, float] | None = None,
    output_scale: float | tuple[float, float] | None = None,
    interp: str | None = None,
    *,
    is_mask: bool = True,
) -> np.ndarray:
    """Scale an image to a desired output scale.

    Args:
        image: A 2D numpy array representing the low-resolution image.
        output_shape: The desired shape of the output image as a tuple
            (new_h, new_w).
        input_scale: The scale of the input image.
        output_scale: The desired scale of the output image.
        is_mask: A boolean indicating if the image is a mask (binary values)
            or a regular image. Default is True.
        interp: The interpolation method to use for rescaling. If None, it
            will be determined based on whether the image is a mask or not.
    """
    if output_shape is not None:
        new_h, new_w = output_shape
    elif input_scale is not None and output_scale is not None:
        sy, sx = _as_2d(input_scale) / _as_2d(output_scale)
        #
        new_w = round(image.shape[1] * sx)
        new_h = round(image.shape[0] * sy)
    else:
        msg = "Either output_shape or both input_scale and output_scale must be provided."
        raise ValueError(msg)
    #
    if is_mask:
        interp = cv2.INTER_NEAREST
    elif interp is not None:
        interp = {
            "nearest": cv2.INTER_NEAREST,
            "linear": cv2.INTER_LINEAR,
            "cubic": cv2.INTER_CUBIC,
            "area": cv2.INTER_AREA,  # good for downsampling
            "lanczos": cv2.INTER_LANCZOS4,
        }[interp]
    else:
        interp = cv2.INTER_LINEAR
    #
    m = cv2.resize(image, (new_w, new_h), interpolation=interp)
    #
    return (m > 0).astype(image.dtype) if is_mask else m


def rect_sum(s: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> np.ndarray:
    """Rectangle sum via integral image S over [y0:y1, x0:x1), vectorized.

    y/x arrays are broadcastable to a common shape.
    """
    return s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0]


def compute_coverage(s: np.ndarray, sy: int, sx: int, ty: int, tx: int) -> np.ndarray:
    """Compute coverage in [0,1] for given ranges with integral image."""
    #
    area = (ty - sy) * (tx - sx)
    covered = rect_sum(s, sy, sx, ty, tx)
    return np.divide(
        covered.astype(np.float64),
        area,
        out=np.zeros_like(area, dtype=np.float64),
        where=area > 0,
    ).astype(np.float32)
