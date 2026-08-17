"""Image processing utilities."""

from typing import ClassVar, Self

import cv2
import dask.array as da
import numpy as np
from scipy.ndimage import distance_transform_edt
from xarray import DataArray, DataTree

from sidus.shared._constants.dataconst import DEFCONST, ColorShapes, SpatialCONST
from sidus.utils._utils import _as_2d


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
    y_coords = (np.arange(img_shape[0]) + 0.5).astype(np.float64)
    x_coords = (np.arange(img_shape[1]) + 0.5).astype(np.float64)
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


class ImageProperties:
    """Class to hold image properties.

    Args:
        spacing: The spacing of the image (tuple of two floats).
        origin: The origin of the image.
        direction: The direction of the image (2x2 matrix).
        ndim: The number of dimensions (default is 2).
        shape: The pixel shape of the image, one entry per dimension.
        channels: The number of channels, or the channel coordinate values.
    """

    AFFINE_SHAPES_ALLOW: ClassVar[tuple[tuple[int, int], ...]] = ((3, 3),)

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
        """Create ImageProperties from an affine matrix.

        Args:
            affine: The affine matrix.
            zooms: Optional zooms to verify spacing against.
            ndim: The number of dimensions (default is 2).
            origin: Optional origin to use instead of extracting from affine.
        """
        _affine = affine[:3, :3]
        spacing = np.array([np.linalg.norm(_affine[:, i]) for i in range(3)])
        spacing = np.where(spacing > 0, spacing, 1.0).tolist()
        #
        if zooms is not None:
            for i in range(3):
                if not np.isclose(spacing[i], zooms[i]):
                    msg = (
                        f"Extracted spacing {spacing[i]} does not "
                        f"match header zooms {zooms[i]} along dimension {i}"
                    )
                    raise ValueError(msg)
        #
        direction = _affine / np.array(spacing)[np.newaxis, :]
        #
        if origin is None:
            origin = np.zeros(3).tolist() if affine.shape == (3, 3) else affine[:3, 3].tolist()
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

        By SpatialData convention, pixel coordinates are centered
        (e.g. the first pixel center is at 0.5, not 0.0). If the image's
        spatial coordinates start at 0 (i.e. no transform has been applied
        yet), the origin is re-centered to 0.5 per axis. Loaders are
        responsible for carrying the original (pre-load) transform
        separately; this re-centering only affects the default,
        untransformed pixel-space origin.

        Args:
            image: The spatial image.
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
        ndim = image.ndim - 1
        #
        if np.allclose(np.array(origin), np.array([0.0] * ndim)):
            origin = [0.5] * ndim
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
            "spacing": self.spacing.tolist(),
            "origin": self.origin.tolist(),
            "direction": self.direction.tolist(),
        }

    @property
    def affine(self) -> np.ndarray:
        """Get the affine matrix from the image properties."""
        ndim = self.ndim
        affine = np.eye(ndim + 1)
        affine[:ndim, :ndim] = self.direction * self.spacing[np.newaxis, :]
        affine[:ndim, ndim] = self.origin
        return affine

    @property
    def axes(self) -> list[str]:
        """Get the axes names for the image properties."""
        axes = [{"name": SpatialCONST.C, "type": "channel"}]
        #
        if self.ndim == SpatialCONST.NDIMS_3D - 1:
            axes.append({"name": SpatialCONST.Z, "type": "space", "unit": "micrometer"})

        axes.extend(
            [
                {"name": SpatialCONST.Y, "type": "space", "unit": "micrometer"},
                {"name": SpatialCONST.X, "type": "space", "unit": "micrometer"},
            ]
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


def _parse_image_shape(image: np.ndarray | da.Array | tuple | list) -> tuple[int, int]:
    """Parse image shape from input to allow either image array or (H,W)."""
    if isinstance(image, (list, tuple)) and len(image) == SpatialCONST.LABEL_NDIMS_2D:
        return tuple(image)
    return image.shape[:2]


def _parse_bounds(bounds: tuple | list | np.ndarray) -> tuple[int, int, int, int]:
    """Parse nested or flat bounds into (y0, y1, x0, x1).

    Bounds may be given nested as ((y0, x0), (y1, x1)), or flat as
    (y0, y1, x0, x1).

    Args:
        bounds: The bounds, nested or flat.

    Returns:
        A tuple (y0, y1, x0, x1).
    """
    bounds = np.asarray(bounds)
    if bounds.ndim == SpatialCONST.LABEL_NDIMS_2D:
        (y0, x0), (y1, x1) = bounds
    else:
        y0, y1, x0, x1 = bounds
    return y0, y1, x0, x1


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Compute the bounding box of the non-zero region in a 2D boolean mask.

    Args:
        mask: A 2D boolean numpy array.

    Returns:
        A tuple (ymin, xmin, ymax, xmax) representing the bounding box of the
        non-zero region. Returns None if there is no foreground.
    """
    #
    if not mask.any():
        return None  # no foreground
    ys = np.any(mask, axis=1)
    xs = np.any(mask, axis=0)
    ymin = ys.argmax()
    ymax = len(ys) - ys[::-1].argmax()  # exclusive
    xmin = xs.argmax()
    xmax = len(xs) - xs[::-1].argmax()  # exclusive
    return ymin, xmin, ymax, xmax


def get_channel_axis(image: np.ndarray) -> int:
    """Determine the channel axis of an image array.

    Args:
        image: A numpy array representing the image.
    """
    axis_sizes = image.shape
    # for rgb images, channel axis is usually the one with size 3 or 4
    channel_candidates = [i for i, s in enumerate(axis_sizes) if s <= ColorShapes.RGBA]
    # return the minimum axis if no candidates found
    if not channel_candidates:
        return np.argmin(axis_sizes)
    # if only one candidate, return it
    if len(channel_candidates) == 1:
        return channel_candidates[0]
    # fallback: typically happens when x and y are small
    return 0


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an RGB or RGBA image to grayscale.

    Args:
        image: A numpy array representing the RGB or RGBA image.
    """
    if image.ndim < SpatialCONST.NDIMS_2D:
        return image
    channel_axis = get_channel_axis(image)
    if image.shape[channel_axis] == ColorShapes.RGB:
        # RGB to grayscale conversion
        weights = np.array([0.2989, 0.5870, 0.1140])
    elif image.shape[channel_axis] == ColorShapes.RGBA:
        # RGBA to grayscale conversion (ignore alpha channel)
        weights = np.array([0.2989, 0.5870, 0.1140, 0.0])
    else:
        msg = "Unsupported number of channels for RGB to grayscale conversion."
        raise ValueError(msg)
    # Move channel axis to the last position
    image = np.moveaxis(image, channel_axis, -1)
    return np.tensordot(image, weights, axes=([-1], [0]))


def _get_image_polarity(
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


def get_image_mask(
    image_like: np.ndarray,
    threshold: float | str = "otsu",
    kernel_size: int = 10,
    size_filter: int = 50,
    image_polarity: str | None = None,
    expansion: int = 1,
    *,
    ostu_fall_back: bool = False,
) -> np.ndarray:
    """Create a binary mask from an image.

    Starts by converting the image to gray scale (if its not already),
    Next apply a threshold, either using 'ostu' method or using an input
    threshold value. Will try to detect the image polarity based on pct of
    values closer to 0 or 255. Finally, applies morphological closing with a
    square kernel of specified size to fill small holes in the mask. If
    size_filter is provided, will also filter out small objects in the mask,
    first eroding before filtering and dilating back after filtering to
    preserve object shapes.

    `image_like` values are expected in the 0-255 (``uint8``) range: the
    grayscale conversion result is cast to `uint8` before thresholding and
    polarity detection ("closer to 0 or 255" above). This function does not
    normalize its input, so a float image already scaled to ``[0, 1]`` is
    truncated by the ``uint8`` cast (almost every value truncates to ``0``);
    a caller with a ``[0, 1]`` float image must scale it by 255 first.

    Args:
        image_like: The input image.
        threshold: The threshold value for binarization.
        kernel_size: The size of the structuring element for morphological
            closing.
        size_filter: The minimum size of objects to keep in the mask. If None
            or 0, no size filtering is applied.
        ostu_fall_back: If True, will apply Otsu's thresholding if the
            provided threshold is not effective (e.g. all pixels are above or
            below the threshold).
        image_polarity: The polarity of the image, either 'bright' or 'dark'.
            If None, will be automatically determined based on the image
            histogram.
        expansion: The amount to expand the mask by.

    Returns:
        A binary mask, with 0s for background and 1s for foreground.
    """
    img_gray = rgb_to_gray(image_like).astype(np.uint8)
    #
    image_polarity = _get_image_polarity(img_gray, image_polarity=image_polarity)

    #
    def _ostu_fall_back(img_gray: np.ndarray, image_polarity: str) -> np.ndarray:
        if ostu_fall_back:
            return _ostu_threshold(img_gray, image_polarity)
        return np.zeros_like(img_gray, dtype=np.uint8)

    if isinstance(threshold, str) and threshold.lower() == "otsu":
        mask = _ostu_threshold(img_gray, image_polarity)
    elif image_polarity == "bright":
        if img_gray.min() >= threshold:
            mask = _ostu_fall_back(img_gray, image_polarity)
        else:
            mask = img_gray < threshold
    elif img_gray.max() <= threshold:
        mask = _ostu_fall_back(img_gray, image_polarity)
    else:
        mask = img_gray > threshold
    #
    mask = mask.astype(np.uint8)
    #
    if not kernel_size:
        return mask
    #
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    #
    if expansion not in (None, 0):
        expansion_kernel = np.ones((expansion, expansion), np.uint8)
        mask = cv2.dilate(mask, expansion_kernel, iterations=1)
    #
    filled_holes = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    #
    if size_filter in (None, 0):
        return filled_holes
    # shrink
    e = cv2.erode(np.uint8(filled_holes), kernel, iterations=1)
    # filter
    filter_image = imsize_filter(e, size_filter)
    # grow back
    return cv2.dilate(filter_image, kernel, iterations=1)


def _get_image_mask_from_datatree(
    image: DataTree | DataArray,
    mask: np.ndarray | None,
    scale: str | None = None,
    channel: int = 0,
    **kwargs,
) -> np.ndarray | None:
    """Get binary mask from xarray DataTree image structure."""
    if isinstance(mask, bool):
        if not mask:
            return None
    elif mask is not None:
        return mask
    #
    if not isinstance(image, DataTree):
        image_to_mask = image
    else:
        if scale is None:
            scales = image.groups[1:]
            scale = scales[-1]
            for s in scales:
                if (
                    max(image[s][SpatialCONST.Y].shape + image[s][SpatialCONST.X].shape)
                    < DEFCONST.SMALL_IMAGE_SIZE
                ):
                    scale = s
                    break
        #
        image_to_mask = image[scale].image
    #
    if image_to_mask.ndim > SpatialCONST.LABEL_NDIMS_2D:
        if channel is None:
            channel = 0
        image_to_mask = image_to_mask.isel(c=channel)
    #
    if mask is None and max(image_to_mask.shape) > DEFCONST.SMALL_IMAGE_SIZE:
        return None
    #
    return get_image_mask(image_to_mask.values, **kwargs)


def _parse_rescale_factors(
    input_scale: float | tuple[float, float], output_scale: float | tuple[float, float]
) -> np.ndarray:
    """Parse input and output scales to compute scale factors.

    Args:
        input_scale: The scale of the input data. Can be a single float or a
            tuple of two floats representing (y_scale, x_scale). Sometimes
            called spacing.
        output_scale: The desired scale of the output data. Can be a single
            float or a tuple of two floats representing (y_scale, x_scale).
            Sometimes called spacing.

    Returns:
        A numpy array of shape (2,) representing the scale factors for y and x
        dimensions.
    """
    output_scale = _as_2d(output_scale)
    input_scale = _as_2d(input_scale)
    return input_scale / output_scale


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
        sy, sx = _parse_rescale_factors(input_scale, output_scale)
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


class ImageWeights:
    """Class to generate 2D image weights based on a specified method.

    Call the instance to generate weights, e.g. ``ImageWeights(image)()``.

    Args:
        image: Input image array to determine shape.
        border: Border specification for weight tapering. Can be None, a float
            (fraction of image size), or a list/tuple of two (y, x) or four
            (top, bottom, left, right) integers.
    """

    BORDER_AS_XY = 2
    BORDER_AS_XXYY = 4

    def __init__(
        self, image: np.ndarray, border: float | list | tuple | np.ndarray | None = None
    ) -> None:
        self.shape = _parse_image_shape(image)
        self.border = self.__parse_border(border)

    def __parse_border(self, border: float | list | tuple | np.ndarray | None) -> np.ndarray:
        if border is None:
            b = (np.array(self.shape) / 2).astype(int)
            return np.stack([b, b], axis=-1).flatten()
        #
        if isinstance(border, float):
            b = np.maximum(1, (np.array(self.shape) * border).astype(int))
            return np.stack([b, b], axis=-1).flatten()
        #
        if isinstance(border, (list, tuple, np.ndarray)):
            border = np.array(border)
            if border.size == self.BORDER_AS_XY:
                return np.stack([border, border], axis=-1).flatten()
            if border.size != self.BORDER_AS_XXYY:
                msg = (
                    "Border must be None, a number less than or equal to 1,"
                    f"or a list/tuple of two or four elements. Got {border}"
                )
                raise ValueError(msg)
            return border.astype(int)
        #
        msg = (
            "Border must be None, a number less than or equal to 1,"
            f"or a list/tuple of two or four elements. Got {border}"
        )
        raise ValueError(msg)

    def __call__(self, method: str = "raised-cosine") -> np.ndarray:
        """Generate weights based on the specified method.

        Args:
            method: Method for weight calculation. Either 'raised-cosine' or
                'distance'.
        """
        if method == "raised-cosine":
            return self.raised_cosine_weights()
        if method == "distance":
            return self.distance_weights()
        msg = (
            f"Unknown method '{method}'. Supported methods are 'raised-cosine' and 'distance'."
        )
        raise ValueError(msg)

    def _rc_asym_1d(self, n: int, left_w: int, right_w: int) -> np.ndarray:
        w = np.ones(n, np.float32)
        if left_w > 0:
            t = np.linspace(0, np.pi, left_w, dtype=np.float32, endpoint=False)
            w[:left_w] = 0.5 * (1 - np.cos(t))
        if right_w > 0:
            t = np.linspace(0, np.pi, right_w, dtype=np.float32, endpoint=False)
            w[-right_w:] = 0.5 * (1 - np.cos(t))[::-1]
        return w

    def raised_cosine_weights(self) -> np.ndarray:
        """2D raised-cosine that is 1.0 in the core and weighted based on input.

        1 at the core tapers to 0 across band corresponding to (ho, wo). If
        ho or wo is None, it defaults to h/2 or w/2 respectively. If ho or wo
        is 0 or negative, no tapering is done in that dimension.
        """
        #
        wy = self._rc_asym_1d(self.shape[0], self.border[0], self.border[1])
        wx = self._rc_asym_1d(self.shape[1], self.border[2], self.border[3])
        #
        return np.outer(wy, wx)

    def distance_weights(self) -> np.ndarray:
        """2D distance-based weights that is 1.0 in the core and tapers to 0.

        The weights are calculated based on the distance from the border.
        The weights are normalized to be between 0 and 1.
        """
        y0, y1 = self.border[0], self.shape[0] - self.border[1]
        x0, x1 = self.border[2], self.shape[1] - self.border[3]
        #
        im = np.ones(self.shape, dtype=np.float32)
        im[y0:y1, x0:x1] = 0.0
        #
        dist = distance_transform_edt(im)
        m = dist.max()
        m = 1 if m == 0 else m
        #
        return 1 - (dist / m)


def raised_cosine_weights(
    image: np.ndarray, border: float | list | tuple | np.ndarray | None = None
) -> np.ndarray:
    """Compute raised cosine weights for a 2D image.

    Args:
        image: Input image array.
        border: Border specification for weight tapering. Can be None, a float
            (fraction of image size), or a list/tuple of two integers.

    Returns:
        2D array of weights.
    """
    return ImageWeights(image, border=border)()


def distance_weights(
    image: np.ndarray, border: float | list | tuple | np.ndarray | None = None
) -> np.ndarray:
    """Compute distance-based weights for a 2D image.

    Args:
        image: Input image array.
        border: Border specification for weight tapering. Can be None, a float
            (fraction of image size), or a list/tuple of two integers.

    Returns:
        2D array of weights.
    """
    return ImageWeights(image, border=border)("distance")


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
