"""more advance mathematical operations for images."""

import cv2
import dask.array as da
import numpy as np
from scipy.ndimage import distance_transform_edt
from xarray import DataArray, DataTree

from sidus.shared._constants.dataconst import DEFCONST, ColorShapes, SpatialCONST
from sidus.utils._images import _ostu_threshold, get_image_polarity, imsize_filter, rgb_to_gray


class ImageMask:
    """Mask an image after detecting it's polarity."""

    def __init__(self, *, ostu_fall_back: bool = False) -> None:
        self.ostu_fall_back = ostu_fall_back

    @staticmethod
    def _get_image_to_mask_from_xarray(
        image: DataArray | DataTree, scale: str | None = None
    ) -> DataArray:
        """Get the image to mask on."""
        if not isinstance(image, DataTree):
            return image
        if scale is not None:
            return image[scale].image
        scales = image.groups[1:]
        scale = [
            s
            for s in scales
            if max(image[s][SpatialCONST.Y].shape + image[s][SpatialCONST.X].shape)
            < DEFCONST.SMALL_IMAGE_SIZE
        ]
        scale = scale[-1] if not scale else scale[0]
        return image[scale].image

    def get_image_to_mask(
        self,
        image: np.ndarray | DataArray | DataTree,
        scale: str | None = None,
        channel: int | None = None,
    ) -> np.ndarray:
        """Get the image to mask from user input. Select the scale and channel if needed.

        The image can be a datatree, dataarray, or numpy. For the first two assume
        SpatialData convention. 2 dim or RGB shape then leave as is otherwise index
        with channel. For numpy do the same for convention (could be RGBA but can't know
        and it's ignored later anyway to just drop support here. A integer to channel
        always indexs, ``None`` makes the distinction.
        """
        if isinstance(image, DataTree | DataArray):
            image_to_mask = self._get_image_to_mask_from_xarray(image, scale)
            if channel is not None or image_to_mask.ndim > ColorShapes.RGB:
                channel = 0 if channel is None else channel
                return image_to_mask.isel(c=channel).values
            return image_to_mask.values
        #
        if channel is not None or image.ndim > ColorShapes.RGBA:
            channel = 0 if channel is None else channel
            return image[channel]
        return image

    def _ostu_fall_back(self, img_gray: np.ndarray, image_polarity: str) -> np.ndarray:
        if self.ostu_fall_back:
            return _ostu_threshold(img_gray, image_polarity)
        return np.zeros_like(img_gray, dtype=np.uint8)

    def mask_image(
        self, image_gray: np.ndarray, threshold: float | str, image_polarity: str
    ) -> np.ndarray:
        """Get the image mask from an image and input parameters."""
        if isinstance(threshold, str) and threshold.lower() == "otsu":
            return _ostu_threshold(image_gray, image_polarity)
        if image_polarity == "bright":
            if image_gray.min() >= threshold:
                return self._ostu_fall_back(image_gray, image_polarity)
            return image_gray < threshold
        if image_gray.max() <= threshold:
            return self._ostu_fall_back(image_gray, image_polarity)
        return image_gray > threshold

    def apply_post_processing(
        self, mask: np.ndarray, kernel_size: int, size_filter: int, expansion: int
    ) -> np.ndarray:
        """Apply morphological post processing in the image."""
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


def get_image_mask(
    image_like: np.ndarray | DataTree | DataArray,
    threshold: float | str = "otsu",
    kernel_size: int = 10,
    size_filter: int = 50,
    image_polarity: str | None = None,
    expansion: int = 1,
    scale: str | None = None,
    channel: int | None = None,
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
    polarity detection ("closer to 0 or 255" above). Values of [0, 1] are
    unsafe.

    Args:
        image_like: The input image.
        threshold: The threshold value for binarization.
        kernel_size: The size of the structuring element for morphological
            closing.
        size_filter: The minimum size of objects to keep in the mask. If None
            or 0, no size filtering is applied.
        image_polarity: The polarity of the image, either 'bright' or 'dark'.
            If None, will be automatically determined based on the image
            histogram.
        expansion: The amount to expand the mask by.
        scale: Scale from the data tree to use. If not given then it's
            read off of the largest shape smaller than 4000 pixels.
        channel: The axis to use from a multi-channel image.
        ostu_fall_back: If True, will apply Otsu's thresholding if the
            provided threshold is not effective (e.g. all pixels are above or
            below the threshold).

    Returns:
        A binary mask, with 0s for background and 1s for foreground.
    """
    mask_transfomer = ImageMask(ostu_fall_back=ostu_fall_back)
    image_to_mask = mask_transfomer.get_image_to_mask(image_like, scale, channel)
    img_gray = rgb_to_gray(image_to_mask).astype(np.uint8)
    image_polarity = get_image_polarity(img_gray, image_polarity=image_polarity)
    mask = mask_transfomer.mask_image(img_gray, threshold, image_polarity)
    return mask_transfomer.apply_post_processing(mask, kernel_size, size_filter, expansion)


def _get_image_mask_xarray(
    image: DataTree | DataArray,
    scale: str | None = None,
    channel: int = 0,
    *,
    mask: np.ndarray | bool | None = None,
    **kwargs,
) -> np.ndarray | None:
    """Get binary mask from xarray DataTree image structure."""
    if mask is False:
        return None
    if mask is not None and not isinstance(mask, bool):
        return mask
    #
    image_to_mask = ImageMask().get_image_to_mask(image, scale, channel)
    #
    if mask is None and max(image_to_mask.shape) > DEFCONST.SMALL_IMAGE_SIZE:
        return None
    #
    return get_image_mask(image_to_mask, **kwargs)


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
        self.shape = self._parse_image_shape(image)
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
            f"Unknown image weighting method '{method}'. "
            "Supported methods are 'raised-cosine' and 'distance'."
        )
        raise ValueError(msg)

    @staticmethod
    def _parse_image_shape(image: np.ndarray | da.Array | tuple | list) -> tuple[int, int]:
        """Parse image shape from input to allow either image array or (H,W)."""
        if isinstance(image, (list, tuple)) and len(image) == SpatialCONST.LABEL_NDIMS_2D:
            return tuple(image)
        return image.shape[:2]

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
