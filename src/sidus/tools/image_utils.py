"""
Image processing utilities.
"""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from sidus.tools._utils import _as_2d


def _parse_rescale_factors(input_scale, output_scale):
    """
    Parse input and output scales to compute scale factors.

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
    scale_factor = input_scale / output_scale
    return scale_factor


def scale_coordinates(coords, input_scale, output_scale):
    """
    Scale coordinates from input scale to output scale.

    Args:
        coords: A numpy array of shape (N, 2) representing the coordinates to
            be scaled.
        input_scale: The scale of the input coordinates.
        output_scale: The desired scale of the output coordinates.

    Returns:
        A numpy array of shape (N, 2) representing the scaled coordinates.
    """
    scale_factor = _parse_rescale_factors(input_scale, output_scale)
    #
    coords = np.asarray(coords, dtype=np.float32)
    return (coords * scale_factor).astype(coords.dtype)


def scale_bbox(bbox, input_scale, output_scale):
    """
    Scale bounding box from input scale to output scale.

    Args:
        bbox: A tuple (y0, x0, y1, x1) representing the bounding box to be
            scaled.
        input_scale: The scale of the input bounding box.
        output_scale: The desired scale of the output bounding box.

    Returns:
        A tuple (y0, x0, y1, x1) representing the scaled bounding box.
    """
    #
    min_yx = scale_coordinates(bbox[:2], input_scale, output_scale)
    max_yx = scale_coordinates(bbox[2:], input_scale, output_scale)
    #
    return (*min_yx, *max_yx)


def _parse_image_shape(image):
    """
    Parse image shape from input to allow either image array or (H,W).
    """
    if isinstance(image, (list, tuple)) and len(image) == 2:
        return tuple(image)
    return image.shape[:2]


def _parse_bounds(bounds):
    """
    Sometimes bounds are given as (y0, x0, y1, x1) or
    ((y0, x0), (y1, x1)). return as y0, y1, x0, x1
    """
    bounds = np.asarray(bounds)
    if bounds.ndim == 2:
        (y0, x0), (y1, x1) = bounds
    else:
        y0, y1, x0, x1 = bounds
    return y0, y1, x0, x1


def _slices_from_bbox(bbox, extended=False):
    """
    Get numpy slices from bounding box.
    """
    #
    y0, y1, x0, x1 = _parse_bounds(bbox)
    #
    if extended:
        return np.s_[y0:y1, x0:x1, :]
    return np.s_[y0:y1, x0:x1]


def mask_bbox(mask: np.ndarray):
    """
    Compute the bounding box of the non-zero region in a 2D boolean mask.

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


def get_channel_axis(image):
    """
    Determine the channel axis of an image array.

    Args:
        image: A numpy array representing the image.
    """
    axis_sizes = image.shape
    # for rgb images, channel axis is usually the one with size 3 or 4
    channel_candidates = [i for i, s in enumerate(axis_sizes) if s <= 4]
    # return the minimum axis if no candidates found
    if len(channel_candidates) == 0:
        return np.argmin(axis_sizes)
    # if only one candidate, return it
    if len(channel_candidates) == 1:
        return channel_candidates[0]
    # fallback: typically happens when x and y are small
    return 0


def rgb_to_gray(image):
    """
    Convert an RGB or RGBA image to grayscale.

    Args:
        image: A numpy array representing the RGB or RGBA image.
    """
    if image.ndim < 3:
        return image
    channel_axis = get_channel_axis(image)
    if image.shape[channel_axis] == 3:
        # RGB to grayscale conversion
        weights = np.array([0.2989, 0.5870, 0.1140])
    elif image.shape[channel_axis] == 4:
        # RGBA to grayscale conversion (ignore alpha channel)
        weights = np.array([0.2989, 0.5870, 0.1140, 0.0])
    else:
        raise ValueError(
            "Unsupported number of channels for RGB to grayscale conversion."
        )
    # Move channel axis to the last position
    image = np.moveaxis(image, channel_axis, -1)
    return np.tensordot(image, weights, axes=([-1], [0]))


def _get_image_polarity(
    img,
    tol=50,
    min_bkg_fraction=0.2,
    max_pixels=1_000_000_000,
    rng=None,
    image_polarity=None,
):
    """
    Classify an image as bright (white background) or dark (black background)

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

    """
    if image_polarity is not None:
        if image_polarity not in ("bright", "dark"):
            raise ValueError(
                "image_polarity must be either 'bright' or 'dark'."
            )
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
        print("sampled")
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
        raise ValueError(
            "Image background is ambiguous; cannot classify as bright or dark."
        )
    if near_white > near_black:
        return "bright"
    return "dark"


def imsize_filter(im, size=500):
    """
    perform a size filter on an image
    https://www.geeksforgeeks.org/python-opencv-connected-component-labeling-and-analysis/

    Args:
        im: the image
        size: the minimum size of objects allowed
    """
    output = np.zeros(im.shape, "uint8")
    #
    total_labels, label_id, values, _ = cv2.connectedComponentsWithStats(
        im.astype(np.uint8), connectivity=4
    )
    #
    if total_labels is None:
        return output
    #
    for i in range(1, total_labels):
        area = values[i, cv2.CC_STAT_AREA]
        if area >= size:
            output[label_id == i] = 1
    #
    return output


def _ostu_threshold(image, image_polarity):
    """
    Compute Otsu's threshold for an image based on its polarity.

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
    image_like,
    threshold="otsu",
    kernel_size=10,
    size_filter=50,
    ostu_fall_back=False,
    image_polarity=None,
    expansion=1,
):
    """
    Create a binary mask from an image.

    Starts by converting the image to gray scale (if its not already),
    Next apply a threshold, either using 'ostu' method or using an input
    threshold value. Will try to detect the image polarity based on pct of
    values closer to 0 or 255. Finally, applies morphological closing with a
    square kernel of specified size to fill small holes in the mask. If
    size_filter is provided, will also filter out small objects in the mask,
    first eroding before filtering and dilating back after filtering to
    preserve object shapes.

    Args:
        image_like: The input image.
        threshold: The threshold value for binarization.
        kernel_size: The size of the structuring element for morphological
            closing.

    Returns:
        A binary mask, with 0s for background and 1s for foreground.
    """
    img_gray = rgb_to_gray(image_like).astype(np.uint8)
    #
    image_polarity = _get_image_polarity(
        img_gray, image_polarity=image_polarity
    )

    #
    def _ostu_fall_back(img_gray, image_polarity):
        if ostu_fall_back:
            return _ostu_threshold(img_gray, image_polarity)
        if image_polarity == "bright":
            return np.ones_like(image_like, dtype=np.uint8)
        return np.zeros_like(image_like, dtype=np.uint8)

    if isinstance(threshold, str) and threshold.lower() == "otsu":
        mask = _ostu_threshold(img_gray, image_polarity)
    elif image_polarity == "bright":
        if img_gray.min() >= threshold:
            mask = _ostu_fall_back(img_gray, image_polarity)
        else:
            mask = img_gray < threshold
    else:
        if image_like.max() <= threshold:
            mask = _ostu_fall_back(img_gray, image_polarity)
        else:
            mask = image_like > threshold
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


def rescale_image(
    image,
    output_shape=None,
    input_scale=None,
    output_scale=None,
    is_mask=True,
    interp=None,
):
    """
    Scale an image to a desired output scale.

    Args:
        image: A 2D numpy array representing the low-resolution image.
        input_scale: The scale of the input image.
        output_scale: The desired scale of the output image.
        is_mask: A boolean indicating if the image is a mask (binary values)
            or a regular image. Default is True.
    """
    if output_shape is not None:
        new_h, new_w = output_shape
    elif input_scale is not None and output_scale is not None:
        sy, sx = _parse_rescale_factors(input_scale, output_scale)
        #
        new_w = int(round(image.shape[1] * sx))
        new_h = int(round(image.shape[0] * sy))
    else:
        raise ValueError(
            "Either output_shape or both input_scale and output_scale "
            "must be provided."
        )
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
    """
    Class to generate 2D image weights based on specified method.

    Args:
        image: Input image array to determine shape.
        border: Border specification for weight tapering. Can be None, a float
            (fraction of image size), or a list/tuple of two integers.
        method: Method for weight calculation. Currently supports
            'raised-cosine' and 'distance'.
    """

    def __init__(self, image, border=None):
        self.shape = _parse_image_shape(image)
        self.border = self.__parse_border(border)

    def __parse_border(self, border):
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
            if border.size == 2:
                return np.stack([border, border], axis=-1).flatten()
            if border.size != 4:
                raise ValueError(
                    "Border must be None, a number less than or equal to 1,"
                    f"or a list/tuple of two or four elements. Got {border}"
                )
            return border.astype(int)
        #
        raise ValueError(
            "Border must be None, a number less than or equal to 1,"
            f"or a list/tuple of two or four elements. Got {border}"
        )

    def __call__(self, method="raised-cosine"):
        if method == "raised-cosine":
            return self.raised_cosine_weights()
        if method == "distance":
            return self.distance_weights()
        raise ValueError(
            f"Unknown method '{method}'. Supported methods are "
            "'raised-cosine' and 'distance'."
        )

    def _rc_asym_1d(self, n, left_w, right_w):
        w = np.ones(n, np.float32)
        if left_w > 0:
            t = np.linspace(0, np.pi, left_w, dtype=np.float32, endpoint=False)
            w[:left_w] = 0.5 * (1 - np.cos(t))
        if right_w > 0:
            t = np.linspace(0, np.pi, right_w, dtype=np.float32, endpoint=False)
            w[-right_w:] = 0.5 * (1 - np.cos(t))[::-1]
        return w

    def raised_cosine_weights(self):
        """
        2D raised-cosine that is 1.0 in the core and weighted based on input.

        1 at the core tapers to 0 across band corresponding to (ho, wo). If
        ho or wo is None, it defaults to h/2 or w/2 respectively. If ho or wo
        is 0 or negative, no tapering is done in that dimension.
        """
        #
        wy = self._rc_asym_1d(self.shape[0], self.border[0], self.border[1])
        wx = self._rc_asym_1d(self.shape[1], self.border[2], self.border[3])
        #
        return np.outer(wy, wx)

    def distance_weights(self):
        """
        2D distance-based weights that is 1.0 in the core and tapers to 0.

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


def raised_cosine_weights(image, border=None):
    """
    Compute raised cosine weights for a 2D image.

    Args:
        image: Input image array.
        border: Border specification for weight tapering. Can be None, a float
            (fraction of image size), or a list/tuple of two integers.

    Returns:
        2D array of weights.
    """
    return ImageWeights(image, border=border)()


def distance_weights(image, border=None):
    """
    Compute distance-based weights for a 2D image.

    Args:
        image: Input image array.
        border: Border specification for weight tapering. Can be None, a float
            (fraction of image size), or a list/tuple of two integers.

    Returns:
        2D array of weights.
    """
    return ImageWeights(image, border=border)("distance")


def rect_sum(s, y0, x0, y1, x1):
    """
    Rectangle sum via integral image S over [y0:y1, x0:x1), vectorized.
    y/x arrays are broadcastable to a common shape.
    """
    return s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0]


def compute_coverage(s, sy, sx, ty, tx) -> np.ndarray:
    """
    Compute coverage in [0,1] for given ranges with integral image.
    """
    #
    area = (ty - sy) * (tx - sx)
    covered = rect_sum(s, sy, sx, ty, tx)
    return np.divide(
        covered.astype(np.float64),
        area,
        out=np.zeros_like(area, dtype=np.float64),
        where=area > 0,
    ).astype(np.float32)
