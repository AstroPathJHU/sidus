"""
Image processing utilities.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
import zarr

from ..logging import sidus_logger
from ._utils import _as_2d
from .spatial import _parse_rescale_factors


def _parse_image_shape(image):
    """
    Parse image shape from input to allow either image array or (H,W).
    """
    if isinstance(image, (list, tuple)) and len(image) == 2:
        return tuple(image)
    return image.shape[:2]


def _parse_image_tile(image_tile, tile):
    """
    Parse image tile from input to allow either array or zarr.

    Args:
        image_tile: The input image tile, which can be a numpy array,
            a zarr array, a zarr group, or a tuple specifying the zarr
            file and path.
        tile: A Tile object that provides the slicing information.
    """
    if isinstance(image_tile, tuple):
        image_tile = zarr.open(image_tile[0], path=image_tile[1], mode="r")
    if isinstance(image_tile, zarr.hierarchy.Group):
        image_tile = image_tile["image"]
    if isinstance(image_tile, zarr.Array):
        image_tile = image_tile[tile.get_slice(extended=0)]
    return image_tile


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


def get_image_mask(image_like, threshold=0.5, kernel_size=10):
    """
    Create a binary mask from an image by thresholding & morphological closing.

    Args:
        image_like: The input image.
        threshold: The threshold value for binarization.
        kernel_size: The size of the structuring element for morphological
            closing.

    Returns:
        A binary mask.
    """
    if image_like.max() <= threshold:
        return np.zeros_like(image_like, dtype=np.uint8)
    #
    mask = image_like > threshold
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)


def rescale_image(image, input_scale, output_scale, is_mask=True):
    """
    Scale an image to a desired output scale.

    Args:
        image: A 2D numpy array representing the low-resolution image.
        input_scale: The scale of the input image.
        output_scale: The desired scale of the output image.
        is_mask: A boolean indicating if the image is a mask (binary values)
            or a regular image. Default is True.
    """
    sy, sx = _parse_rescale_factors(input_scale, output_scale)
    #
    new_w = int(round(image.shape[1] * sx))
    new_h = int(round(image.shape[0] * sy))
    #
    if is_mask:
        interp = cv2.INTER_NEAREST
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
            t = np.linspace(0, np.pi, left_w, dtype=np.float32)
            w[:left_w] = 0.5 * (1 - np.cos(t))
        if right_w > 0:
            t = np.linspace(0, np.pi, right_w, dtype=np.float32)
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


def compute_coverage(s, starts, stops) -> np.ndarray:
    """
    Compute coverage in [0,1] for given ranges with integral image.
    """
    sy = starts[..., 0]
    sx = starts[..., 1]
    ty = stops[..., 0]
    tx = stops[..., 1]
    #
    area = (ty - sy) * (tx - sx)
    covered = rect_sum(s, sy, sx, ty, tx)
    coverage = np.divide(
        covered.astype(np.float64),
        area,
        out=np.zeros_like(area, dtype=np.float64),
        where=area > 0,
    ).astype(np.float32)
    return coverage


def _parse_region(region):
    """
    Parse region specification into (origin_yx, shape_yx).

    Accepts:
      - int or length-1: N -> origin=(0,0), shape=(N,N)
      - length-2: (H,W) -> origin=(0,0), shape=(H,W)
      - length-4: (y0,x0,y1,x1) -> origin=(y0,x0), shape=(y1-y0, x1-x0)

    Returns:
        (origin_yx, shape_yx) as int arrays of length 2.
    """
    arr = np.asarray(region)
    if arr.ndim == 0 or arr.size == 1:
        v = int(arr.flat[0])
        if v < 0:
            raise ValueError("Shape must be non-negative.")
        return np.array([0, 0], dtype=int), np.array([v, v], dtype=int)

    if arr.ndim == 1 and arr.size == 2:
        h, w = int(arr[0]), int(arr[1])
        if h < 0 or w < 0:
            raise ValueError("Shape must be non-negative.")
        return np.array([0, 0], dtype=int), np.array([h, w], dtype=int)

    if arr.ndim == 2:
        arr = mask_bbox(arr)
        if arr is None:
            raise ValueError("No foreground found in the mask.")
        arr = np.array(arr)

    if arr.ndim == 1 and arr.size == 4:
        y0, x0, y1, x1 = map(int, arr)
        if y1 < y0 or x1 < x0:
            raise ValueError("BBox must satisfy y1>=y0 and x1>=x0.")
        return np.array([y0, x0], dtype=int), np.array(
            [y1 - y0, x1 - x0], dtype=int
        )

    raise ValueError(
        "shape must be int, (H,W), or (y_start,x_start,y_stop,x_stop)."
    )


@dataclass(init=False)
class Tile:
    """
    Class to represent a single tile in an overlap grid.
    """

    def __init__(
        self,
        iy,
        ix,
        overlap_coordinates,
        core_ranges=None,
        overlap_coverage=0,
        core_coverage=0,
        keep=True,
    ):
        self.iy = iy
        self.ix = ix
        #
        self.y0, self.y1, self.x0, self.x1 = _parse_bounds(overlap_coordinates)
        # core_range
        if core_ranges is not None:
            self.cy0, self.cy1, self.cx0, self.cx1 = _parse_bounds(core_ranges)
        else:
            self.cy0, self.cy1, self.cx0, self.cx1 = 0, self.h, 0, self.w
        #
        self.overlap_coverage = overlap_coverage
        self.core_coverage = core_coverage
        #
        self.keep = keep

    @property
    def h(self):
        """full tile height"""
        return self.y1 - self.y0

    @property
    def w(self):
        """full tile width"""
        return self.x1 - self.x0

    @property
    def shape(self):
        """full tile shape (h,w)"""
        return (self.h, self.w)

    @property
    def origin(self):
        """top-left corner of full tile in full image coordinates"""
        return np.array([self.y0, self.x0])

    @property
    def win(self):
        """full tile within full image coordinates"""
        return (self.y0, self.y1, self.x0, self.x1)

    @property
    def overlap(self):
        """the top, bottom, left, right overlap sizes"""
        return (self.cy0, self.h - self.cy1, self.cx0, self.w - self.cx1)

    @property
    def core_shape(self):
        """core region shape"""
        return (self.cy1 - self.cy0, self.cx1 - self.cx0)

    @property
    def core(self):
        """core region within tile coordinates"""
        return (self.cy0, self.cy1, self.cx0, self.cx1)

    @property
    def core_win_origin(self):
        """top-left corner of core region in full image coordinates"""
        return np.array([self.y0 + self.cy0, self.x0 + self.cx0])

    @property
    def core_win(self):
        """core region in full image coordinates"""
        y0c, x0c = self.y0 + self.cy0, self.x0 + self.cx0
        y1c, x1c = self.y0 + self.cy1, self.x0 + self.cx1
        #
        return (y0c, y1c, x0c, x1c)

    def __repr__(self):
        return (
            f"Tile(iy={self.iy}, ix={self.ix}, win={self.win}, "
            f"core={self.core}, keep={self.keep})"
        )

    def __str__(self):
        o = "Tile with:"
        o += f"\n iy, ix: {self.iy}, {self.ix}"
        o += f"\n win: {self.win} (h,w): {self.h, self.w}"
        o += f"\n core: {self.core} (h,w): {self.core_shape}"
        o += f"\n core_win: {self.core_win}"
        o += f"\n keep: {self.keep}"
        return o

    def get_slice(self, win="win", extended=None):
        """
        Get slice for the specified window.

        Args:
            win: which window to get, one of 'core_win', 'core', 'win', or
                'overlap_coordinates'.
            extended: if True and the image is 3D, return a 3D slice.

        Returns:
            A numpy slice object for the specified window.
        """
        s = getattr(self, win)
        if extended and isinstance(extended, bool):
            return np.s_[s[0] : s[1], s[2] : s[3], :]
        if isinstance(extended, int):
            return np.s_[s[0] : s[1], s[2] : s[3], extended]
        return np.s_[s[0] : s[1], s[2] : s[3]]

    def sampled_points(self, step_px=128, window="core_win"):
        """
        Choose sampling points in the core window of a tile.

        Args:
            step_px: approximate step size in pixels
            window: which window to sample in, one of 'core_win', 'core',
                or 'win'.

        Returns:
            ii, jj: 1D arrays of pixel indices (row, col) within the core window
        """
        y0c, y1c, x0c, x1c = getattr(self, window)
        ii = np.arange(y0c, y1c, max(1, step_px), dtype=int)
        jj = np.arange(x0c, x1c, max(1, step_px), dtype=int)
        #
        if ii.size == 0 or jj.size == 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        #
        ii, jj = np.meshgrid(ii, jj, indexing="ij")
        #
        return ii.ravel(), jj.ravel()


class Overlap2DMesh:
    """
    Class to handle overlap grid computations.

    Args:
        shape: (H, W)
        mask: optional 2D boolean mask to evaluate coverage. If provided,
            only tiles with sufficient coverage are kept.
        blocksize: (by, bx) in pixels (per-block core size)
        overlap: (oy, ox) in pixels OR fraction (0..1) of blocksize
        coverage_on: 'core' or 'overlap' to evaluate min_coverage
        min_coverage: minimum coverage in [0,1] to keep a tile
    """

    def __init__(
        self,
        shape,
        mask=None,
        blocksize=None,
        overlap=0.2,
        coverage_on: str = "overlap",
        min_coverage=0.2,
    ):
        #
        sidus_logger.debug("building Overlap2DMesh")
        if shape == "on_mask" and mask is not None:
            shape = mask_bbox(mask)
        self._origin, self._shape = _parse_region(shape)
        sidus_logger.debug(
            "  full image region: %s, %s", self._origin, self._shape
        )
        #
        if blocksize is None:
            blocksize = np.minimum(1024, self._shape)
        self._blocksize = _as_2d(blocksize).astype(int)
        #
        self._overlap = self._overlap_to_pixels(overlap)
        self._get_tile_indices()
        sidus_logger.debug(
            "  grid: %s x %s blocks of size %s with overlap %s",
            self.ny,
            self.nx,
            self._blocksize,
            self._overlap,
        )
        self._define_grid_bounds()
        sidus_logger.debug(
            "  core starts: %s, core stops: %s",
            self._core_starts.shape,
            self._core_stops.shape,
        )
        #
        mask = self._check_mask(mask)
        sidus_logger.debug("  mask: %s", None if mask is None else mask.shape)
        #
        coverage_overlap, coverage_core = self._compute_coverages(mask)
        sidus_logger.debug(
            "  coverage (overlap/core): %s / %s",
            coverage_overlap.shape,
            coverage_core.shape,
        )
        keep = self._get_keep_idx(
            coverage_on, min_coverage, coverage_core, coverage_overlap
        )
        self.tiles: np.ndarray[Tile] = self.build_tiles(
            keep, coverage_core, coverage_overlap
        )
        sidus_logger.debug("  tiles: %s", self.tiles.shape)
        sidus_logger.debug("  kept: %s", self.keep_idx.shape[0])

    def _overlap_to_pixels(self, overlap) -> np.ndarray:
        """
        Allow overlap as pixels or fraction (0..1).
        """
        overlap = np.asarray(overlap, dtype=float)
        if overlap.ndim == 0 or overlap.size == 1:
            overlap = np.repeat(overlap, 2)
        if np.all((overlap >= 0) & (overlap <= 1)):
            return np.rint(self._blocksize * overlap).astype(int)
        return overlap.astype(int)

    def _get_tile_indices(self):
        self.ny, self.nx = np.ceil(self._shape / self._blocksize).astype(int)
        self.ntiles = self.ny * self.nx

    def _define_grid_bounds(self) -> tuple:
        """
        2D per-block [start, stop) with halo overlap.
        """
        # grid of block indices -> (ny, nx, 2)
        iy, ix = np.indices((self.ny, self.nx), dtype=int)
        idx = np.stack([iy, ix], axis=-1)
        self._core_starts = idx * self._blocksize  # (ny, nx, 2)
        self._core_stops = np.minimum(
            self._core_starts + self._blocksize, self._shape
        )
        #
        self._local_starts = np.maximum(0, self._core_starts - self._overlap)
        self._local_stops = np.minimum(
            self._shape, self._core_stops + self._overlap
        )

    def _check_mask(self, mask):
        #
        if mask is None:
            return None
        #
        mask = np.asarray(mask)
        #
        y0, x0 = self._origin
        y1, x1 = self._origin + self._shape
        #
        if np.all(mask.shape == self._shape):
            return mask.astype(np.uint8, copy=False)
        if mask.ndim == 2 and y1 < mask.shape[0] and x1 < mask.shape[1]:
            return mask[y0:y1, x0:x1].astype(np.uint8, copy=False)
        raise ValueError(
            "Mask must be (H,W) for ROI, or cover "
            "the bbox region in a global mask."
        )

    def _compute_coverages(self, mask: np.ndarray) -> None:
        """
        Compute coverage in [0,1] for overlap & core tiles with integral image.
        """
        if mask is None:
            cov = np.ones((self.ny, self.nx), dtype=np.float32)
            return cov, cov
        #
        sidus_logger.debug("  computing coverages - integral image")
        s = cv2.integral(mask)
        #
        sidus_logger.debug("  computing coverages - overlap")
        coverage_overlap = compute_coverage(
            s, self._local_starts, self._local_stops
        )
        #
        sidus_logger.debug("  computing coverages - core")
        coverage_core = compute_coverage(s, self._core_starts, self._core_stops)
        #
        return coverage_overlap, coverage_core

    def _get_keep_idx(
        self,
        coverage_on: str,
        min_coverage: float,
        coverage_core,
        coverage_overlap,
    ) -> None:
        """
        Evaluate mask coverage if mask is provided.
        """
        cov = coverage_core if coverage_on == "core" else coverage_overlap
        #
        if min_coverage == 0:
            keep = cov > float(min_coverage)
        else:
            keep = cov >= float(min_coverage)
        #
        self.keep_idx = np.argwhere(keep)
        #
        return keep

    def build_tiles(self, keep, coverage_core, coverage_overlap):
        """
        Build list of Tile objects for all tiles in the grid.
        """
        if np.all(self._overlap == 0):
            core_range_starts = np.zeros_like(self._core_starts)
            core_range_stops = self._core_stops - self._core_starts
        else:
            core_range_starts = self._core_starts - self._local_starts
            core_range_stops = self._core_stops - self._local_starts
        #
        core_ranges = np.stack((core_range_starts, core_range_stops), axis=2)
        #
        abs_starts = self._local_starts + self._origin
        abs_stops = self._local_stops + self._origin
        #
        overlap_coordinates = np.stack((abs_starts, abs_stops), axis=2)
        #
        tiles = []
        #
        for iy in range(self.ny):
            tile_row = []
            for ix in range(self.nx):
                #
                tile_row.append(
                    Tile(
                        iy,
                        ix,
                        overlap_coordinates[iy, ix],
                        core_ranges[iy, ix],
                        coverage_overlap[iy, ix],
                        coverage_core[iy, ix],
                        keep[iy, ix],
                    )
                )
            tiles.append(np.array(tile_row))
        #
        return np.stack(tiles)

    def get_tile_property(self, prop):
        """
        Get a specific property of all tiles as a 2D array.

        Args:
            prop: The property name to retrieve from each Tile object.

        Returns:
            A 2D array containing the requested property values for all tiles.
        """
        return np.array(
            [[getattr(tile, prop) for tile in row] for row in self.tiles]
        )
