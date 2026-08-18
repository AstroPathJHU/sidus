"""Utilities for parsing and applying transformations."""

from dataclasses import dataclass
from typing import Self

import cv2
import dask.array as da
import numpy as np

from sidus.shared._constants import SpatialCONST
from sidus.utils._images import compute_coverage
from sidus.utils._utils import _as_2d


@dataclass(init=False)
class Tile:
    """Class to represent a single tile in an overlap grid."""

    def __init__(
        self,
        iy: int,
        ix: int,
        core_bounds: tuple[int, int, int, int],
        overlap_bounds: tuple[int, int, int, int] | None = None,
        core_coverage: float = 0,
        *,
        keep: bool = True,
    ) -> None:
        self.iy = iy
        self.ix = ix
        self.cy0, self.cy1, self.cx0, self.cx1 = self._parse_bounds(core_bounds)
        if overlap_bounds is None:
            overlap_bounds = core_bounds
        self.y0, self.y1, self.x0, self.x1 = self._parse_bounds(overlap_bounds)
        #
        self.core_coverage = core_coverage
        #
        self.keep = keep

    @property
    def shape(self) -> np.ndarray:
        """Full tile shape (h,w)."""
        return np.array((self.y1 - self.y0, self.x1 - self.x0))

    @property
    def origin(self) -> np.ndarray:
        """top-left corner of full tile in full image coordinates."""
        return np.array([self.y0, self.x0])

    @property
    def win(self) -> np.ndarray:
        """Full tile within full image coordinates."""
        return np.array((self.y0, self.y1, self.x0, self.x1))

    @property
    def overlap(self) -> np.ndarray:
        """The top, bottom, left, right overlap sizes."""
        cy0, cy1, cx0, cx1 = self.core
        h, w = self.shape
        #
        return np.array((cy0, h - cy1, cx0, w - cx1))

    @property
    def core_shape(self) -> np.ndarray:
        """Core region shape."""
        return np.array((self.cy1 - self.cy0, self.cx1 - self.cx0))

    @property
    def core_origin(self) -> np.ndarray:
        """top-left corner of core region in full image coordinates."""
        return np.array([self.cy0, self.cx0])

    @property
    def core_win(self) -> np.ndarray:
        """Core region in full image coordinates."""
        return np.array((self.cy0, self.cy1, self.cx0, self.cx1))

    @property
    def core(self) -> np.ndarray:
        """Core region within tile coordinates."""
        cy = np.array([self.cy0, self.cy1]) - self.y0
        cx = np.array([self.cx0, self.cx1]) - self.x0
        #
        return np.array((cy[0], cy[1], cx[0], cx[1]))

    def __repr__(self) -> str:
        o = "Tile(\n"
        o += f"  iy={self.iy},\n"
        o += f"  ix={self.ix},\n"
        o += f"  core_ranges={self.core_win},\n"
        o += f"  overlap={self.win},\n"
        o += f"  core_coverage={self.core_coverage},\n"
        o += f"  keep={self.keep}\n"
        o += ")"
        return o

    def __str__(self) -> str:
        o = "Tile with:"
        o += f"\n iy, ix: {self.iy}, {self.ix}"
        o += f"\n win: {self.win} (h,w): {self.shape}"
        o += f"\n core: {self.core} (h,w): {self.core_shape}"
        o += f"\n core_win: {self.core_win}"
        o += f"\n keep: {self.keep}"
        return o

    @staticmethod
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

    def get_slice(
        self,
        win: str = "win",
        *,
        extended: bool | int | None = None,
        dim_order: str | None = None,
    ) -> np.ndarray:
        """Get slice for the specified window.

        Args:
            win: which window to get, one of 'core_win', 'core', 'win', or
                'overlap_coordinates'.
            extended: if True and the image is 3D, return a 3D slice.
            dim_order: if extended is True, specify the dimension order of
                the image

        Returns:
            A numpy slice object for the specified window.
        """
        #
        s = getattr(self, win)
        #
        if extended and isinstance(extended, bool):
            if dim_order in (None, "cyx"):
                return np.s_[:, s[0] : s[1], s[2] : s[3]]
            return np.s_[s[0] : s[1], s[2] : s[3], :]
        if isinstance(extended, int):
            if dim_order in (None, "cyx"):
                return np.s_[extended, s[0] : s[1], s[2] : s[3]]
            return np.s_[s[0] : s[1], s[2] : s[3], extended]
        return np.s_[s[0] : s[1], s[2] : s[3]]

    def sampled_points(
        self, step_px: int = 128, window: str = "core_win"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Choose sampling points in the core window of a tile.

        Args:
            step_px: approximate step size in pixels
            window: which window to sample in, one of 'core_win', 'core',
                or 'win'.

        Returns:
            1D arrays of px indices (row, col) within the core window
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


class ImageGrid2D:
    """Class to build an overlapping grid, primarily used for dask computations.

    Args:
        shape: Can be passed as an int or (H, W).
        output_chunks: (by, bx) in pixels (per-block core size)
        overlap: (oy, ox) in pixels OR fraction (0..1) of output_chunks
        min_coverage: minimum coverage in [0,1] to keep a tile
    """

    COMPUTED_OVERLAP_MIN_NDIM = 2
    INPUT_ARRAY_NDIM = 3
    INPUT_ARRAY_SHAPE = 4
    INPUT_XY_SHAPE = 2
    INPUT_XXYY_SHAPE = 4
    INPUT_SCALAR_SHAPE = 1
    MASK_SIZE_LIMIT = 10000

    def __init__(
        self,
        shape: int | tuple[int, int],
        output_chunks: np.ndarray | None = None,
        overlap: float = 0.2,
        min_coverage: float = 0.2,
    ) -> None:
        #
        self._input_overlap = None
        self._mask_scale = None
        self._tile_cache = {}
        #
        shape = _as_2d(shape)
        if np.any(shape < 0):
            msg = f"shape must be non-negative. Got {shape}."
            raise ValueError(msg)
        self.shape = shape
        #
        self.min_coverage = min_coverage
        #
        if output_chunks is None:
            output_chunks = np.minimum(1024, self.shape)
        #
        self.cores = output_chunks
        self.overlaps = overlap

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        o = "ImageGrid2D with:\n"
        o += f"  shape: {self.shape}\n"
        o += f"  grid_shape: {self.grid_shape}\n"
        if self._input_overlap.ndim < self.COMPUTED_OVERLAP_MIN_NDIM:
            o += f"  overlap: {self._input_overlap}\n"
        o += f"  min_coverage: {self.min_coverage}\n"
        o += f"  n_tiles: {self.grid_shape[0] * self.grid_shape[1]}\n"
        o += f"  n_kept_tiles: {np.sum(self._keep)}"
        return o

    @classmethod
    def from_mask(
        cls, shape: int | tuple[int, int], mask: np.ndarray, *args, **kwargs
    ) -> Self:
        """Create ImageGrid2D from a binary mask.

        Args:
            shape: Can be passed as an int or (H, W).
            mask: 2D binary mask to evaluate coverage.
            output_chunks: (by, bx) in pixels (per-block core size)
            overlap: (oy, ox) in pixels OR fraction (0..1) of output_chunks
            min_coverage: minimum coverage in [0,1] to keep a tile
            *args: passed to the ImageGrid2D constructor
            **kwargs: passed to the ImageGrid2D constructor
        """
        mesh = cls(shape, *args, **kwargs)
        mesh.coverages = mask
        return mesh

    @classmethod
    def from_cores(
        cls, shape: int | tuple[int, int], cores: np.ndarray, mask: np.ndarray = None, **kwargs
    ) -> Self:
        """Create ImageGrid2D from core definitions.

        Args:
            shape: Can be passed as an int or (H, W).
            cores: The core regions as (h, w, (y0, y1, x0, x1)).
            mask: 2D binary mask to evaluate coverage.
            overlap: (oy, ox) in pixels OR fraction (0..1) of output_chunks
            min_coverage: minimum coverage in [0,1] to keep a tile
            **kwargs: passed to the ImageGrid2D constructor, except for
                output_chunks, which is determined by the cores shape.
        """
        if "output_chunks" in kwargs:
            msg = "output_chunks should not be provided when using from_cores."
            raise ValueError(msg)
        #
        mesh = cls(shape, output_chunks=cores, **kwargs)
        if mask is not None:
            mesh.coverages = mask
        return mesh

    @property
    def grid_shape(self) -> tuple[int, int]:
        """The output chunk shape (by, bx)."""
        return self._cores.shape[:2]

    @property
    def overlaps(self) -> np.ndarray:
        """The overlap sizes in pixels as (h, w, (oy0, oy1, ox0, ox1)).

        Accepted inputs:
        - scalar or length-1 -> broadcast to (h, w, 4)
        - length-2 -> expanded to 4 by repeating each entry twice
        - length-4 -> broadcast to (h, w, 4)
        - (h, w) -> treated as single-channel, expanded to 4
        - (h, w, 1/2/4) -> expanded to 4 if needed

        If the *original* input values are within [0, 1], the result is
        interpreted as fractional overlap and is scaled.
        """
        return self.__overlaps

    @overlaps.setter
    def overlaps(self, overlap: float | np.ndarray) -> None:
        #
        overlap = np.asarray(overlap)
        self._input_overlap = overlap
        self.clear_tile_cache()
        #
        overlap = self._normalize_overlap_corners(overlap)
        overlap = self._normalize_overlap_shape(overlap)
        # interpret as fraction if all values are in [0, 1]
        if np.all((overlap >= 0) & (overlap <= 1)):
            core_h = self._cores[:, :, 1] - self._cores[:, :, 0]
            core_w = self._cores[:, :, 3] - self._cores[:, :, 2]
            overlap[:, :, :2] = (overlap[:, :, :2] * core_h[:, :, None]).astype(int)
            overlap[:, :, 2:] = (overlap[:, :, 2:] * core_w[:, :, None]).astype(int)
        # compute overlap windows
        overlap = self._cores + overlap * [-1, 1, -1, 1]
        # clip to image bounds
        overlap_y = np.clip(overlap[:, :, :2], 0, self.shape[0])
        overlap_x = np.clip(overlap[:, :, 2:], 0, self.shape[1])
        #
        self.__overlaps = np.concatenate([overlap_y, overlap_x], axis=-1)

    @property
    def cores(self) -> np.ndarray:
        """The core regions as (h, w, (y0, y1, x0, x1))."""
        return self._cores

    @cores.setter
    def cores(self, cores: np.ndarray) -> None:
        #
        if isinstance(cores, np.ndarray) and cores.ndim == self.INPUT_ARRAY_NDIM:
            if cores.shape[2] != self.INPUT_ARRAY_SHAPE:
                msg = (
                    "cores must have shape (?, ?, 4) for h, w, "
                    "(y0, y1, x0, x1) "
                    f"for numpy array input. Got shape {cores.shape}."
                )
                raise ValueError(msg)
            cores = np.floor(cores).astype(int)
            self._cores = np.clip(cores, 0, np.repeat(self.shape, 2))
            self._update_overlaps()
            self.coverages = None
            return
        #
        cores = da.core.normalize_chunks(cores, tuple(self.shape))
        #
        block_offsets = [np.cumsum((0, *bds[:-1])) for bds in cores]
        cy0, cx0 = np.meshgrid(block_offsets[0], block_offsets[1], indexing="ij")
        #
        block_stops = (
            np.r_[block_offsets[0][1:], self.shape[0]],
            np.r_[block_offsets[1][1:], self.shape[1]],
        )
        cy1, cx1 = np.meshgrid(block_stops[0], block_stops[1], indexing="ij")
        #
        self._cores = np.stack((cy0, cy1, cx0, cx1), axis=-1)
        self._update_overlaps()
        self.coverages = None

    @property
    def coverages(self) -> np.ndarray:
        """The core coverages as (h, w) in [0, 1]."""
        return self._coverage_core

    @coverages.setter
    def coverages(self, mask: np.ndarray) -> None:
        """Compute core coverages based on input mask.

        Args:
            mask: 2D binary mask to evaluate coverage.
        """
        self.clear_tile_cache()
        #
        if mask is None:
            self._keep = (self.cores[..., 1] > self.cores[..., 0]) & (
                self.cores[..., 3] > self.cores[..., 2]
            )
            self._coverage_core = self._keep.astype(float)
            self.keep_idx = np.argwhere(self._keep)
        else:
            mask = self._check_mask(mask)
            self._compute_coverages(mask)
            self._get_keep_idx()

    def _normalize_overlap_corners(self, overlap: np.ndarray) -> None:
        """Modify `overlap` to have shape (?, ?, 4)."""
        if overlap.ndim == 0 or (overlap.ndim == 1 and overlap.size == 1):
            overlap = np.repeat(overlap, 4)
        if overlap.ndim == 1:
            if overlap.size == self.INPUT_ARRAY_NDIM:
                return np.repeat(overlap, 2).reshape(1, 1, 4)
            if overlap.size == self.INPUT_ARRAY_SHAPE:
                return overlap.reshape(1, 1, 4)
            msg = f"1D overlap must have length 1, 2, or 4 (got {overlap.size})."
            raise ValueError(msg)
        if overlap.ndim in (2, 3):
            if overlap.shape[:2] != self.grid_shape:
                msg = (
                    "2D or 3D overlap must have shape (h, w)=("
                    f"{self.grid_shape}, ...), got {overlap.shape}."
                )
                raise ValueError(msg)
            if overlap.ndim == self.COMPUTED_OVERLAP_MIN_NDIM:
                return overlap[:, :, None]
            return overlap
        msg = f"overlap must be scalar, 1D, 2D, or 3D (got ndim={overlap.ndim})."

        raise ValueError(msg)

    def _normalize_overlap_shape(self, overlap: np.ndarray) -> np.ndarray:
        overlap_shape = (*self.grid_shape, 4)
        if overlap.shape[2] == self.INPUT_SCALAR_SHAPE:
            return np.broadcast_to(overlap, overlap_shape).copy()
        if overlap.shape[2] == self.INPUT_XY_SHAPE:
            return np.repeat(overlap, 2, axis=2)  # (h,w,2)->(h,w,4) as [a,b]->[a,a,b,b]
        if overlap.shape[2] == self.INPUT_ARRAY_SHAPE:
            return np.broadcast_to(overlap, overlap_shape).copy()
        msg = (
            f"overlap must have shape (h, w, 1/2/4) or be broadcastable to "
            f"(h, w, 4) (got {overlap.shape})."
        )
        raise ValueError(msg)

    def _update_overlaps(self) -> None:
        """Update overlaps based on input specification."""
        if self._input_overlap is None:
            return
        #
        if self._input_overlap.ndim == self.INPUT_ARRAY_NDIM:
            self._input_overlap = 0
        self.overlaps = self._input_overlap

    def _check_mask(self, mask: np.ndarray | None) -> np.ndarray | None:
        #
        if mask is None:
            return None
        #
        mask = np.asarray(mask)
        #
        if mask.ndim == 1 and mask.size == self.INPUT_XXYY_SHAPE:
            mask = mask.astype(int)
            if mask[2] < mask[0] or mask[3] < mask[1]:
                msg = f"Invalid bbox: {mask}. Must satisfy y1>=y0 and x1>=x0."
                raise ValueError(msg)
            # mask for the bbox region, if large, make a downscaled version
            if np.any(self.shape > self.MASK_SIZE_LIMIT):
                self._mask_scale = 1 / 32
                mask = mask * self._mask_scale
                downscaled_shape = self.shape * self._mask_scale
                bbox_mask = np.zeros(downscaled_shape, dtype=np.uint8)
            else:
                bbox_mask = np.zeros(self.shape, dtype=np.uint8)
            #
            bbox_mask[mask[0] : mask[2], mask[1] : mask[3]] = 1
            return bbox_mask
        #
        if mask.ndim != self.INPUT_XY_SHAPE:
            msg = f"Mask must be 2D. Got shape {mask.shape}."
            raise ValueError(msg)
        #
        if np.all(mask.shape == self.shape):
            return mask.astype(np.uint8, copy=False)
        if np.all(self.shape > mask.shape):
            self._mask_scale = np.array(mask.shape) / self.shape
            if np.all(mask.shape == (self.shape * self._mask_scale).astype(int)):
                return mask.astype(np.uint8, copy=False)
        #
        msg = (
            "Failed to parse the input mask. Mask must be (H,W) for ROI, "
            "cover the bbox region in a global mask, or be a downscaled "
            "version of the image."
        )
        raise ValueError(msg)

    def _compute_coverages(self, mask: np.ndarray) -> None:
        """Compute coverage in [0,1] for overlap & core tiles with integral."""
        #
        s = cv2.integral(mask)
        #
        ys, xs = self._cores[..., :2], self._cores[..., 2:]
        #
        if self._mask_scale is not None:
            ys = np.rint(ys * self._mask_scale[0]).astype(int)
            xs = np.rint(xs * self._mask_scale[1]).astype(int)
        #
        sy, ty = ys[..., 0], ys[..., 1]
        sx, tx = xs[..., 0], xs[..., 1]
        #
        self._coverage_core = compute_coverage(s, sy, sx, ty, tx)

    def _get_keep_idx(self) -> None:
        """Evaluate mask coverage if mask is provided."""
        #
        if self.min_coverage == 0:
            keep = self._coverage_core > float(self.min_coverage)
        else:
            keep = self._coverage_core >= float(self.min_coverage)
        #
        self.keep_idx = np.argwhere(keep)
        #
        self._keep = keep

    def _create_tile_cache_key(self, iy: int, ix: int) -> None:
        """Create a unique cache key for a tile based on its indices."""
        key = (iy, ix)
        #
        if iy < 0 or iy >= self.grid_shape[0] or ix < 0 or ix >= self.grid_shape[1]:
            msg = f"index ({iy}, {ix}) out of range. Tile shape: {self.grid_shape}"
            raise IndexError(msg)
        #
        self._tile_cache[key] = Tile(
            iy=iy,
            ix=ix,
            core_bounds=self._cores[iy, ix],
            overlap_bounds=self.overlaps[iy, ix],
            core_coverage=self._coverage_core[iy, ix],
            keep=self._keep[iy, ix],
        )

    def tile(self, iy: int, ix: int) -> Tile:
        """Get Tile object for specified tile indices.

        Args:
            iy: Tile index in the y-direction.
            ix: Tile index in the x-direction.

        Returns:
            A Tile object corresponding to the specified indices.
        """
        key = (iy, ix)
        if key not in self._tile_cache:
            self._create_tile_cache_key(iy, ix)
        return self._tile_cache[key]

    def get_tile_property(self, prop: str) -> np.ndarray:
        """Get a specific property of all tiles as a 2D array.

        Args:
            prop: The property name to retrieve from each Tile object.

        Returns:
            A 2D array containing the requested property values for all tiles.
        """
        return np.array(
            [
                [getattr(self.tile(iy, ix), prop) for ix in range(self.grid_shape[1])]
                for iy in range(self.grid_shape[0])
            ]
        )

    def clear_tile_cache(self) -> None:
        """Clear the internal cache of tile build calls."""
        self._tile_cache = {}


def make_image_grid_2d(
    shape: int | tuple[int, int],
    output_chunks: tuple[int, int] | None = None,
    cores: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    overlap: float | np.ndarray = 0.2,
    min_coverage: float = 0.2,
) -> ImageGrid2D:
    """Utility function to create a ImageGrid2D object.

    Args:
        shape: Can be passed as an int or (H, W).
        output_chunks: (by, bx) in pixels (per-block core size)
        cores: The core regions as (h, w, (y0, y1, x0, x1)).
        mask: 2D binary mask to evaluate coverage or bbox region as
            (y0, x0, y1, x1).
        overlap: (oy, ox) in pixels OR fraction (0..1) of output_chunks
        min_coverage: minimum coverage in [0,1] to keep a tile

    Returns:
        A ImageGrid2D object.
    """
    if cores is not None:
        return ImageGrid2D.from_cores(
            shape=shape, cores=cores, mask=mask, overlap=overlap, min_coverage=min_coverage
        )
    if mask is not None:
        return ImageGrid2D.from_mask(
            shape=shape,
            mask=mask,
            output_chunks=output_chunks,
            overlap=overlap,
            min_coverage=min_coverage,
        )
    return ImageGrid2D(
        shape=shape, output_chunks=output_chunks, overlap=overlap, min_coverage=min_coverage
    )
