"""
Utility functions for Dask operations.
"""

import operator

import dask.array as da
from dask import delayed, compute as dcompute
import numpy as np
import zarr

from .image_utils import (
    Overlap2DMesh,
    Tile,
    _parse_image_shape,
    _parse_image_tile,
)


class DelayedOutputTileData:
    """
    Create delayed output specs for tiles.

    Args:
        cores: tuple of core stops and starts
        locals: tuple of local overlap stops and starts
        nyx: number of tiles in y and x directions
        sizes: None, ndarray (ny, nx, 2), or list/tuple of str or arrays
            specifying per-tile output sizes.
            If None, use core size. If str, must be one of:
                'core' (default), 'overlap', 'downsampled_core',
                'downsampled_overlap'.
        dtypes: Dtype(s) for outputs. If a single dtype is given for multiple
            outputs, it is broadcast.
        background: Background value(s) for outputs. If a single value is given
            for multiple outputs, it is broadcast. Only used for outputs with
            size type 'image'.
    """

    def __init__(
        self,
        core_regions: tuple[np.ndarray, np.ndarray] = None,
        local_regions: tuple[np.ndarray, np.ndarray] = None,
        nyx: tuple[int, int] = None,
        sizes=None,
        dtypes=float,
        background=0,
    ):
        if core_regions is None:
            self._core_starts = np.array([0, 0], dtype=np.int32)
            self._core_stops = np.array([1, 1], dtype=np.int32)
            self._local_starts = np.array([0, 0], dtype=np.int32)
            self._local_stops = np.array([1, 1], dtype=np.int32)
            nyx = (1, 1)
        else:
            self._core_stops, self._core_starts = core_regions
            self._local_stops, self._local_starts = local_regions
        self._parse_sizes(sizes, tuple(nyx))
        self.ndouts: int = len(self._sizes)
        """
        Number of outputs per tile (length of sizes).
        """
        self._dtypes = self._normalize_inits(dtypes, "dtypes")
        self._background = self._normalize_inits(background, "background")

    def _validate_input_sizes(self, sizes):
        if sizes is None:
            return ["core"]
        #
        if isinstance(sizes, (list, tuple)) and all(
            isinstance(s, int) for s in sizes
        ):
            return [sizes]
        #
        if isinstance(sizes, (str, np.ndarray)):
            return [sizes]
        #
        if isinstance(sizes, (list, tuple)):
            return sizes
        #
        raise ValueError("sizes must be None, list, tuple, str, or ndarray")

    def _parse_default_size_options(self, option):
        if option == "core":
            return "image", (self._core_stops - self._core_starts)
        if option == "overlap":
            return "list", (self._local_stops - self._local_starts)
        if option == "downsampled_core":
            return "image", ((self._core_stops - self._core_starts) / 4).astype(
                int
            )
        if option == "downsampled_overlap":
            return "list", (
                (self._local_stops - self._local_starts) / 4
            ).astype(int)
        raise ValueError("sizes str must be 'core' or 'overlap'.")

    def _broadcast_sizes(self, arr, nyx):
        if not isinstance(arr, np.ndarray):
            arr = np.array(arr)
        if (
            len(arr.shape) > 2
            and arr.shape[0] == nyx[0]
            and arr.shape[1] == nyx[1]
        ):
            return arr.astype(int)
        return np.broadcast_to(arr, nyx + arr.shape)

    def _parse_size(self, size, nyx):
        if isinstance(size, str):
            return self._parse_default_size_options(size)
        if isinstance(size, np.ndarray):
            return "list", self._broadcast_sizes(size, nyx)
        if isinstance(size, (list, tuple)) and all(
            isinstance(s, int) for s in size
        ):
            size_type = "concatenate" if size[0] == 1 else "stack"
            return size_type, self._broadcast_sizes(size, nyx)
        raise ValueError(
            "sizes elements must be str, ndarray, or tuple/list of int"
        )

    def _parse_sizes(self, sizes, nyx):
        #
        sizes = self._validate_input_sizes(sizes)
        self._size_types = []
        self._sizes = []
        #
        for s in sizes:
            size_type, size = self._parse_size(s, nyx)
            self._size_types.append(size_type)
            self._sizes.append(size)

    def _normalize_inits(self, val, val_name):
        if isinstance(val, (list, tuple)):
            if len(val) != self.ndouts:
                raise ValueError(
                    f"Length of {val_name} must match "
                    "number of outputs in sizes."
                )
            return tuple(val)
        # broadcast single dtype
        return tuple([val] * self.ndouts)

    def get_size(self, out_index, iy, ix):
        """Get size for output index at tile (iy, ix)"""
        return tuple(self._sizes[out_index][iy, ix])

    def get_size_type(self, out_index):
        """Get size type for output index"""
        return self._size_types[out_index]

    def get_dtype(self, out_index):
        """Get dtype for output index"""
        return self._dtypes[out_index]

    def get_background(self, out_index):
        """Get background value for output index"""
        if self.get_size_type(out_index) == "image":
            return self._background[out_index]
        return None


class DelayedUtils:
    """Utility functions for dask delayed operations."""

    @staticmethod
    def _return_clean(out):
        if isinstance(out, (list, tuple)) and len(out) == 1:
            return out[0]
        return out

    def _handle_component_id(self, component):
        return None if len(component) == 0 else "/".join(map(str, component))

    def _component_to_zarr(self, arr, zstore, component=None):
        if not isinstance(arr, da.Array):
            raise ValueError(
                "Only dask arrays can be written to zarr. " f"Got {type(arr)}."
            )
        if component is None:
            return zstore
        return zstore.create_dataset(
            component, shape=arr.shape, dtype=arr.dtype, chunks=(256, 256)
        )

    def _to_single_zarr(self, arr, zstore, component=()):
        if isinstance(arr, da.Array):
            component = self._handle_component_id(component)
            return [self._component_to_zarr(arr, zstore, component=component)]
        outs = []
        for j, sub_arr in enumerate(arr):
            outs.extend(
                self._to_single_zarr(
                    sub_arr, zstore, component=component + (j,)
                )
            )
        return outs

    def _to_zarr(
        self, arr, path, names=None, compute=True, return_stored=True, **kwargs
    ):
        #
        arr_list = arr if isinstance(arr, (list, tuple)) else [arr]
        zstore = zarr.open(path, mode="w")
        #
        if names is not None:
            names_list = names if isinstance(names, (list, tuple)) else [names]
            if len(names_list) != len(arr_list):
                raise ValueError("Length of names must match number of arrays.")
            outs = []
            for a, n in zip(arr_list, names_list):
                outs.extend(self._to_single_zarr(a, zstore, component=(n,)))
        else:
            outs = self._to_single_zarr(arr_list, zstore)
        #
        arrs = []
        for a in arr_list:
            if isinstance(a, da.Array):
                arrs.append(a)
            else:
                arrs.extend(a)
        #
        store_output = da.store(
            arrs, outs, compute=compute, return_stored=return_stored, **kwargs
        )
        #
        return self._return_clean(store_output)


class DelayedTiles(Overlap2DMesh, DelayedUtils):
    """
    Apply a function over overlapping tiles, with support for:
      - per-tile vector outputs (aggregated across tiles), and/or
      - per-tile image-tile outputs (reconstructed to full image),
      - tuple outputs mixing both kinds in one call (run once per tile).

    The function signature is:
        func(img, tile, **kwargs) ->
            ndarray or tuple(ndarray, ...)

    Args:
        func: Function applied to each tile. Must return either a single
            ndarray, or a tuple of ndarrays (mixed shapes allowed). For outputs
            described as `"tile"`, the returned array must match the per-tile
            core size.
        image: Primary image (2D). If a tuple/list, the first is primary;
            the rest are passed as aligned auxiliary images (per-tile slices
            extracted too). If `alt_coordinates` is set later, those coordinates
            are used per auxiliary image.
        sizes: None, ndarray (ny, nx, 2), or list/tuple of str or arrays
            specifying per-tile output sizes.
            If None, use core size. If str, must be one of:
                'core' (default), 'overlap', 'downsampled_core',
                'downsampled_overlap'.
        dtypes: Dtype(s) for outputs. If a single dtype is given for multiple
            outputs, it is broadcast.
        *args: Passed to `func`.
        **kwargs: Passed to `func`.

    .. note::
        - The function is **called once per tile** and its tuple outputs are
            split into separate Dask arrays without re-calling `func`.
        - For vector outputs, aggregation across tiles is controlled by
            `to_vectors(...)`.
        - For image outputs, use `to_image(...)` (or `to_images()` for
            all tile-outputs).
        - Tiles filtered by coverage are omitted from vector aggregation, and
            filled with zeros (same dtype) in image reconstruction—matching
            previous behavior.
    """

    def __init__(
        self,
        func,
        image,
        mask=None,
        shape=None,
        sizes=None,
        dtypes=float,
        default_background=0,
        blocksize=None,
        overlap=0.2,
        coverage_on="overlap",
        min_coverage=0.2,
        **kwargs,
    ):
        self.func = func
        """
        The function applied to each tile.
        """
        self.func_kwargs = kwargs
        """
        Keyword arguments passed to `func`.
        """
        if isinstance(image, (list, tuple)):
            self.image = image[0]
            self._images = image[1:]
        else:
            self.image = image
            self._images = None
        #
        self.alt_coordinates = None
        shape = shape if shape is not None else self.image.shape
        #
        super().__init__(
            shape,
            mask=mask,
            blocksize=blocksize,
            overlap=overlap,
            coverage_on=coverage_on,
            min_coverage=min_coverage,
        )
        #
        if dtypes is None or default_background is None:
            raise ValueError("dtypes and default_background cannot be None.")
        #
        self.set_dims(sizes, dtypes=dtypes, background=default_background)
        self._call_cache = {}
        self._image_cache = {}

    def set_dims(self, sizes, dtypes=None, background=None) -> None:
        """
        Update the DelayedOutputTileData instance describing per-tile output

        Describes per-tile output sizes, dtypes, and background values.

        Args:
            sizes: None, ndarray (ny, nx, 2), or list/tuple of
                str or arrays specifying per-tile output sizes.
                If None, use core size. If str, must be one of
                    'core' (default), 'overlap', 'downsampled_core',
                    'downsampled_overlap'.
            dtypes: Dtype(s) for outputs. If a single dtype is given for
                multiple outputs, it is broadcast. Default is None (keep
                previous).
            background: Background value(s) for outputs. If a single value is
                given for multiple outputs, it is broadcast. Only used for
                outputs with size type 'image'. Default is None
                (keep previous).
        """
        #
        if dtypes is not None:
            self._dtypes = dtypes
        #
        if background is not None:
            self._default_background = background
        #
        self.dims: DelayedOutputTileData = DelayedOutputTileData(
            (self._core_stops, self._core_starts),
            (self._local_stops, self._local_starts),
            (self.ny, self.nx),
            sizes=sizes,
            dtypes=self._dtypes,
            background=self._default_background,
        )

    def clear_cache(self):
        """
        Clear the internal cache of delayed function calls.

        This can be useful to free up memory if the same tiles are not
        needed again.
        """
        self._call_cache = {}
        self._image_cache = {}

    def _get_image(self, image, img_slice, idx):
        if idx in self._image_cache:
            return self._image_cache[idx]
        if hasattr(image, "attrs") and "source_path" in image.attrs:
            group = image.attrs.get("group")
            self._image_cache[idx] = (image.attrs["source_path"], group)
            return self._image_cache[idx]
        return image[img_slice]

    def _tile_data(self, iy, ix):
        #
        tile = self.tiles[iy, ix]
        img = self._get_image(self.image, tile.get_slice(), 0)

        if self._images is not None:
            #
            imgs = [img]
            tiles = [tile]
            #
            if self.alt_coordinates is None:
                for idx, img2 in enumerate(self._images):
                    tiles.append(Tile(iy, ix, tile.win))
                    imgs.append(
                        self._get_image(img2, tile.get_slice(), idx + 1)
                    )
            else:
                for idx, (alt_coords, img2) in enumerate(
                    zip(self.alt_coordinates, self._images)
                ):
                    t = Tile(iy, ix, alt_coords[iy, ix])
                    tiles.append(t)
                    imgs.append(self._get_image(img2, t.get_slice(), idx + 1))
            #
            img = imgs
            tile = tiles
        #
        return img, tile

    def _delayed_image_tile(self, imgs, tiles):

        if isinstance(imgs, (list, tuple)):
            return [
                delayed(_parse_image_tile)(i, t) for i, t in zip(imgs, tiles)
            ]
        return delayed(_parse_image_tile)(imgs, tiles)

    def _create_cache_key(self, iy, ix):

        key = (iy, ix)
        #
        img, tile = self._tile_data(iy, ix)
        img = self._delayed_image_tile(img, tile)
        #
        func = self.func[0] if isinstance(self.func, list) else self.func
        d = delayed(func, name=f"tile_{iy}_{ix}_func_0")(
            img, tile, **self.func_kwargs
        )
        #
        if isinstance(self.func, list) and len(self.func) > 1:
            for i, func in enumerate(self.func[1:], start=1):
                d = delayed(func, name=f"tile_{iy}_{ix}_func_{i}")(d)
        #
        self._call_cache[key] = d

    def _bkg_delayed(self, iy, ix, out_index):
        #
        shape = self.dims.get_size(out_index, iy, ix)
        dtype = self.dims.get_dtype(out_index)
        bkg = self.dims.get_background(out_index)
        #
        if bkg != 0:
            return delayed(np.full)(tuple(shape), bkg, dtype=dtype)
        return delayed(np.zeros)(tuple(shape), dtype=dtype)

    def _delayed_call(self, iy, ix, out_index):
        """Cache the per-tile delayed func call (once per kept tile)."""
        if not self.tiles[iy, ix].keep:
            return self._bkg_delayed(iy, ix, out_index)
        #
        key = (iy, ix)
        if key not in self._call_cache:
            self._create_cache_key(iy, ix)
        #
        d = self._call_cache[key]
        #
        if self.dims.ndouts == 1:
            return d
        #
        return delayed(operator.getitem)(d, out_index)

    def iter_vectors(self, out_index):
        """
        Iterate per-tile *vector-like* outputs (fixed shape in out_spec).
        Skips tiles that were filtered out by coverage.
        """
        if out_index < 0 or out_index >= self.dims.ndouts:
            raise ValueError(
                f"out_index {out_index} is out of range for "
                f"{self.dims.ndouts} outputs."
            )
        dtype = self.dims.get_dtype(out_index)
        for iy, ix in self.keep_idx:  # only kept tiles
            elem = self._delayed_call(iy, ix, out_index)
            yield da.from_delayed(
                elem, shape=self.dims.get_size(out_index, iy, ix), dtype=dtype
            )

    def _to_image(self, out_index):
        """
        Reconstruct a single *image-like* output by da.block over tiles.
        If multiple 'tile' specs exist, specify `out_index` to choose one.
        """
        dtype = self.dims.get_dtype(out_index)
        tile_grid = []
        for iy in range(self.ny):
            row = []
            for ix in range(self.nx):
                #
                size = self.dims.get_size(out_index, iy, ix)
                elem = self._delayed_call(iy, ix, out_index)
                tile_da = da.from_delayed(elem, shape=size, dtype=dtype)
                #
                row.append(tile_da)
            tile_grid.append(row)
        #
        return da.block(tile_grid)

    def _to_vectors(self, out_index, axis, operation):
        """
        Aggregate a vector-like output across tiles.
        """
        if operation == "image":
            return self._to_image(out_index=out_index)
        #
        parts = list(self.iter_vectors(out_index=out_index))
        #
        if not parts:
            raise ValueError("No kept tiles to aggregate.")
        if operation == "list":
            return parts
        if operation == "concatenate":
            return da.concatenate(parts, axis=axis)
        if operation == "stack":
            return da.stack(parts, axis=axis)
        if operation == "vstack":
            return da.vstack(parts)
        if operation == "hstack":
            return da.hstack(parts)
        raise ValueError(
            "operation must be 'concatenate', 'stack', 'vstack', or 'hstack'"
        )

    def __validate_out_index(self, out_index):
        """
        Validate that out_index is either a single int or a list/tuple of ints.

        Also checks that indices are in range.
        """
        if out_index is None:
            return range(self.dims.ndouts)
        #
        if isinstance(out_index, int):
            if out_index < 0 or out_index >= self.dims.ndouts:
                raise ValueError(
                    f"out_index {out_index} is out of "
                    f"range for {self.dims.ndouts} outputs."
                )
            return [out_index]
        #
        if isinstance(out_index, (list, tuple)):
            for k in out_index:
                if not isinstance(k, int) or k < 0 or k >= self.dims.ndouts:
                    raise ValueError(
                        f"out_index {k} is out of range for "
                        f"{self.dims.ndouts} outputs."
                    )
            return list(out_index)
        #
        raise ValueError("out_index must be an int or a list/tuple of ints.")

    def to_dask_array(self, out_index=None):
        """
        for single-output classes producing vectors.

        For multi-output, returns the FIRST non-'tile' output aggregated
        across tiles.
        """
        out_index = self.__validate_out_index(out_index)
        #
        outs = []
        #
        for idxs in out_index:
            op = self.dims.get_size_type(idxs)
            outs.append(self._to_vectors(out_index=idxs, axis=0, operation=op))
        #
        return self._return_clean(outs)

    def _compute(self, arr):
        if isinstance(arr, da.Array):
            return arr.compute()
        out = dcompute(*arr)
        return self._return_clean(out)

    def compute(self, *args, **kwargs):
        """
        compute the array from to_dask_array().
        """
        outs = self.to_dask_array(*args, **kwargs)
        return self._compute(outs)

    def to_zarr(self, path, out_index=None, **kwargs):
        """
        Compute and write a vector output to zarr.
        """
        arr = self.to_dask_array(out_index=out_index)
        return self._to_zarr(arr, path, **kwargs)


class AccumulateDelayedTiles(DelayedUtils):
    """
    Accumulate delayed tiles for processing.
    """

    def __init__(
        self,
        func,
        tiles,
        keep_idx,
        input_group,
        input_indices,
        output_shape,
        nouts,
        chunk_shape=(512, 512),
    ):
        self.func = func
        #
        self.tiles = tiles
        self.keep_idx = keep_idx
        #
        self.input_group = self.__parse_input_group(input_group)
        self.input_indices = input_indices
        #
        output_shape = _parse_image_shape(output_shape)
        self.output_shape = np.array(output_shape, dtype=np.int32)
        self._ndouts = nouts
        #
        self.chunk_shape = np.array(chunk_shape, dtype=np.int32)
        self.tiles_by_chunk = self.__index_tiles_by_chunk()
        self.niy, self.nix = (
            self.output_shape + self.chunk_shape - 1
        ) // self.chunk_shape
        #
        self._call_cache = {}

    def __parse_input_group(self, input_group):
        if isinstance(input_group, str):
            return zarr.open_group(input_group, mode="r")
        if isinstance(input_group, zarr.hierarchy.Group):
            return input_group
        raise ValueError("input_group must be a path or zarr.Group")

    def __overlapped_chunk_ids(self, y0, y1, x0, x1):
        """
        Get chunk indices (iy,ix) that overlap with given coordinates.
        """
        cy, cx = self.chunk_shape
        #
        iy0 = y0 // cy
        iy1 = max(y0, y1 - 1) // cy
        ix0 = x0 // cx
        ix1 = max(x0, x1 - 1) // cx
        #
        for iy in range(iy0, iy1 + 1):
            for ix in range(ix0, ix1 + 1):
                yield (iy, ix)

    def __index_tiles_by_chunk(self):
        """
        index tiles by chunk indices.

        returns dict with keys (iy,ix) and values list of tile indices
        """
        tb = {}
        for idx, (tiy, tix) in enumerate(self.keep_idx):
            for iy, ix in self.__overlapped_chunk_ids(
                *self.tiles[tiy, tix].win
            ):
                tb.setdefault((iy, ix), []).append(idx)
        return tb

    def _get_chunk_shape(self, iy, ix):
        """
        Get chunk coordinates and shape for given chunk indices (iy,ix).
        """
        cy, cx = self.chunk_shape
        #
        y0 = iy * cy
        y1 = min((iy + 1) * cy, self.output_shape[0])
        x0 = ix * cx
        x1 = min((ix + 1) * cx, self.output_shape[1])
        #
        h = y1 - y0
        w = x1 - x0
        #
        return (y0, y1, x0, x1), (h, w)

    def _delayed_call(self, iy, ix, chunk_shape):
        """Cache the per-tile delayed func call (once per kept tile)."""
        key = (iy, ix)
        if key in self._call_cache:
            return self._call_cache[key]
        d = delayed(self.func)(
            iy,
            ix,
            self.tiles,
            self.keep_idx,
            self.input_group,
            self.input_indices,
            chunk_shape,
            self.tiles_by_chunk,
        )
        self._call_cache[key] = d
        return d

    def _accumulate_to_image(self, out_index=0):
        _rows = []
        for iy in range(self.niy):
            _row = []
            for ix in range(self.nix):
                chunk_shape = self._get_chunk_shape(iy, ix)
                d = self._delayed_call(iy, ix, chunk_shape)
                elem = d[out_index] if self._ndouts > 1 else d
                _blk = da.from_delayed(
                    elem, shape=chunk_shape[1], dtype=np.float32
                )
                _row.append(_blk)
            _rows.append(da.concatenate(_row, axis=1))
        return da.concatenate(_rows, axis=0)

    def to_dask_array(self):
        """
        Convert the accumulated image tiles to dask arrays.
        """
        outs = []
        for i in range(self._ndouts):
            outs.append(self._accumulate_to_image(i))
        return outs

    def compute(self):
        """
        Compute the accumulated image tiles to numpy arrays.
        """
        outs = self.to_dask_array()
        return dcompute(*outs)

    def to_zarr(self, path, **kwargs):
        """
        Compute and write a vector output to zarr.
        """
        arr = self.to_dask_array()
        return self._to_zarr(arr, path, **kwargs)
