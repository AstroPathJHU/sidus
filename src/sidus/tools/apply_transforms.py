"""sidus.tools.transforms.apply_transforms.

This module contains legacy transform application utilities plus a newer
SpatialData-oriented entrypoint that resolves image elements via Sidus
handlers and retrieves transforms via SpatialData coordinate systems.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import shapely
from dask import delayed
from geopandas import GeoDataFrame
from scipy.ndimage import map_coordinates
from spatial_image import to_spatial_image
from spatialdata.transformations import (
    BaseTransformation,
    Identity,
    Scale,
    Sequence,
)
from xarray import DataArray, DataTree

from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.shared._spatialdata_patch import Bijection, Displacements
from sidus.shared.utils._spatial import BBox, _validate_transforms
from sidus.shared.utils._utils import _as_2d
from sidus.shared.utils.image_utils import (
    C_Y_X_NDIMS,
    X_Y_NDIMS,
    ImageProperties,
    _get_image_mask_from_datatree,
)
from sidus.tools._image_grid import make_image_grid_2d


@dataclass
class TransformInterpolationArgs:
    """Container for transform interpolation keyword arguments."""

    order: int = 1
    mode: str = "constant"
    cval: int | float = 0
    prefilter: bool = True


class ApplyTransforms:
    """Class for applying transforms to points and images.

    Args:
        transforms: List of transforms or paths to apply.
        inverse: Whether to apply the inverse transformation.
        displacement_interp: kwargs for :func:`scipy.ndimage.map_coordinates`
            when interpolating displacement fields.
    """

    def __init__(
        self,
        transforms: BaseTransformation,
        *,
        inverse: bool = False,
        displacement_interp: Mapping[str, Any] = MappingProxyType({}),
    ):
        self.transforms = transforms
        self.inverse = inverse
        self._displacement_interp = asdict(
            TransformInterpolationArgs(
                **{**DCONST.DISPLACEMENT_INTERP, **displacement_interp}
            )
        )

    def __repr__(self):
        o = "ApplyTransforms(\n"
        o += f"  transforms: {self.transforms}\n"
        o += f"  inverse: {self.inverse}\n"
        o += f"  displacement_kwargs: {self._displacement_interp}\n"
        o += ")"
        return o

    def __str__(self):
        return self.__repr__()

    def _resolve_transform(self, *, inverse: bool | None = None):
        #
        inverse = self.inverse if inverse is None else inverse
        #
        if inverse:
            #
            if isinstance(self.transforms, Displacements):
                msg = "Cannot invert a displacement field transform."
                raise TypeError(msg)
            #
            if isinstance(self.transforms, Sequence) and any(
                isinstance(t, Displacements)
                for t in self.transforms.transformations
            ):
                msg = (
                    "Cannot invert a sequence of transforms that includes "
                    "a displacement field transform."
                )
                raise TypeError(msg)
            #
            return self.transforms.inverse()
        #
        if isinstance(self.transforms, Bijection):
            return self.transforms.forward
        #
        return self.transforms

    def _apply_affine_transform_to_points(
        self,
        coords: np.ndarray,
        affine: BaseTransformation,
        *,
        invert: bool = False,
    ):
        """Apply an affine transform to the input data."""
        affine = affine.to_affine_matrix(("y", "x"), ("y", "x"))
        #
        if isinstance(affine, tuple):
            #
            a, t, c = affine
            b = c + t
            #
            if invert:
                a = np.linalg.inv(a)
                return a @ (coords - b[:, None]) + c[:, None]
            #
            return a @ (coords - c[:, None]) + b[:, None]
        #
        if invert:
            affine = np.linalg.inv(affine)
        #
        a = affine[:2, :2]
        b = affine[:2, 2]
        #
        return a @ coords + b[:, None]

    def _apply_displacement_field_to_points(
        self, coords: np.ndarray, displacement_field: BaseTransformation
    ):
        """Apply a displacement field to the input data."""
        if not isinstance(displacement_field, Displacements):
            msg = (
                "Expected a Displacements transform, got "
                f"{type(displacement_field).__name__!r}."
            )
            raise TypeError(msg)
        d_field = displacement_field.displacements
        p = ImageProperties.from_spatial_image(d_field)
        #
        coords_d = (coords - p.origin[:, None]) / p.spacing[:, None]
        #
        du = np.empty_like(coords_d, dtype=np.float64)
        #
        for d in range(d_field.shape[0]):
            map_coordinates(
                d_field[d], coords_d, output=du[d], **self._displacement_interp
            )
        #
        return coords + du

    def _apply_transform(
        self,
        coords: np.ndarray,
        tform: BaseTransformation,
    ) -> np.ndarray:
        """Apply a single transform to the input points."""
        if isinstance(tform, Displacements):
            return self._apply_displacement_field_to_points(coords, tform)
        if isinstance(tform, BaseTransformation):
            return self._apply_affine_transform_to_points(coords, tform)
        msg = (
            "Unsupported transform type in apply transforms: "
            f"{type(tform).__name__!r}"
        )
        raise TypeError(msg)

    def apply_transforms_to_points(
        self, y, x, *, inverse: bool | None = None
    ) -> np.ndarray:
        """Apply a series of transforms to the input points.

        Args:
            y: The y-coordinates to transform.
            x: The x-coordinates to transform.
            inverse: Whether to apply the inverse transformation. If None,
                defaults to the value set in the class constructor

        Returns:
            Transformed y and x coordinates.
        """
        #
        coords = np.stack([y, x], axis=0, dtype=np.float64)
        transforms = self._resolve_transform(inverse=inverse)
        #
        if isinstance(transforms, Sequence):
            for t in transforms.transformations:
                coords = self._apply_transform(coords, t)
            return coords
        #
        return self._apply_transform(coords, transforms)


@_docstring.interpd
def apply_transforms_to_points(
    y: np.ndarray, x: np.ndarray, *args, **kwargs
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a series of transforms to the input points.

    Args:
        y: The y-coordinates to transform.
        x: The x-coordinates to transform.
        %{ApplyTransforms:args}s
        **kwargs: Additional keyword arguments for
            :class:`~.ApplyTransforms`.

    Returns:
        Transformed y and x coordinates.
    """
    transformer = ApplyTransforms(*args, **kwargs)
    return transformer.apply_transforms_to_points(y, x)


def _apply_transforms_to_image(
    image, output_shape, output_origin, image_interp, **kwargs
) -> np.ndarray:
    """Apply a series of transforms to the input image.

    Returns:
        Transformed image.
    """
    _properties = ImageProperties.from_spatial_image(image)
    #
    output_shape = output_shape[-2:]
    #
    yy, xx = np.meshgrid(
        np.arange(output_shape[0]), np.arange(output_shape[1]), indexing="ij"
    )
    #
    yy = yy * _properties.spacing[0] + output_origin[0]
    xx = xx * _properties.spacing[1] + output_origin[1]
    #
    coords = apply_transforms_to_points(yy.flatten(), xx.flatten(), **kwargs)
    #
    coords = (coords - _properties.origin[:, None]) / _properties.spacing[
        :, None
    ]
    #
    if image.ndim == C_Y_X_NDIMS:
        #
        ndims = image.shape[0]
        out_image = np.empty((ndims, *output_shape), dtype=np.float64)
        #
        for d in range(ndims):
            out_image[d] = map_coordinates(
                image[d], coords, **image_interp
            ).reshape(output_shape)
        #
    else:
        #
        out_image = map_coordinates(
            image.astype(np.float64), coords, **image_interp
        ).reshape(output_shape)
    #
    return out_image.astype(image.dtype)


@_docstring.interpd
class ApplyTransformsToImages(ApplyTransforms):
    """Class for applying transforms to images.

    Args:
        image: The image to transform.
        %{ApplyTransforms:args}s
        image_interp: kwargs for :func:`scipy.ndimage.map_coordinates`
            when interpolating image data.
        output_shape: The shape of the output image.
        output_origin: The origin of the output image. By default the
            origin is interpolated from (0.0, 0.0) to physical space
            using inferred input spacing.
        output_chunks: (by, bx) in pixels (per-block core size)
        output_mask: 2D binary mask to evaluate coverage for output grid.
        input_mask: 2D binary mask to evaluate coverage for input grid.
        overlap: (oy, ox) in pixels OR fraction (0..1) of output_chunks
        min_coverage: minimum coverage in [0,1] to keep a tile
        **kwargs: Additional keyword arguments for
            :class:`~.ApplyTransforms`.
    """

    def __init__(
        self,
        image: DataArray,
        *args,
        image_interp: Mapping[str, Any] = MappingProxyType({}),
        output_shape: int | tuple[int, int] | None = None,
        output_origin: int | tuple[float, float] | None = None,
        output_chunks=None,
        output_mask: bool = False,
        input_mask: bool = False,
        overlap: float = 0.05,
        min_coverage: float = 0.01,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #
        self._image_interp = asdict(
            TransformInterpolationArgs(
                **{**DCONST.IMAGE_INTERP, **image_interp}
            )
        )
        #
        self._validate_image(image)
        self._validate_output_domain(output_shape, output_origin)
        self._get_output_grid(output_chunks, output_mask, overlap, min_coverage)
        self._get_input_grid(image, input_mask, min_coverage)

    def __repr__(self):
        o = "ApplyTransformsToImages(\n"
        o += f"  transforms: {self.transforms}\n"
        o += f"  inverse: {self.inverse}\n"
        o += f"  displacement_kwargs: {self._displacement_interp}\n"
        o += f"  image_interp: {self._image_interp}\n"
        o += ")"
        return o

    def _validate_image(self, image: DataArray):
        """Set a new image and optionally update the output domain."""
        self._image = image
        #
        if isinstance(self._image, DataTree):
            msg = (
                "ApplyTransformsToImages expects a single-scale DataArray. "
                "For multiscale, use the SpatialData entrypoints below."
            )
            raise TypeError(msg)
        #
        if self._image.ndim < X_Y_NDIMS or self._image.ndim > C_Y_X_NDIMS:
            msg = (
                "Unsupported image shape. Must be 2D or 3D with "
                f"channel dimension. Got shape {self._image.shape}."
            )
            raise ValueError(msg)
        #
        self._properties = ImageProperties.from_spatial_image(self._image)

    def _get_bbox_edges(self, min_samples: int, max_samples: int):
        """Get edge points of the input image bounding box in physical space."""
        #
        image_shape = np.asarray(self._image.shape[-2:], dtype=np.float64)

        edge_min = self._properties.origin - self._properties.spacing / 2.0
        edge_max = self._properties.origin + self._properties.spacing * (
            image_shape - 0.5
        )
        #
        n_samples = np.clip(
            int(np.sqrt(image_shape[0] * image_shape[1])),
            min_samples,
            max_samples,
        )
        #
        y_edges = np.linspace(edge_min[0], edge_max[0], n_samples)
        x_edges = np.linspace(edge_min[1], edge_max[1], n_samples)
        #
        yy = np.linspace(edge_min[0], edge_max[0], n_samples)
        xx = np.linspace(edge_min[1], edge_max[1], n_samples)
        #
        y_edges = np.concatenate(
            (
                np.full_like(xx, edge_min[0]),
                np.full_like(xx, edge_max[0]),
                np.tile(yy, 2),
            )
        )
        x_edges = np.concatenate(
            (
                np.tile(xx, 2),
                np.full_like(yy, edge_min[1]),
                np.full_like(yy, edge_max[1]),
            )
        )
        #
        return y_edges, x_edges

    def _infer_output_domain(
        self,
        min_samples: int = 32,
        max_samples: int = 256,
    ) -> dict[str, np.ndarray | tuple[int, int]]:
        """Infer output domain by forward-transforming edge-sampled bounds.

        Results in a tight-fitting output domain that preserves the input
        spacing.

        Returns:
            tuple of (y, x) shape of the output image in pixels
            and origin (y, x) physical-space origin of the output image
        """
        y_edges, x_edges = self._get_bbox_edges(min_samples, max_samples)

        y_trans, x_trans = self.apply_transforms_to_points(
            y_edges, x_edges, inverse=False
        )
        #
        out_edge_min = np.array(
            [np.min(y_trans), np.min(x_trans)], dtype=np.float64
        )
        out_edge_max = np.array(
            [np.max(y_trans), np.max(x_trans)], dtype=np.float64
        )
        span = np.maximum(out_edge_max - out_edge_min, self._properties.spacing)

        out_shape = np.maximum(
            np.ceil(span / self._properties.spacing).astype(np.int64), 1
        )
        out_origin = out_edge_min + self._properties.spacing / 2.0

        return tuple(out_shape.tolist()), _as_2d(out_origin, dtype=np.float64)

    @staticmethod
    def _validate_output_domain_param(
        input_param, default, dtype=np.float64
    ) -> np.ndarray:
        """Validate output domain parameter as 2D array."""
        param = input_param if input_param is not None else default
        return _as_2d(param, dtype=dtype)

    def _validate_output_domain(self, output_shape, output_origin):
        #
        if output_shape is None or output_origin is None:
            inferred_domain = self._infer_output_domain()
            if output_shape is None:
                output_shape = inferred_domain[0]
            if output_origin is None:
                output_origin = inferred_domain[1]
        #
        self.output_shape = tuple(
            self._validate_output_domain_param(
                output_shape, default=self._image.shape[-2:], dtype=np.int64
            )
        )
        self.output_origin = self._validate_output_domain_param(
            output_origin, default=self._properties.spacing / 2.0
        )

    def _get_output_grid(self, output_chunks, mask, overlap, min_coverage):
        """Get output image grid."""
        if output_chunks is None:
            if hasattr(self._image.data, "chunks") and self._image.data.chunks:
                output_chunks = tuple(
                    max(c) for c in self._image.data.chunks[-2:]
                )
            else:
                output_chunks = tuple(
                    np.minimum(1024, self._image.shape[-2:]).astype(int)
                )
        #
        mask = None if mask is False else mask
        #
        output_chunks = np.ceil(
            np.asarray(output_chunks) * self._properties.spacing
        ).astype(np.int64)
        output_domain = np.ceil(
            np.asarray(self.output_shape) * self._properties.spacing
        ).astype(np.int64)
        #
        self._output_grid = make_image_grid_2d(
            shape=output_domain,
            output_chunks=output_chunks,
            mask=mask,
            overlap=overlap,
            min_coverage=min_coverage,
        )

    def _get_input_grid(self, image, mask, min_coverage):
        """Input image grid from transformed output."""
        # Output grid windows are local edge offsets.
        # Convert them to absolute
        # output-coordinate edges before inverse-transforming
        # to source bounds.
        # self.output_origin stores the first output pixel center.

        input_shape = self._image.shape[-2:] * self._properties.spacing
        #
        mask = _get_image_mask_from_datatree(image, mask)
        #
        block_corners = self._output_grid.overlaps
        original_corners = np.array_split(
            np.reshape(block_corners, (-1, 4)), 2, axis=1
        )
        #
        output_edge_origin = self.output_origin - self._properties.spacing / 2.0
        #
        y_corners = np.reshape(np.repeat(original_corners[0], 2, axis=1), -1)
        x_corners = np.reshape(np.tile(original_corners[1], (1, 2)), -1)
        #
        y_corners = y_corners + output_edge_origin[0]
        x_corners = x_corners + output_edge_origin[1]
        #
        new_corners = self.apply_transforms_to_points(
            y_corners, x_corners, inverse=self.inverse
        )
        #
        new_corners = (
            np.reshape(new_corners[0], (-1, 4)),
            np.reshape(new_corners[1], (-1, 4)),
        )
        #
        pad = max(1, int(np.ceil(self._image_interp.get("order", 1) / 2)))
        aabb_array = (
            np.floor(np.min(new_corners[0], axis=1)) - pad,
            np.ceil(np.max(new_corners[0], axis=1)) + pad,
            np.floor(np.min(new_corners[1], axis=1)) - pad,
            np.ceil(np.max(new_corners[1], axis=1)) + pad,
        )
        #
        new_block_corners = np.reshape(
            np.stack(aabb_array, axis=1), block_corners.shape
        )
        self._input_grid = make_image_grid_2d(
            shape=input_shape,
            cores=new_block_corners,
            mask=mask,
            overlap=0,
            min_coverage=min_coverage,
        )

    def _transformed_tile(self, iy, ix, output_shape):
        """Transform tile."""
        s = self._input_grid.tile(iy, ix).get_slice()
        im_slice = self._image.sel(y=s[0], x=s[1])
        output_origin = (
            self.output_origin + self._output_grid.tile(iy, ix).core_origin
        )
        #
        return delayed(_apply_transforms_to_image)(
            im_slice,
            transforms=self.transforms,
            output_shape=output_shape,
            output_origin=output_origin,
            inverse=self.inverse,
            displacement_interp=self._displacement_interp,
            image_interp=self._image_interp,
        )

    def _background_tile(self, output_shape):
        """Get background tile."""
        bkg = self._image_interp.get("cval")
        if bkg == 0:
            return delayed(np.zeros)(output_shape, dtype=self._image.dtype)
        if bkg == 1:
            return delayed(np.ones)(output_shape, dtype=self._image.dtype)
        return delayed(np.full)(
            output_shape, fill_value=bkg, dtype=self._image.dtype
        )

    def _delayed_tile(self, iy, ix):
        """Get tile."""
        output_shape = (
            self._output_grid.tile(iy, ix).core_shape / self._properties.spacing
        )
        output_shape = tuple(output_shape.astype(int))
        #
        if self._image.ndim == C_Y_X_NDIMS:
            output_shape = (self._image.shape[0], *output_shape)
        #
        if (
            self._output_grid.tile(iy, ix).keep
            and self._input_grid.tile(iy, ix).keep
        ):
            tile = self._transformed_tile(iy, ix, output_shape)
        else:
            tile = self._background_tile(output_shape)
        #
        return da.from_delayed(
            tile, shape=output_shape, dtype=self._image.dtype
        )

    def transformed_dask_array(self):
        """Get transformed dask array image."""
        #
        tiles = []
        #
        for iy in range(self._output_grid.grid_shape[0]):
            row_tiles = [
                self._delayed_tile(iy, ix)
                for ix in range(self._output_grid.grid_shape[1])
            ]
            tiles.append(row_tiles)
        #
        return da.block(tiles)

    def transformed_xarray(self):
        """Get transformed xarray image."""
        #
        out_image = self.transformed_dask_array()
        #
        scale = dict(zip(["y", "x"], self._properties.spacing, strict=True))
        origin = dict(zip(["y", "x"], self.output_origin, strict=True))
        #
        dims = ("y", "x") if out_image.ndim == X_Y_NDIMS else ("c", "y", "x")
        #
        image = to_spatial_image(
            out_image, dims=dims, scale=scale, translation=origin
        )
        image.attrs["transform"] = {
            "global": Scale(self._properties.spacing[:2], ("y", "x"))
        }
        return image


def transform_bbox(
    bbox: BBox, transforms: BaseTransformation, *, inverse: bool = False
) -> BBox:
    """Apply a transform to a bounding box."""
    if isinstance(transforms, Identity):
        return bbox
    #
    ys = np.array(
        [bbox.ymin, bbox.ymin, bbox.ymax, bbox.ymax], dtype=np.float64
    )
    xs = np.array(
        [bbox.xmin, bbox.xmax, bbox.xmin, bbox.xmax], dtype=np.float64
    )
    #
    transformed = apply_transforms_to_points(
        ys, xs, transforms=transforms, inverse=inverse
    )
    #
    ys, xs = transformed[0], transformed[1]
    #
    return BBox(
        ymin=np.min(ys), xmin=np.min(xs), ymax=np.max(ys), xmax=np.max(xs)
    )


def apply_transforms_to_geometry(
    geoms,
    transforms: BaseTransformation | None = None,
    *,
    inverse: bool = False,
    max_segment_length=None,
    simplify_tolerance=None,
    preserve_topology: bool = True,
):
    """Apply a coordinate transform to a geometry or array of geometries.

    Allows for nonlinear transformations, it is recommended to use
    segmentization for better results. If segmentization is used,
    there is an option to simplify the geometry after transformation
    to reduce the number of vertices.

    Args:
        geoms: A shapely geometry or array of geometries to transform.
        transforms: The transformation to apply.
        inverse: Whether to apply the inverse of the transformation.
        max_segment_length: If not None, the maximum length of segments to use
            when segmentizing the geometry before transformation. This can help
            improve the accuracy of nonlinear transformations.
        simplify_tolerance: If not None, the tolerance to use when simplifying
            the geometry after transformation.
        preserve_topology: Whether to preserve the topology of the geometry
            during simplification.
    """
    was_segmentized = max_segment_length is not None

    if was_segmentized:
        geoms = shapely.segmentize(
            geoms,
            max_segment_length=max_segment_length,
        )

    def _transform(coords):
        x = coords[:, 0]
        y = coords[:, 1]

        y_t, x_t = apply_transforms_to_points(y, x, transforms, inverse=inverse)

        return np.column_stack([x_t, y_t])

    geoms_t = shapely.transform(geoms, _transform)

    if was_segmentized and simplify_tolerance is not None:
        geoms_t = shapely.simplify(
            geoms_t,
            tolerance=simplify_tolerance,
            preserve_topology=preserve_topology,
        )

    return geoms_t


def apply_transforms_to_geodataframe(
    gdf: GeoDataFrame,
    coordinate_system: str | None = None,
    *,
    inverse: bool = False,
    geometry_col: str | None = None,
    max_segment_length=None,
    simplify_tolerance=None,
    preserve_topology: bool = True,
    copy: bool = True,
    transforms: BaseTransformation | None = None,
) -> GeoDataFrame:
    """Apply a coordinate transform to a GeoDataFrame geometry column.

    Allows for nonlinear transformations, it is recommended to use
    segmentization for better results. If segmentization is used,
    there is an option to simplify the geometry after transformation
    to reduce the number of vertices.

    None and empty geometries are preserved unchanged.

    Args:
        gdf: The GeoDataFrame to transform.
        coordinate_system: An optional coordinate system to look up the
            transformation from the GeoDataFrame's current CRS to the specified
            coordinate system. If transforms is provided, this is ignored.
        inverse: Whether to apply the inverse of the transformation.
        geometry_col: The name of the geometry column to transform. If None, the
            active geometry column will be used.
        max_segment_length: If not None, the maximum length of segments to use
            when segmentizing the geometry before transformation. This can help
            improve the accuracy of nonlinear transformations.
        simplify_tolerance: If not None, the tolerance to use when simplifying
            the geometry after transformation.
        preserve_topology: Whether to preserve the topology of the geometry
            during simplification.
        copy: Whether to return a copy of the GeoDataFrame or modify in place.
        transforms: The transformation to apply.
    """
    transforms = _validate_transforms(
        gdf, coordinate_system=coordinate_system, transforms=transforms
    )

    if copy:
        gdf = gdf.copy()

    geometry_col = geometry_col or gdf.geometry.name
    geom = gdf[geometry_col]

    mask = geom.notna() & ~geom.is_empty

    if not mask.any():
        return gdf

    transformed = apply_transforms_to_geometry(
        geom.loc[mask].array,
        transforms=transforms,
        inverse=inverse,
        max_segment_length=max_segment_length,
        simplify_tolerance=simplify_tolerance,
        preserve_topology=preserve_topology,
    )

    gdf.loc[mask, geometry_col] = transformed

    return gdf


def _apply_transforms_to_partition(
    df: pd.DataFrame,
    transforms: BaseTransformation,
    *,
    inverse=False,
    x_col: str = "x",
    y_col: str = "y",
) -> pd.DataFrame:
    """Apply transforms to a partition of a Dask DataFrame in-place."""
    out = df.copy()

    y_t, x_t = apply_transforms_to_points(
        out[y_col].to_numpy(),
        out[x_col].to_numpy(),
        transforms,
        inverse=inverse,
    )

    out[y_col] = np.asarray(y_t)
    out[x_col] = np.asarray(x_t)

    return out


def apply_transforms_to_dask_dataframe(
    ddf: dd.DataFrame,
    coordinate_system: str | None = None,
    *,
    inverse=False,
    x_col: str = "x",
    y_col: str = "y",
    transforms: BaseTransformation | None = None,
) -> dd.DataFrame:
    """Apply transforms to points in a Dask DataFrame.

    Applies the specified transformation to the coordinates in the specified
    columns of the Dask DataFrame. The transformation can be specified either
    directly as a BaseTransformation or indirectly via a coordinate system
    lookup. The transformation is applied to each partition of the Dask
    DataFrame using map_partitions.

    We pass the full column set to map_partitions to avoid splitting the
    coordinate columns, but this may lead to performance issues if the
    DataFrame is very wide. If this becomes a bottleneck, we can consider
    splitting the coordinate columns off, applying the transformation,
    and then merging back in (similar to spatialdata).

    Args:
        ddf: The Dask DataFrame to transform. Must contain columns specified by
            x_col and y_col.
        coordinate_system: An optional coordinate system to look up
            the transformation from the DataFrame's current CRS to the
            specified coordinate system. If transforms is provided,
            this is ignored.
        inverse: Whether to apply the inverse of the transformation.
        x_col: The name of the column containing x-coordinates.
        y_col: The name of the column containing y-coordinates.
        transforms: The transformation to apply.
    """
    transforms = _validate_transforms(
        ddf, coordinate_system=coordinate_system, transforms=transforms
    )
    # pylint: disable=protected-access
    meta = ddf._meta.copy()  # noqa: SLF001 (preserve metadata)
    #
    return ddf.map_partitions(
        _apply_transforms_to_partition,
        transforms=transforms,
        inverse=inverse,
        x_col=x_col,
        y_col=y_col,
        meta=meta,
    )
