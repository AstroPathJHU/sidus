"""sidus.tools.transforms.apply_transforms

This module contains legacy transform application utilities plus a newer
SpatialData-oriented entrypoint that resolves image elements via Sidus
handlers and retrieves transforms via SpatialData coordinate systems.
"""

from collections.abc import Mapping
from dataclasses import dataclass, asdict
from types import MappingProxyType
from typing import Any, Optional, Union

from dask import delayed
import dask.array as da
import numpy as np
from scipy.ndimage import map_coordinates
from spatialdata.transformations import get_transformation
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import (
    BaseTransformation,
    Identity,
    Sequence,
    Scale,
)
from spatial_image import to_spatial_image
from xarray import DataArray, DataTree

from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.shared._spatialdata_patch import Displacements, Bijection
from sidus.tools.image_utils import _get_image_mask_from_datatree
from sidus.tools.sdata_utils._accessors import ElementHandler
from sidus.tools.sdata_utils._images import ImageProperties
from sidus.tools._image_grid import make_image_grid_2d
from sidus.tools._utils import _as_2d


@dataclass
class TransformInterpolationArgs:
    """Container for transform interpolation keyword arguments."""

    order: int = 1
    mode: str = "constant"
    cval: Union[int, float] = 0
    prefilter: bool = True


class ApplyTransforms:
    """
    Class for applying transforms to points and images.

    Args:
        transforms: List of transforms or paths to apply.
        inverse: Whether to apply the inverse transformation.
        displacement_interp: kwargs for :func:`scipy.ndimage.map_coordinates`
            when interpolating displacement fields.
    """

    def __init__(
        self,
        transforms: BaseTransformation,
        inverse: bool = False,
        displacement_interp: Mapping[str, Any] = MappingProxyType({}),
    ):
        self.transforms = transforms
        self.inverse = inverse
        # self._units = units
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

    def _resolve_transform(self, inverse: Optional[bool] = None):
        #
        inverse = self.inverse if inverse is None else inverse
        #
        if inverse:
            #
            if isinstance(self.transforms, Displacements):
                raise ValueError(
                    "Cannot invert a displacement field transform."
                )
            #
            if isinstance(self.transforms, Sequence) and any(
                isinstance(t, Displacements)
                for t in self.transforms.transformations
            ):
                raise ValueError(
                    "Cannot invert a sequence of transforms that includes "
                    "a displacement field transform."
                )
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
        invert: bool = False,
    ):
        """
        Apply an affine transform to the input data.
        """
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
        self, coords: np.ndarray, displacement_field: Displacements
    ):
        """
        Apply a displacement field to the input data.
        """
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
        tform: Union[BaseTransformation, Displacements],
    ) -> np.ndarray:
        """
        Apply a single transform to the input points.
        """
        if isinstance(tform, Displacements):
            return self._apply_displacement_field_to_points(coords, tform)
        if isinstance(tform, BaseTransformation):
            return self._apply_affine_transform_to_points(coords, tform)
        raise TypeError(
            "Unsupported transform type in apply transforms: "
            f"{type(tform).__name__!r}"
        )

    def apply_transforms_to_points(
        self, y, x, inverse: Optional[bool] = None
    ) -> np.ndarray:
        """
        Apply a series of transforms to the input points.

        Args:
            y: The y-coordinates to transform.
            x: The x-coordinates to transform.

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
    """
    Apply a series of transforms to the input points.

    Args:
        y: The y-coordinates to transform.
        x: The x-coordinates to transform.
        %(ApplyTransforms:args)s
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
    """
    Apply a series of transforms to the input image.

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
    if image.ndim == 3:
        #
        ndims = image.shape[0]
        out_image = np.empty((ndims,) + output_shape, dtype=np.float64)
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
    """
    Class for applying transforms to images.

    Args:
        image: The image to transform.
        %(ApplyTransforms:args)s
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
        output_shape: Optional[tuple[int, int]] = None,
        output_origin: Optional[tuple[float, float]] = None,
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
            raise NotImplementedError(
                "ApplyTransformsToImages expects a single-scale DataArray. "
                "For multiscale, use the SpatialData entrypoints below."
            )
        #
        if self._image.ndim < 2 or self._image.ndim > 3:
            raise ValueError(
                "Unsupported image shape. Must be 2D or 3D with "
                f"channel dimension. Got shape {self._image.shape}."
            )
        #
        self._properties = ImageProperties.from_spatial_image(self._image)

    def _get_bbox_edges(self, min_samples: int, max_samples: int):
        """Get edge points of the input image bounding box."""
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
        """Infer output domain by forward-transforming edge-sampled bounds."""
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
        output_chunks = np.asarray(output_chunks) * self._properties.spacing
        output_domain = np.asarray(self.output_shape) * self._properties.spacing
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
        input_shape = self._image.shape[-2:] * self._properties.spacing
        #
        mask = _get_image_mask_from_datatree(image, mask)
        #
        block_corners = self._output_grid.overlaps
        original_corners = np.array_split(
            np.reshape(block_corners, (-1, 4)), 2, axis=1
        )
        #
        y_corners = np.reshape(np.repeat(original_corners[0], 2, axis=1), -1)
        x_corners = np.reshape(np.tile(original_corners[1], (1, 2)), -1)
        #
        new_corners = self.apply_transforms_to_points(y_corners, x_corners)
        #
        new_corners = np.reshape(new_corners[0], (-1, 4)), np.reshape(
            new_corners[1], (-1, 4)
        )
        #
        aabb_array = (
            np.min(new_corners[0], axis=1),
            np.max(new_corners[0], axis=1),
            np.min(new_corners[1], axis=1),
            np.max(new_corners[1], axis=1),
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
        output_origin = self._output_grid.tile(iy, ix).core_origin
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
        bkg = self._displacement_interp.get("cval")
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
        if self._image.ndim == 3:
            output_shape = (self._image.shape[0],) + output_shape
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
            row_tiles = []
            for ix in range(self._output_grid.grid_shape[1]):
                row_tiles.append(self._delayed_tile(iy, ix))
            tiles.append(row_tiles)
        #
        return da.block(tiles)

    def transformed_xarray(self):
        """Get transformed xarray image."""
        #
        out_image = self.transformed_dask_array()
        #
        scale = dict(zip(["y", "x"], self._properties.spacing))
        origin = dict(zip(["y", "x"], self.output_origin))
        #
        if out_image.ndim == 2:
            dims = ("y", "x")
        else:
            dims = ("c", "y", "x")
        #
        image = to_spatial_image(
            out_image, dims=dims, scale=scale, translation=origin
        )
        image.attrs["transform"] = {
            "global": Scale(self._properties.spacing[:2], ("y", "x"))
        }
        return image


@_docstring.interpd
def apply_transforms_to_image(
    data, coordinate_system: str, image_element_id: str = None, **kwargs
) -> Union[DataArray, DataTree]:
    """Apply SpatialData transforms to a resolved image element.

    This is the SpatialData-oriented v1 API:
    - selection is performed via Sidus handlers
    - only images are supported (non-image elements raise NotImplementedError)
    - linear transforms are converted to 3x3 affines (2D only)
    - displacement transforms reuse the legacy displacement interpolation
    - multiscale images are transformed lazily at every level

    Args:
        data: SpatialData-like input (SpatialData, DataArray, or DataTree).
        image_element_id: The element id (or direct element) to resolve.
        coordinate_system: The output coordinate system.
        inverse: Whether to apply inverse transforms.
        compute: If True, compute the result and return in-memory arrays.
            If False, return dask-backed graphs (when possible).
        displacement_interp: Interpolation kwargs for displacement fields.
        image_interp: Interpolation kwargs for image sampling.
        output_shape: Output shape in pixels (y, x).
        output_origin: Output physical-space origin (y, x).
        output_chunks: Output tile chunking (pixels).
        output_mask: Optional mask for output tile coverage filtering.
        input_mask: Optional mask for input tile coverage filtering.
        overlap: Tile overlap (fraction or pixels).
        min_coverage: Minimum tile mask coverage to keep.

    Returns:
        A transformed image element as a DataArray or multiscale DataTree.
    """

    # Resolve element across types so we can explicitly error for non-images.
    ehandler = ElementHandler(
        data,
        images_element_id=image_element_id,
        coordinate_system=coordinate_system,
        element_type="images",
    )
    element = ehandler.sdata[ehandler.elements[0]]
    #
    transforms = get_transformation(element, coordinate_system)

    # Apply lazily using the dask tiling path; compute optionally.
    if isinstance(element, DataTree):
        out_levels: dict[str, Any] = {}
        for group in element.groups:
            if group == "/":
                continue
            img_level = element[group]["image"]
            transformer = ApplyTransformsToImages(
                img_level, transforms=transforms, **kwargs
            )
            out_img = transformer.transformed_xarray()
            out_levels[group] = out_img.to_dataset(name="image")
        out_tree = DataTree.from_dict(out_levels)
        _set_transformations(out_tree, {coordinate_system: Identity()})
        return out_tree

    transformer = ApplyTransformsToImages(
        element, transforms=transforms, **kwargs
    )
    out_img = transformer.transformed_xarray()
    _set_transformations(out_img, {coordinate_system: Identity()})
    return out_img
