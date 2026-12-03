"""The handler base shared by the raster element types: images and label images."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
from spatialdata.transformations import Identity
from spatialdata.transformations._utils import _set_transformations
from xarray import DataArray, DataTree

from sidus.shared._constants import SpatialCONST
from sidus.shared._constants.pkgconst import SpatialImageCONST
from sidus.shared._types import BBoxInputType
from sidus.tools.apply_transforms import ApplyTransformsToImages, apply_transforms_to_points
from sidus.tools.elements._types import UpdateScope
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.utils._images import ImageProperties, _validate_image_scale
from sidus.utils._spatial import BBox, _get_bbox_edges


class RasterHandler(DataHandlerBase):
    """Shared access for the raster element types.

    Owns the scale lookup, the raster properties, the bounds inferred from the raster's own
    extent, the transform-and-crop step, and the query loop over elements and scales. A leaf
    sets ``IMAGE_INTERP``, the sampling default a caller's ``image_interp`` is merged over,
    and may narrow the raster at a scale in :meth:`~.RasterHandler._select_raster`.
    """

    IMAGE_INTERP: ClassVar[Mapping[str, Any]]

    def _image_at_scale(
        self, element_id: str | None = None, scale: str | int | None = None
    ) -> DataArray:
        """Get the full size image at the selected scale.

        Args:
            element_id: The element id to use. If None, will use the first
                element if only one is available, otherwise will raise an
                error. Can also be a DataArray or DataTree, in which case
                it will be returned directly.
            scale: The scale to use. If None, will use the default scale if
                available, otherwise will raise an error.
        """
        element = self.get_element(element_id)
        scale = self.get_scale(element_id, scale)
        scale = _validate_image_scale(element, scale)
        return element if scale is None else element[scale][SpatialImageCONST.IMAGE_KEY]

    def _get_image_properties(self, element_id: str | None = None) -> ImageProperties:
        """Get the image properties for the image at the selected scale.

        Args:
            element_id: The element id to use. If None, will use the first
                element if only one is available, otherwise will raise an
                error. Can also be a DataArray or DataTree, in which case
                it will be returned directly.
        """
        element = self.get_element(element_id)
        return ImageProperties.from_spatial_image(element)

    def _infer_output_bbox(
        self,
        element_id: str | None = None,
        properties: ImageProperties | None = None,
        coordinate_system: str | None = None,
        min_samples: int = 32,
        max_samples: int = 256,
    ) -> BBox:
        """Infer output domain by forward-transforming edge-sampled bounds.

        Results in a tight-fitting output domain that preserves the input
        spacing.

        Returns:
            BBox in the output coordinate system with edges aligned to the
            input pixel boundaries.
        """
        if properties is None:
            properties = self._get_image_properties(element_id)
        #
        y_edges, x_edges = _get_bbox_edges(min_samples, max_samples, properties)
        transforms = self.get_transformation(element_id, coordinate_system)
        y_trans, x_trans = apply_transforms_to_points(
            y_edges, x_edges, transforms=transforms, inverse=False
        )
        #
        mins = np.array([np.min(y_trans), np.min(x_trans)], dtype=np.float64)
        maxs = np.array([np.max(y_trans), np.max(x_trans)], dtype=np.float64)
        #
        return BBox(ymin=mins[0], xmin=mins[1], ymax=maxs[0], xmax=maxs[1])

    def _set_default_bounds(self, element_id: str | None = None) -> None:
        #
        if element_id is None:
            self._set_spatial_extent()
            return
        #
        image = self._image_at_scale(element_id, scale=SpatialImageCONST.SCALE0)
        properties = ImageProperties.from_spatial_image(image)
        #
        bbox = self._infer_output_bbox(element_id, properties)
        self.set_attrs(element_id, bounds=bbox, scope=UpdateScope.ELEMENT)

    def _select_raster(self, element_id: str, scale: str | int | None = None) -> DataArray:
        """Return the raster at ``scale``; a leaf adds the selection keywords it narrows by."""
        return self._image_at_scale(element_id, scale)

    def _transform_image(
        self,
        element_id: str,
        *,
        scale: str | int | None = None,
        coordinate_system: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        scope: UpdateScope | str | None = None,
        selection: Mapping[str, Any] = MappingProxyType({}),
        image_interp: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ) -> DataArray:
        """Crop the selected raster to ``bbox``, resampled into ``coordinate_system``."""
        element = self._select_raster(element_id, scale, **selection)
        properties = ImageProperties.from_spatial_image(element)
        #
        bbox = self.get_bounds(element_id, bbox, scope)
        #
        output_shape, output_origin = bbox.to_output_domain(properties.spacing)
        transforms = self.get_transformation(element_id, coordinate_system, scope)
        #
        if isinstance(transforms, Identity):
            if properties.shape == output_shape:
                return element
            return element.sel(y=slice(bbox.ymin, bbox.ymax), x=slice(bbox.xmin, bbox.xmax))
        #
        transformer = ApplyTransformsToImages(
            image=element,
            transforms=transforms,
            output_shape=output_shape,
            output_origin=output_origin,
            inverse=True,
            image_interp={**self.IMAGE_INTERP, **image_interp},
            **kwargs,
        )
        return transformer.transformed_xarray()

    def _query_rasters(
        self,
        element_id: str | None = None,
        *,
        scale: str | int | None = None,
        coordinate_system: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        selection: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ) -> DataArray | DataTree | dict[str, DataArray | DataTree]:
        """Return the transformed raster, multiscale tree, or dict keyed by element id.

        ``selection`` holds the leaf's keywords for :meth:`~.RasterHandler._select_raster`;
        the rest are forwarded to the transform step.
        """
        if element_id is None:
            return {
                eid: self._query_rasters(
                    eid,
                    scale=scale,
                    coordinate_system=coordinate_system,
                    bbox=bbox,
                    selection=selection,
                    **kwargs,
                )
                for eid in self.element_ids()
            }
        #
        element = self.get_element(element_id)
        scale = self.get_scale(element_id, scale)
        # Apply lazily using the dask tiling path; compute optionally.
        if isinstance(element, DataTree) and scale is None:
            #
            out_levels: dict[str, Any] = {}
            for sc in element.groups:
                if sc == SpatialCONST.DATATREE_SEPARATOR:
                    continue
                out_img = self._transform_image(
                    element_id,
                    scale=sc,
                    coordinate_system=coordinate_system,
                    bbox=bbox,
                    selection=selection,
                    **kwargs,
                )
                out_levels[sc] = out_img.to_dataset(
                    name=SpatialImageCONST.IMAGE_KEY, promote_attrs=True
                )
            #
            out_img = DataTree.from_dict(out_levels)
        else:
            out_img = self._transform_image(
                element_id,
                scale=scale,
                coordinate_system=coordinate_system,
                bbox=bbox,
                selection=selection,
                **kwargs,
            )
        #
        coordinate_system = self.get_coordinate_system(element_id, coordinate_system)
        _set_transformations(out_img, {coordinate_system: Identity()})
        #
        return out_img
