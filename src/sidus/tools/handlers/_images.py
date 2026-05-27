"""Access and utility functions for working with images.

Most methods access images from the xarray.DataTree and xarray.DataArray
format from SpatialData instances.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from spatialdata import SpatialData
from spatialdata.models import Image2DModel
from spatialdata.transformations import (
    BaseTransformation,
    Identity,
    get_transformation,
)
from spatialdata.transformations._utils import _set_transformations
from xarray import DataArray, DataTree

from sidus.shared._constants import SpatialDataCONST
from sidus.tools.apply_transforms import (
    ApplyTransformsToImages,
    apply_transforms_to_points,
)
from sidus.tools.elements._elements import DataElementType, UpdateScope
from sidus.tools.handlers._handler_base import DataHandlerBase
from sidus.tools.image_utils import ImageProperties, _validate_image_scale
from sidus.tools.sdata_utils import BBox


def add_image(
    sdata: SpatialData, image: DataArray | DataTree, label: str, **kwargs
):
    """Add an image to the `sdata` setting default coordinate systems and dims.

    This is useful for adding altered images to the object.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        image: The image to add.
        label: The label to use for the image in the
            :class:`~spatialdata.SpatialData`.
        **kwargs: Keyword arguments passed to
            :meth:`spatialdata.models.Image2DModel.parse`.
    """
    #
    kwargs = dict(kwargs)
    kwargs.setdefault(
        "transformations",
        {
            SpatialDataCONST.SCALE0: Identity(),
            SpatialDataCONST.GLOBAL_CS: Identity(),
        },
    )
    if not isinstance(image, DataArray):
        kwargs.setdefault("dims", SpatialDataCONST.DEF_IMAGE_DIMS)
    #
    sdata.images[label] = Image2DModel.parse(image, **kwargs)


def _get_bbox_edges(min_samples: int, max_samples: int, props: ImageProperties):
    """Get edge points of the input image bounding box in physical space."""
    #
    bbox = props.bbox_physical
    #
    edge_min = bbox[:, 0]
    edge_max = bbox[:, 1]
    #
    n_samples = np.clip(
        int(np.sqrt(props.shape[0] * props.shape[1])),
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


class ImageHandler(DataHandlerBase):
    """Handle the image when needed, mainly used by plotting methods."""

    element_type = DataElementType.IMAGES

    def _image_at_scale(
        self,
        element_id: str | None = None,
        scale: str | int | None = None,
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
        return element if scale is None else element[scale]["image"]

    def _get_image_properties(
        self, element_id: str | None = None
    ) -> ImageProperties:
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
        transforms = self.get_transformation(
            element_id=element_id, coordinate_system=coordinate_system
        )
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
        image = self._image_at_scale(element_id, scale="scale0")
        properties = ImageProperties.from_spatial_image(image)
        #
        bbox = self._infer_output_bbox(element_id, properties)
        self.set_attrs(element_id, bounds=bbox, scope=UpdateScope.ELEMENT)

    def _image_from_channels(
        self,
        element_id: str | None = None,
        channels: str | int | Sequence[str | int] | None = None,
        scale: str | int | None = None,
    ) -> DataArray:
        """Get the image with only the selected channels.

        Args:
            element_id: The resolved image element identifier.
            channels: The channels to select. If None, will use all channels.
                Can be a string, an int, or a list of strings or ints.
            scale: The image scale level to resolve before channel selection.
        """
        channels = self.get_attr("channels", channels, element_id=element_id)
        #
        element = self._image_at_scale(element_id, scale)
        #
        if channels is None:
            return element
        #
        channels = [channels] if isinstance(channels, str | int) else channels
        #
        if not isinstance(channels, list | tuple):
            raise ValueError(
                f"Channels must be an int, string, or list of ints or "
                f"strings. Got {channels} of type {type(channels)}."
            )
        if all(isinstance(c, int) for c in channels):
            return element.isel(c=channels)
        if all(isinstance(c, str) for c in channels):
            return element.sel(c=channels)
        raise ValueError(
            "Channels must be integer(s) or string(s). Got "
            f"{channels} of types {[type(c) for c in channels]}"
        )

    def _transform_image(
        self,
        element_id: str | None = None,
        channels: str | int | Sequence[str | int] | None = None,
        scale: str | int | None = None,
        coordinate_system: str | None = None,
        bbox: BBox | None = None,
        scope: UpdateScope | str = UpdateScope.BOTH,
        **kwargs,
    ) -> DataArray:
        """Apply transformations to the image element."""
        element = self._image_from_channels(element_id, channels, scale)
        properties = ImageProperties.from_spatial_image(element)
        #
        bbox = self.get_bounds(element_id, bbox, scope)
        #
        output_shape, output_origin = bbox.to_output_domain(properties.spacing)
        transforms = self.get_transformation(element_id, coordinate_system)
        #
        if isinstance(transforms, Identity):
            if properties.shape == output_shape:
                return element
            return element.sel(
                y=slice(bbox.ymin, bbox.ymax), x=slice(bbox.xmin, bbox.xmax)
            )
        #
        transformer = ApplyTransformsToImages(
            image=element,
            transforms=transforms,
            output_shape=output_shape,
            output_origin=output_origin,
            inverse=True,
            # image_interp={"cval": 255},
            **kwargs,
        )
        return transformer.transformed_xarray()

    def get_transformation(
        self,
        element_id: str | None = None,
        coordinate_system: str | None = None,
        element: DataArray | None = None,
    ) -> BaseTransformation:
        """Get the transformations for the image element.

        Args:
            element_id: The element id for the image. This can be a
                string, a list of strings, or a :class:`~xarray.DataArray`
                containing the image data with an index that matches the
                element id.
            coordinate_system: Target coordinate system for lookup.
            element: Optional pre-resolved image element.

        Returns:
            The transformations for the image element.
        """
        if element is None:
            element = self.get_element(element_id)
        coordinate_system = self.get_attr(
            "coordinate_system", coordinate_system, element_id=element_id
        )
        if coordinate_system is None:
            return Identity()
        return get_transformation(element, coordinate_system)

    def get_image(
        self,
        element_id: str | None = None,
        channels: str | int | Sequence[str | int] | None = None,
        scale: str | int | None = None,
        coordinate_system: str | None = None,
        bbox: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
            | bool
        ) = None,
        **kwargs,
    ):
        """Apply transformations to the image element.

        Args:
            element_id: The element id for the image. This can be a
                string, a list of strings, or a :class:`~xarray.DataArray`
                containing the image data with an index that matches the
                element id.
            channels: The channels to select from the image.
            scale: The scale at which to retrieve the image.
            coordinate_system: Target coordinate system for transforms.
            transforms: The transformations to apply. Should be in the
                in physical coordinate system for the output image. If
                None, it will be determined from the context
                coordinate system.
            inverse: Whether to apply inverse transforms.
            compute: If True, compute the result and return in-memory arrays.
                If False, return dask-backed graphs (when possible).
            displacement_interp: Interpolation kwargs for displacement fields.
            image_interp: Interpolation kwargs for image sampling.
            bbox: The bounding box to use for the output image. If None, it
                will be inferred from forward-transforming the input image
                bounds.
            output_chunks: Output tile chunking (pixels).
            output_mask: Optional mask for output tile coverage filtering.
            input_mask: Optional mask for input tile coverage filtering.
            overlap: Tile overlap (fraction or pixels).
            min_coverage: Minimum tile mask coverage to keep.
            **kwargs: Additional interpolation and tiling keyword arguments
                forwarded to
                :class:`~sidus.tools.apply_transforms.ApplyTransformsToImages`.

        Returns:
            The transformed image element.
        """
        #
        element = self.get_element(element_id)
        # Apply lazily using the dask tiling path; compute optionally.
        if isinstance(element, DataTree) and scale is None:
            #
            out_levels: dict[str, Any] = {}
            for sc in element.groups:
                if sc == "/":
                    continue
                out_img = self._transform_image(
                    element_id, channels, sc, coordinate_system, bbox, **kwargs
                )
                out_levels[sc] = out_img.to_dataset(name="image")
            #
            out_img = DataTree.from_dict(out_levels)
        else:
            out_img = self._transform_image(
                element_id, channels, scale, coordinate_system, bbox, **kwargs
            )
        #
        coordinate_system = self.get_attr(
            "coordinate_system", coordinate_system, element_id=element_id
        )
        _set_transformations(out_img, {coordinate_system: Identity()})
        #
        return out_img
