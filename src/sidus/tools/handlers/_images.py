"""Access and utility functions for working with images.

Most methods access images from the xarray.DataTree and xarray.DataArray
format from SpatialData instances.
"""

from collections.abc import Sequence

from spatialdata import SpatialData
from spatialdata.models import Image2DModel
from spatialdata.transformations import Identity
from xarray import DataArray, DataTree

from sidus.shared._constants import (
    DCONST,
    MIFCONST,
    SpatialCONST,
    SpatialDataCONST,
    TransformCONST,
)
from sidus.shared._constants.pkgconst import SpatialImageCONST
from sidus.shared._types import BBoxInputType
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._rasters import RasterHandler
from sidus.utils._spatial import BBox


def add_image(sdata: SpatialData, image: DataArray | DataTree, label: str, **kwargs) -> None:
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
        TransformCONST.TRANSFORMATIONS,
        {SpatialImageCONST.SCALE0: Identity(), SpatialDataCONST.GLOBAL_CS: Identity()},
    )
    if not isinstance(image, DataArray):
        kwargs.setdefault(SpatialCONST.DIMS, SpatialCONST.IMAGE_DIMS_2D)
    #
    sdata.images[label] = Image2DModel.parse(image, **kwargs)


class ImageHandler(RasterHandler):
    """Handle the image when needed, mainly used by plotting methods."""

    element_type = DataElementType.IMAGES
    RASTER_INTERP = DCONST.IMAGE_INTERP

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
        #
        element = self._raster_at_scale(element_id, scale)
        if "c" not in element.dims:
            return element
        #
        channels = self.get_attr(MIFCONST.CHANNELS, channels, element_id=element_id)
        use_af = self.get_attr(MIFCONST.USE_AUTOFLUORESCENCE, element_id=element_id)
        #
        if channels is None:
            if use_af:
                return element
            channels = [
                c for c in element.coords[SpatialCONST.C].values if MIFCONST.AF not in str(c)
            ]
            if len(channels) == element.sizes[SpatialCONST.C]:
                return element
        #
        channels = [channels] if isinstance(channels, str | int) else channels
        #
        if not isinstance(channels, list | tuple):
            msg = (
                f"Channels must be an int, string, or list of ints or "
                f"strings. Got {channels} of type {type(channels)}."
            )
            raise TypeError(msg)
        if all(isinstance(c, int) for c in channels):
            return element.isel(c=channels)
        if all(isinstance(c, str) for c in channels):
            return element.sel(c=channels)
        msg = (
            "Channels must be integer(s) or string(s). Got "
            f"{channels} of types {[type(c) for c in channels]}"
        )
        raise TypeError(msg)

    def _transform_raster(
        self,
        element_id: str,
        *,
        channels: str | int | Sequence[str | int] | None = None,
        scale: str | int | None = None,
        **kwargs,
    ) -> DataArray:
        """Return the image's selected channels at ``scale``, transformed and cropped."""
        image = self._image_from_channels(element_id, channels, scale)
        return self._transform_and_crop(image, element_id, **kwargs)

    def query(
        self,
        element_id: str | None = None,
        channels: str | int | Sequence[str | int] | None = None,
        scale: str | int | None = None,
        coordinate_system: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        **kwargs,
    ) -> DataArray | DataTree | dict[str, DataArray | DataTree]:
        """Select the image elements, transformed into the target coordinate system.

        Args:
            element_id: The image element to select. When omitted, every element the
                handler was resolved to is selected.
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
            The transformed image for ``element_id``, or a dict of transformed images
            keyed by element id when no element is named. A multiscale element with no
            scale given or set on the handler is returned as a :class:`~xarray.DataTree`
            with every scale transformed.

        Raises:
            ValueError: If ``element_id`` is not one of the handler's elements.
        """
        return self._query_rasters(
            element_id,
            scale=scale,
            coordinate_system=coordinate_system,
            bbox=bbox,
            channels=channels,
            **kwargs,
        )
