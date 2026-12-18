"""Access and utility functions for working with images.

Most methods access images from the xarray.DataTree and xarray.DataArray
format from SpatialData instances.
"""

from collections.abc import Sequence

from spatialdata import SpatialData
from spatialdata.models import Image2DModel
from spatialdata.transformations import Identity
from xarray import DataArray, DataTree

from sidus.logging.exceptions import ImageChannelError
from sidus.shared._constants import (
    MIFCONST,
    SpatialCONST,
    SpatialDataCONST,
    TransformCONST,
)
from sidus.shared._constants.pkgconst import SpatialImageCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._rasters import RasterHandler
from sidus.utils._spatial import BBox


def add_image(sdata: SpatialData, image: DataArray | DataTree, label: str, **kwargs) -> None:
    """Add an image to the `sdata` setting default coordinate systems and dims.

    This is useful for adding altered images to the object.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to load data into.
        image: The image to add.
        label: The label to use for the image in the :class:`~spatialdata.SpatialData`.
        **kwargs: Keyword arguments passed to :meth:`spatialdata.models.Image2DModel.parse`.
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
    """Select image elements and read them transformed into a coordinate system.

    Get a handler from the ``images`` attribute of an :class:`~.ElementHandler`.

    Examples:
        .. code-block:: python

            from sidus.tools.handlers import get_element_handler

            handler = get_element_handler(sdata, "pt15", images="image")
            image = handler.images.query(coordinate_system="global")
    """

    element_type = DataElementType.IMAGES

    def _image_from_channels(
        self,
        element_id: str | None = None,
        channels: str | int | Sequence[str | int] | None = None,
        scale: str | int | None = None,
    ) -> DataArray:
        """Get the image with only the selected channels.

        Args:
            element_id: The resolved image element identifier.
            channels: The channels to select. If None, the element's configured channels,
                else all but the autofluorescence channels unless ``use_autofluorescence``
                is set.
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
            c_values = element.coords[SpatialCONST.C].values.tolist()
            if missing := [c for c in channels if c not in c_values]:
                raise ImageChannelError(missing, c_values)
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

    @_docstring.interpd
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
            element_id: The image element to select. When omitted, every element the handler
                was resolved to is selected.
            channels: The channels to select from the image. Integers select by position
                and strings by the image's ``c`` coordinate value; a sequence holds only one of
                the two. When omitted, the image's configured channels are used, else every
                channel except the autofluorescence ones unless the image request sets
                ``use_autofluorescence``.
            %{raster_scale}s
            %{raster_coordinate_system}s
            %{raster_bbox}s
            %{raster_kwargs}s

        Returns:
            %{raster_returns}s

        Raises:
            ValueError: If ``element_id`` is not one of the handler's elements.
            ImageChannelError: If a channel name is not among the image's ``c`` values.
            TypeError: If ``channels`` is not an int, a string, or a sequence of only ints or
                only strings.

        Examples:
            .. code-block:: python

                from sidus.tools.handlers import get_element_handler

                handler = get_element_handler(sdata, "pt15", images="image")
                image = handler.images.query(channels=[0, 1], coordinate_system="global")
        """
        return self._query_rasters(
            element_id,
            scale=scale,
            coordinate_system=coordinate_system,
            bbox=bbox,
            channels=channels,
            **kwargs,
        )
