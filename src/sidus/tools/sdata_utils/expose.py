"""
Expose some of the elements from the module.
"""

from .accessors import ImageHandler


def crop_xarray_image(*args, **kwargs):
    """
    Crop an image from a :class:`~spatialdata.SpatialData` dask image.

    Args:
        sdata: :class:`~spatialdata.SpatialData` object
        element_id: name of element in sdata to crop
        bb: The bounding box to get (xmin, ymin, xmax, ymax).
            Defaults to None to get the whole image.
        scale: Specify a scale to use. Defaults to None and auto generates the
            best scale to use based on viewport size and optimal image size
            of 1024x1024.
        h: The height of the view port (defaults to 3)
        w: The width of the view port (defaults to 3)
        dpi: The dpi of the view port (defaults to 300)
        default_coordinate_system: Base coordinate system for coordinates.
            Defaults to "scale0".

    Returns:
        A Dask array of the image

    .. seealso::

        :meth:`.ImageHandler.crop_image`
    """
    return ImageHandler(*args, **kwargs).crop_image()
