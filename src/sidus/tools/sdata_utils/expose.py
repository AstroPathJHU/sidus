"""
Expose some of the elements from the module.
"""

from .accessors import ImageHandler


def crop_xarray_image(*args, **kwargs):
    """
    Retrieve an image crop from a :class:`~spatialdata.SpatialData` dask image.

    Args:
        img: The image element from a SpatialData instance to crop.
        coordinate_system: The coordinate system to use. If None, it will be
            set to "global" if it exists in the SpatialData instance, or to the
            first coordinate system in the list of coordinate systems.
        bb: The bounding box to use (xmin, ymin, xmax, ymax). If None, it will
            be set to the extent of the element in the specified coordinate
            system.
        scale: Specify a scale to use. Defaults to None and auto generates the
            best scale to use based on viewport size and optimal image size
            of 1024x1024.
        h: The height of the view port (defaults to 3)
        w: The width of the view port (defaults to 3)
        dpi: The dpi of the view port (defaults to 300)

    Returns:
        A Dask array of the image cropped to the bounding box.
    """
    return ImageHandler(*args, **kwargs).cropped_image
