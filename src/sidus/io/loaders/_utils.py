"""utilities unique for loading the data"""

from spatialdata._io._utils import _get_transformations_from_ngff_dict
from spatialdata.transformations._utils import _set_transformations
from xarray import DataTree


from sidus.io.loaders._images import ImageInputTypes, read_image
from sidus.io.loaders._transforms import validate_transform_dict


def _read_as_spatialdata_image(image_path: ImageInputTypes, prefix=None):
    """
    Internal function to read images and convert them to SpatialData format.

    Args:
        image_path: The path to the image, which can be a string, Path,
            DataArray, or DataTree.
        prefix: Optional prefix to add to transformation names.
    """
    #
    image = read_image(image_path)
    #
    if isinstance(image, DataTree):
        ome_dict = image["scale0"].image.attrs.get("transform_dict")
        if ome_dict is None:
            ome_dict = validate_transform_dict(image["scale0"].image)
    else:
        ome_dict = image.attrs.get("transform_dict")
        if ome_dict is None:
            ome_dict = validate_transform_dict(image)
    # need to first check for displacement fields in any transformations
    # and store those separately since SpatialData does not yet support
    # displacement fields
    tforms = _get_transformations_from_ngff_dict(ome_dict)
    #
    if prefix is not None:
        new_tforms = {}
        for name, tform in tforms.items():
            if name == "global":
                new_name = prefix
            else:
                new_name = f"{prefix}_{name}"
            new_tforms[new_name] = tform
        tforms = new_tforms
    #
    _set_transformations(image, tforms)
    #
    return image
