"""
Utilities for parsing and applying transformations.
"""

from collections.abc import Mapping
from typing import Sequence

from xarray import DataArray

from sidus.tools.sdata_utils._images import ImageProperties


def _get_spatial_axes(
    axes: Sequence[Mapping], use_spatial_axes: bool = True
) -> list[Mapping]:
    if not use_spatial_axes:
        return list(axes)

    spatial_axes = [axis for axis in axes if axis.get("type") == "space"]
    #
    if not spatial_axes:
        spatial_axes = [axis for axis in axes if axis.get("name") != "c"]
    #
    if not spatial_axes:
        return axes
    #
    return spatial_axes


def _spatial_indices(
    axes: Sequence[Mapping], spatial_axes: Sequence[Mapping] = None
) -> list[int]:
    if spatial_axes is None:
        spatial_axes = _get_spatial_axes(axes)
    spatial_names = {axis.get("name") for axis in spatial_axes}
    return [
        i for i, axis in enumerate(axes) if axis.get("name") in spatial_names
    ]


def _transform_from_xarray(image: DataArray) -> dict:
    """
    Get the transformation from a spatial image.

    Args:
        image: The spatial image.
    """
    properties = ImageProperties.from_spatial_image(image)
    prop_dict = properties.as_dict
    #
    transformations = []
    #
    if prop_dict["spacing"] != [1.0] * properties.ndim:
        transform = {
            "type": "scale",
            "scale": [properties.spacing[i] for i in range(properties.ndim)],
        }
        transformations.append(transform)
    #
    if prop_dict["origin"] != [0.5] * properties.ndim:
        transform = {
            "type": "translation",
            "translation": [
                properties.origin[i] for i in range(properties.ndim)
            ],
        }
        transformations.append(transform)
    #
    if not transformations:
        return {"type": "identity"}
    if len(transformations) > 1:
        return {
            "type": "sequence",
            "transformations": transformations,
        }
    return transformations[0]
