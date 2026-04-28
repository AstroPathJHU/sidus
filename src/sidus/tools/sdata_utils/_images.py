"""
Access and utility functions for working with images.

Most methods access images from the xarray.DataTree and xarray.DataArray
format from SpatialData instances.
"""

from typing import Any, Optional, Union

from xarray import DataTree
from xarray.core.dataarray import DataArray

from sidus.shared._docs import _docstring
from sidus.tools.sdata_utils._accessors import ElementHandler
from sidus.tools.sdata_utils._utils import _get_scaled_bb, _bb_from_extent

ImageElementType = Union[str, DataArray, DataTree]


def _validate_image_scale(
    image: Union[DataTree, DataArray, list, tuple],
    scale: Union[str, int] = None,
) -> str:
    """
    Helper function to find a scale in multiscale image groups.

    Args:
        image: The image (DataArray or DataTree) to find the scale in.
            If DataArray, it will return None. Can also be a list of scales.
        scale: The scale to find. If None, it will return None.
    """
    if scale is None or not isinstance(image, (DataTree, list, tuple)):
        return None
    #
    if scale is None:
        raise ValueError(
            "Scale must be provided for multiscale images. "
            f"image has scales: {list(image.groups)}"
        )
    #
    if isinstance(image, (list, tuple)):
        groups = image
    else:
        groups = image.groups
    #
    x_str = str(scale)
    if x_str not in groups:
        x_str = "/scale" + str(scale)
    if x_str not in groups:
        x_str = "scale" + str(scale)
    if x_str not in groups:
        raise ValueError(
            f"scale {scale} not found in scales. Possible scales: {groups}"
        )
    return x_str


@_docstring.interpd
class ImageHandler(ElementHandler):
    """
    Handle the image when needed, mainly used by plotting methods.

    Args:
        data: The :class:`~spatialdata.SpatialData` instance,
            :class:`~xarray.DataTree`, or :class:`~xarray.DataArray`
            containing the image data.
        %(element_sampleid)s
        element_id: The element id for the image. This can be a
            string, a list of strings, or a :class:`~xarray.DataArray`
            containing the image data with an index that matches the
            element id.
        bb: The bounding box for the images. If None, it will be determined
            automatically based on the images and the coordinate system.
        %(element_coordinate_system)s
    """

    def __init__(
        self,
        *args,
        element_id: Optional[Union[str, list[str], DataArray, DataTree]] = None,
        bb: Union[tuple[int], list[int]] = None,
        scale: Optional[Union[str, int]] = None,
        **kwargs: Any,
    ):
        super().__init__(*args, images_element_id=element_id, **kwargs)
        #
        self.element_type = "images"
        self.bb = bb
        self.scale = scale

    @property
    def elements(self):
        """
        Get of (element_key, element) tuples for selected elements.
        """
        if self.element_type == "images":
            return self.edata.images
        if self.element_type == "labels":
            return self.edata.labels
        raise ValueError(f"Unsupported element type: {self.element_type}")

    @property
    def bb(self):
        """the bounding box (xmin, ymin, xmax, ymax)"""
        return self.__bb

    @bb.setter
    def bb(self, bb):
        #
        if not self.elements:
            self.__bb = bb
            return
        #
        if bb is None:
            element = next(iter(self.elements.values()))
            bb = _bb_from_extent(element, self.coordinate_system)
        #
        self.__bb = bb

    def get_element(
        self, element_id: Optional[ImageElementType] = None
    ) -> Optional[Union[DataArray, DataTree]]:
        """get the element to use for the image"""
        if isinstance(element_id, (DataTree, DataArray)):
            return element_id
        if element_id is None:
            if len(self.elements) == 1:
                return list(self.elements.values())[0]
            raise ValueError(
                "Multiple elements found. Please specify an element_id. "
                f"Available elements: {list(self.elements.keys())}"
            )
        if isinstance(element_id, str):
            if element_id not in self.elements:
                raise ValueError(
                    f"Element id {element_id} not found. Available elements: "
                    f"{list(self.elements.keys())}"
                )
            return self.elements[element_id]
        raise ValueError(f"Unsupported element id type: {type(element_id)}")

    def get_scale(
        self,
        element_id: Optional[ImageElementType] = None,
        scale: Optional[Union[str, int]] = None,
    ) -> Optional[str]:
        """the scale to use for the image from the datatree"""
        element = self.get_element(element_id)
        scale = scale if scale is not None else self.scale
        return _validate_image_scale(element, scale)

    def image_at_scale(
        self,
        element_id: Optional[ImageElementType] = None,
        scale: Optional[Union[str, int]] = None,
    ) -> DataArray:
        """
        Get the full size image at the selected scale
        """
        element = self.get_element(element_id)
        scale = self.get_scale(element, scale)
        return element if scale is None else element[scale]["image"]

    def cropped_image(
        self,
        element_id: Optional[ImageElementType] = None,
        scale: Optional[Union[str, int]] = None,
    ) -> DataArray:
        """
        Crop the image to the bounding box and return the cropped image.
        """
        element = self.image_at_scale(element_id, scale)
        #
        if self.bb is None:
            self.bb = _bb_from_extent(element, self.coordinate_system)
        #
        scaled_bb = _get_scaled_bb(element, self.bb, self.coordinate_system)
        return element[
            :, scaled_bb[1] : scaled_bb[3], scaled_bb[0] : scaled_bb[2]
        ]
