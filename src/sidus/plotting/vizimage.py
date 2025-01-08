"""
Methods and classes for visualizing images
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Optional, Any, Union

import matplotlib.transforms as mtransforms
from spatialdata import get_extent
from xarray.core.dataarray import DataArray

from ..tools.sdata_utils import ImageHandler
from .vizbase import VizBase


class ShowImage(VizBase):  # pylint: disable=too-few-public-methods
    """
    class to hold image visualization methods
    """

    def __init__(
        self,
        *args,
        sampleid=None,
        image_element_id: Optional[str] = None,
        imvisible: Optional[bool] = True,
        scale: Optional[int] = None,
        bb: Optional[Union[tuple[int], list[int]]] = None,
        imshow_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        #
        kwargs = self.__imshow_defaults(imshow_kwargs, kwargs)
        super().__init__(*args, **kwargs)
        #
        if sampleid is not None:
            sampleid = str(sampleid)
        self._sampleid = sampleid
        self.scale = scale
        self._bb = bb
        self._image_transform = None
        self._bb_extent = None
        self._coordinate_system = None
        self._image_element_id = None
        self.__imvisible = imvisible
        #
        if not imvisible:
            self._img = None
            return
        #
        self.__get_image(image_element_id)

    def __imshow_defaults(self, imshow_kwargs, kwargs):
        #
        kwargs = dict(kwargs)
        kwargs.setdefault("axes_visible", False)
        #
        imshow_kwargs = dict(imshow_kwargs)
        # imshow_kwargs.setdefault("yincrease", None)
        # imshow_kwargs.setdefault("interpolation", "antialiased")
        #
        self.__imshow_kwargs = imshow_kwargs
        #
        return kwargs

    def __get_image(self, image_element_id):
        #
        # if image element id is provided validate it
        # otherwise check for the default element name
        #
        if image_element_id is not None:
            if image_element_id in self.spatial.sdata:
                image_element_id = [image_element_id]
            else:
                raise ValueError(image_element_id)
        elif self._sampleid is not None:
            image_element_id = self.spatial.lookup_element(
                self.spatial.sdata.images, "image", self._sampleid
            )
            if len(image_element_id) == 0:
                image_element_id = self.spatial.lookup_element(
                    self.spatial.sdata.images, "", self._sampleid
                )
        elif len(self.spatial.sdata.images) == 1:
            image_element_id = list(self.spatial.sdata.images.keys())
        else:
            raise ValueError(
                " ".join(
                    (
                        "If more than one image then image_element_id",
                        " or sampleid input must be provided",
                    )
                )
            )
        #
        if len(image_element_id) == 0:
            raise ValueError("image element to plot could not be found")
        #
        self._image_element_id = image_element_id[0]
        img = self.spatial.sdata[self._image_element_id]
        if self._coordinate_system is None:
            if isinstance(img, DataArray):
                self._coordinate_system = next(iter(img.transform))
            else:
                self._coordinate_system = next(iter(img))

    def _clip_image(self):
        #
        (
            _cropped_img,
            self._image_transform,
        ) = ImageHandler().crop_image(
            sdata=self.spatial.sdata,
            element_id=self._image_element_id,
            bb=self._bb,
            scale=self.scale,
            h=self._fig_kwargs["figsize"][0],
            w=self._fig_kwargs["figsize"][1],
            dpi=self._fig_kwargs["dpi"],
            default_coordinate_system=self._coordinate_system,
        )
        self._bb_extent = get_extent(_cropped_img, self._coordinate_system)
        # color transformation
        self._img = _cropped_img.transpose("y", "x", "c")

    def show(self):
        """
        show the plt
        """
        #
        super().show()
        #
        if self.__imvisible:
            #
            self._clip_image()
            #
            affine_transform = self._image_transform.to_affine_matrix(
                input_axes=("x", "y"), output_axes=("x", "y")
            )
            trans = mtransforms.Affine2D(matrix=affine_transform)
            trans_data = trans + self.ax.transData
            # I might be able to set all of this at once in matplotlib
            # I also might be able to use matplotlib to do the
            # color transformations
            im = self.ax.imshow(self._img.compute(), **self.__imshow_kwargs)
            # fix coordinates
            im.set_transform(trans_data)
            self.ax.set_xlim(self._bb_extent["x"])
            self.ax.set_ylim(self._bb_extent["y"][1], self._bb_extent["y"][0])
            # xarray.plot.imshow(
            #    self._img,
            #    ax=self.ax,
            #    **self.__imshow_kwargs,
            # )
            #
            self.ax.set(**self._axes_kwargs)
            self._handle_fonts()
