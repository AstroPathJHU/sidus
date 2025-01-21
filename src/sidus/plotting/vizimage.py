"""
Methods and classes for visualizing images
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Optional, Any, Union

import matplotlib.transforms as mtransforms
from spatialdata import get_extent

from ..tools.sdata_utils import ImageHandler
from ..tools.tool_utils import ColorTransform
from .vizbase import VizBase


class ShowImage(VizBase):
    """
    class to hold image visualization methods
    """

    def __init__(
        self,
        *args,
        sampleid=None,
        image_element_id: Optional[str] = None,
        cmap=None,
        ctransform="linear",
        ctransform_kwargs: Mapping[str, Any] = MappingProxyType({}),
        imvisible: Optional[bool] = True,
        scale: Optional[int] = None,
        coordinate_system: Optional[str] = None,
        bb: Optional[Union[tuple[int], list[int]]] = None,
        imshow_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        #
        kwargs = self.__imshow_defaults(imshow_kwargs, kwargs)
        super().__init__(*args, **kwargs)
        #
        self._sampleid = str(sampleid) if sampleid else sampleid
        self._image_element_id = None
        self.__imvisible = imvisible
        self._color_transform = ColorTransform(
            cmap=cmap,
            ctransform=ctransform,
            ctransform_kwargs=ctransform_kwargs,
        )
        #
        if not imvisible:
            self._img = ImageHandler.no_image(bb, coordinate_system)
        else:
            self._img = ImageHandler(
                sdata=self.dhandler.sdata,
                sampleid=sampleid,
                element_id=image_element_id,
                bb=bb,
                scale=scale,
                coordinate_system=coordinate_system,
                h=self._fig_kwargs["figsize"][0],
                w=self._fig_kwargs["figsize"][1],
                dpi=self._fig_kwargs["dpi"],
            )

    def __imshow_defaults(self, imshow_kwargs, kwargs):
        #
        kwargs = dict(kwargs)
        kwargs.setdefault("axes_visible", False)
        #
        # fig_kwargs = dict(kwargs["fig_kwargs"])
        # fig_kwargs.setdefault("facecolor", "black")
        # kwargs["fig_kwargs"] = fig_kwargs
        #
        imshow_kwargs = dict(imshow_kwargs)
        # imshow_kwargs.setdefault("yincrease", None)
        # imshow_kwargs.setdefault("interpolation", "antialiased")
        #
        self.__imshow_kwargs = imshow_kwargs
        #
        return kwargs

    def show(self):
        """
        show the plt
        """
        #
        super().show()
        #
        if self.__imvisible:
            #
            cropped_image = self._img.crop_image()
            #
            affine_transform = self._img.transform.to_affine_matrix(
                input_axes=("x", "y"), output_axes=("x", "y")
            )
            trans = mtransforms.Affine2D(matrix=affine_transform)
            trans_data = trans + self.ax.transData
            # I might be able to set all of this at once in matplotlib
            # I also might be able to use matplotlib to do the
            # color transformations
            self._color_transform.image = self._img.crop_image()
            rgb_image = self._color_transform.get_display_image()
            #
            im = self.ax.imshow(rgb_image.compute(), **self.__imshow_kwargs)
            # fix coordinates
            im.set_transform(trans_data)
            extent = get_extent(cropped_image, self._img.coordinate_system)
            self.ax.set_xlim(extent["x"])
            self.ax.set_ylim(extent["y"][1], extent["y"][0])
            # xarray.plot.imshow(
            #    self._img,
            #    ax=self.ax,
            #    **self.__imshow_kwargs,
            # )
            #
            self.ax.set(**self._axes_kwargs)
            self._handle_fonts()
