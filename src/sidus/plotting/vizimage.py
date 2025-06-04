"""
Methods and classes for visualizing images
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Optional, Any, Union

import matplotlib.transforms as mtransforms
from spatialdata import get_extent

from ..tools.sdata_utils.helpers import lookup_element
from ..tools.sdata_utils.accessors import ImageHandler
from ..tools._utils import ColorTransform
from .vizbase import VizBase
from ..shared._docs import _docstring


@_docstring.interpd
class ShowImage(VizBase):
    """
    Class to hold image visualization methods.

    This is essentially a soft wrapper for :func:`matplotlib.pyplot.imshow`,
    but modified to render a color transformation of a multi-layer image into
    rgb and changes some default settings.

    Is used by :class:`.ShowShapes` to be able to handle the image and
    the geometries for a ``sampleid`` uniformly.

    Args:
        %(VizBase:args)s
        sampleid: The sampleid to plot, if empty we try to infer
            the sampleid from the ``spatial`` input. If the
            ``sampleid`` is ambigous an error is thrown with a
            request for a ``sampleid`` input.
        image_element_id: In the case of more than one ``rgb`` image
            for a ``sampleid`` or if plotting a different image use
            ``image_element_id`` to identify the element to plot.
        cmap: A color map to use, only applied for the color transformation
            of a multi-layer image to RGB.
        ctransform: The type of color transformation to apply for the ``cmap``,
            valid options are currently 'linear' and 'asinh' (Defaults to
            'asinh').
        ctransform_kwargs: Arguments for the color transformation, only
            used by 'asinh' currently and accepts 'scaling', 'contrast',
            and 'epsilon' values.
        imvisible: Whether or not to actually plot the image element.
            Can be used in plotting methods that inherit such as
            :class:`.ShowShapes`.
        scale: Specify a scale to use. Defaults to None and auto generates the
            best scale to use based on viewport size.
        coordinate_system: The coordinate system to render in, uses the
            base image coordinate system by default. If no image then it will
            use the 'global' coordinate system.
        bb: The bounding box to plot (xmin, ymin, xmax, ymax).
        imshow_kwargs: A mapping of keyword arguments to supply to
            :func:`matplotlib.pyplot.imshow`.
        **kwargs: Keyword arguments passed to :class:`.VizBase`.

    .. seealso::

        :func:`matplotlib.pyplot.imshow`:
            - For details related to the ``imshow_kwargs``
        :class:`.ShowShapes`
            - For additional details on plotting elements.
    """

    PLOT_PARENT = "IMAGE"

    def __init__(
        self,
        *args,
        sampleid=None,
        image_element_id: Optional[str] = None,
        cmap=None,
        ctransform="asinh",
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
        image_element_id = self._lookup_image_element_id(image_element_id)
        self.__imvisible = imvisible if image_element_id else False
        self._color_transform = ColorTransform(
            cmap=cmap,
            ctransform=ctransform,
            ctransform_kwargs=ctransform_kwargs,
        )
        #
        if not self.__imvisible:
            self._img = ImageHandler.no_image(bb, coordinate_system)
        else:
            self._img = ImageHandler(
                img=self.sdata[image_element_id],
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

    def _lookup_image_element_id(self, image_element_id):
        #
        # if image element id is provided validate it
        # otherwise check for the default element name
        #
        image_elements = self.sdata.images
        #
        if image_element_id is not None:
            if image_element_id in self.sdata:
                image_element_id = [image_element_id]
            else:
                raise ValueError(
                    f"could not find image_element_id: '{image_element_id}' in"
                    " sdata"
                )
        elif self._sampleid is not None:
            image_element_id = lookup_element(
                image_elements, "image", self._sampleid
            )
            if len(image_element_id) == 0:
                image_element_id = lookup_element(
                    image_elements, "", self._sampleid
                )
            if len(image_element_id) == 0:
                if self.PLOT_PARENT == "IMAGE":
                    raise ValueError(
                        "image element to plot could not be found for"
                        f" sampleid: {self._sampleid}"
                    )
                return None
            # warning for elif len(image_element_id) > 1?
        elif len(image_elements) == 1 and self.PLOT_PARENT == "IMAGE":
            image_element_id = list(image_elements.keys())
        elif self.PLOT_PARENT == "IMAGE" and len(image_elements) > 1:
            raise ValueError(
                "More than one image in sdata, please provide an"
                " image_element_id or sampleid input."
            )
        elif self.PLOT_PARENT == "IMAGE" and len(image_elements) == 0:
            raise ValueError("no image element in sdata to plot")
        else:
            return None
        #
        return image_element_id[0]

    def show(self):
        """
        show the plot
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
