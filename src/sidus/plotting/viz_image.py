"""
Methods and classes for visualizing images
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Optional, Any, Union

import matplotlib.transforms as mtransforms
from spatialdata import get_extent
from spatialdata.transformations import get_transformation
from xarray import DataArray, DataTree

from sidus.plotting.viz_base import VizBase
from sidus.shared._docs import _docstring
from sidus.tools._colors import ColorTransform
from sidus.tools.sdata_utils._images import ImageHandler
from sidus.tools.sdata_utils._utils import _get_scaled_bb


@_docstring.interpd
class ShowImage(VizBase):
    """
    Class to hold image visualization methods.

    Filters a :class:`~spatialdata.SpatialData` selecting a desired images
    using a combination of the ``sampleid``, ``image_element_id``, and
    ``coordinate_system`` parameters, then plots them with the ``show`` method
    after creation. Applies a color transformation for multi-channel images and
    automatic selection of ``scale`` for multi-scale images based on the
    viewport size (h, w, and dpi).

    For plotting images and geometries similarly see :class:`.ShowShapes`.

    Args:
        %(VizBase:args)s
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
        bb: The bounding box to plot (xmin, ymin, xmax, ymax).
        imshow_kwargs: A mapping of keyword arguments to supply to
            :func:`matplotlib.pyplot.imshow`.
        **kwargs: Keyword arguments passed to :class:`.VizBase`.

    .. seealso::

        :func:`matplotlib.pyplot.imshow`:
            - For details related to the ``imshow_kwargs``
        :class:`.ShowShapes`
            - For additional details on plotting images with geometries.
    """

    PLOT_PARENT = "IMAGE"

    def __init__(
        self,
        *args,
        images_element_id: Optional[
            Union[str, list[str], DataArray, DataTree]
        ] = None,
        cmap=None,
        ctransform="asinh",
        ctransform_kwargs: Mapping[str, Any] = MappingProxyType({}),
        imvisible: Optional[bool] = True,
        scale: Optional[int] = None,
        bb: Optional[Union[tuple[int], list[int]]] = None,
        imshow_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        #
        kwargs = self._imshow_defaults(imshow_kwargs, kwargs)
        super().__init__(*args, images_element_id=images_element_id, **kwargs)
        #
        self._imvisible = (
            imvisible
            if "images" in self.ehandler.element_types
            or self.PLOT_PARENT == "IMAGE"
            else False
        )
        self._color_transform = ColorTransform(
            cmap=cmap,
            ctransform=ctransform,
            ctransform_kwargs=ctransform_kwargs,
        )
        #
        # image_data = self.ehandler.elements if self._imvisible else None
        self._images = ImageHandler(
            self.ehandler.sdata,
            sampleid=self.ehandler.samples,
            element_id=self.ehandler.element_ids(element_type="images"),
            bb=bb,
            scale=scale,
            coordinate_system=self.coordinate_system,
            element_type="images" if self._imvisible else None,
        )
        #
        if self._imvisible and not self._images.element_ids():
            raise ValueError(
                "No images found for requested ids. Please check your "
                "sampleid, images_element_id, and coordinate_system inputs."
            )

    def _imshow_defaults(self, imshow_kwargs, kwargs):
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
        self._imshow_kwargs = imshow_kwargs
        #
        return kwargs

    def _level_from_bb_and_axes(self, element_id: Optional[str] = None) -> int:
        """
        Get the best resolution provided a bounding box and viewport size

        The viewport size, found by the hxw and dpi, best size around 1024x1024
        """
        #
        h = self._fig_kwargs["figsize"][0]
        w = self._fig_kwargs["figsize"][1]
        dpi = self._fig_kwargs["dpi"]
        #
        viewport_size = ((h * dpi), (w * dpi))
        scale = None
        #
        element = self._images.get_element(element_id=element_id)
        #
        for scale in element.groups:
            if scale == "/":
                continue
            bb = _get_scaled_bb(
                element[scale].image, self._images.bb, self.coordinate_system
            )
            extents = ((bb[3] - bb[1]), (bb[2] - bb[0]))
            #
            if extents[0] < viewport_size[0] or extents[1] < viewport_size[1]:
                return scale
        #
        return scale

    def _show_single_image(self, element_id: str):
        """
        Show a single image element
        """
        element = self._images.get_element(element_id=element_id)
        scale = self._images.scale
        if scale is None and isinstance(element, DataTree):
            scale = self._level_from_bb_and_axes(element_id=element_id)
        extent = get_extent(
            self._images.cropped_image(element_id, scale),
            self.coordinate_system,
        )
        image_at_scale = self._images.image_at_scale(element_id, scale)
        transform = get_transformation(image_at_scale, self.coordinate_system)
        #
        trans = mtransforms.Affine2D(
            matrix=transform.to_affine_matrix(("x", "y"), ("x", "y"))
        )
        trans_data = trans + self.ax.transData
        self._color_transform.image = self._images.cropped_image(
            element_id, scale
        )
        rgb_image = self._color_transform.get_display_image()
        #
        im = self.ax.imshow(rgb_image.compute(), **self._imshow_kwargs)
        # fix coordinates
        im.set_transform(trans_data)
        self.ax.set_xlim(extent["x"])
        self.ax.set_ylim(extent["y"][1], extent["y"][0])

    def show(self):
        """
        show the plot
        """
        #
        super().show()
        #
        if self._imvisible or self.PLOT_PARENT == "IMAGE":
            #
            for element_id in self._images.element_ids():
                self._show_single_image(element_id)
            # xarray.plot.imshow(
            #    self._img,
            #    ax=self.ax,
            #    **self._imshow_kwargs,
            # )
            #
            self.ax.set(**self._axes_kwargs)
            self._handle_fonts()
