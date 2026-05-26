"""Methods and classes for visualizing images."""

from collections.abc import Mapping, MutableMapping
from types import MappingProxyType
from typing import Any

from xarray import DataArray, DataTree

from sidus.logging.warnings import deprecated_arg_name, deprecated_class
from sidus.plotting._spatial._images import ImageRenderer, ImageStyle
from sidus.plotting.viz_base import VizBase


class SpatialImagePlot(VizBase):
    """Composition-based image plotting API."""

    PLOT_PARENT = "IMAGE"

    @deprecated_arg_name(
        {
            "cmap": "imshow_kwargs",
            "ctransform": "imshow_kwargs",
            "ctransform_kwargs": "imshow_kwargs",
            "imvisible": "imshow_kwargs",
        }
    )
    def __init__(
        self,
        *args,
        imshow_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        super().__init__(*args, imshow_kwargs=imshow_kwargs, **kwargs)

        # resolved_imvisible = (
        #    imvisible
        #    if "images" in self.ehandler.element_types
        #    or self.PLOT_PARENT == "IMAGE"
        #    else False
        # )

        self._image_style = ImageStyle.from_inputs(**imshow_kwargs)

    def get_image_renderer(self):
        """Helper method to resolve an image by ID."""
        #
        return ImageRenderer(
            image_handler=self.ehandler.images,
            plot_context=self.plot_context,
            style=self._image_style,
        )

    def show(self):
        """Render selected images to the plot axes."""
        super().show()
        #
        if not self._image_style.imvisible and self.PLOT_PARENT != "IMAGE":
            return
        #
        if self.PLOT_PARENT == "IMAGE" and not self.ehandler.images:
            raise ValueError(
                f"No images found for requested ids: "
                f"{self.ehandler.element_ids}. Please verify input data, "
                "sampleid, and images parameters."
            )
        #
        image_renderer = self.get_image_renderer()
        #
        for element_id in self.ehandler.images.element_ids():
            image_renderer.render_image(element_id)
        #
        self.plot_context.ax.set(**self.plot_context.axes_style.kwargs)
        self._handle_fonts()


@deprecated_class(SpatialImagePlot)
class ShowImage(SpatialImagePlot):
    """Deprecated wrapper around :class:`.SpatialImagePlot`."""

    @deprecated_arg_name({"images_element_id": "images", "bb": "bbox"})
    def __init__(
        self,
        *args,
        images: (
            str | DataArray | DataTree | Mapping[str, Any] | list | None
        ) = None,
        bbox: tuple[int, int, int, int] | None = None,
        **kwargs,
    ):
        super().__init__(*args, images=images, bbox=bbox, **kwargs)
