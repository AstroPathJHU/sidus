"""Image Style classes and related utilities for spatial plotting."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import dask.array as da
import numpy as np

from sidus.plotting._spatial._rasters import RasterRenderer, RasterRendererFactory, RasterStyle
from sidus.shared._types import ColorInputType
from sidus.tools._colors import ColorTransform
from sidus.tools.elements._elements import ElementRequest
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._images import ImageHandler


@dataclass(repr=False)
class ImageStyle(RasterStyle):
    """Style for image display in spatial plots.

    Each selected channel is scaled by ``ctransform``, raised to ``gamma``, and mixed into one
    RGB image with its ``cmap`` color. An image whose channels are ``"r"``, ``"g"``, and
    ``"b"`` is drawn as stored, and only ``channels``, ``scale``, and ``zorder`` apply to it.
    """

    cmap: ColorInputType | None = None
    """
    Color each channel adds to the mixed RGB image, one color per channel.

    Given as a colormap name or :class:`~matplotlib.colors.Colormap`, a list of colors in
    channel order, or a mapping from channel name to color. ``None`` uses the default
    multiplex palette for the channel count, extended with glasbey colors when the channels
    outnumber it.
    """
    ctransform: Literal["asinh", "linear"] = "asinh"
    """
    Scaling of each channel's intensities before mixing, ``"asinh"`` or ``"linear"``.

    ``"asinh"`` rescales each channel from its ``vmin`` to its ``vmax`` into ``[0, 1]`` and
    applies an inverse hyperbolic sine shaped by ``linear_width``. The limits default to each
    channel's minimum and maximum over the drawn crop, so a channel's brightness follows the
    crop; ``ctransform_kwargs`` fixes them. ``"linear"`` mixes the stored intensities as
    they are, so it suits data already in ``[0, 1]``. Any other value raises a ValueError.
    The default is ``"asinh"``.
    """
    ctransform_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Limits of the ``"asinh"`` scaling, ``vmin`` and ``vmax``.

    Each limit is one value for every channel or one per channel. A limit left out is each
    channel's own minimum or maximum over the drawn crop. ``"linear"`` ignores it.
    """
    channels: str | int | Sequence[str | int] | None = None
    """
    Channel or channels of the image to draw, in the order given.

    An integer selects a channel by position and a string by name; a list holds only
    integers or only strings. ``None`` draws the channels the image request or handler sets,
    else every channel but the autofluorescence ones, whose names contain ``"AF"``, unless
    the image request sets ``use_autofluorescence``. A name the image lacks raises an error
    that lists the image's channel names, and a position past the last channel raises an
    IndexError.
    """
    gamma: float | Sequence = 1.0
    """
    Exponent each channel's scaled intensity is raised to, one value or one per channel.

    Above ``1`` it darkens dim signal and below ``1`` it brightens it. The default ``1``
    leaves the scaled intensities unchanged.
    """
    linear_width: float = 1.0
    """
    Strength of the ``"asinh"`` scaling, a positive number that lifts dim signal as it grows.

    Near ``0`` the scaling is linear between the channel's limits, and the default ``1``
    lifts dim signal slightly. ``0`` or below raises a ValueError, and ``"linear"`` ignores
    it.
    """
    clip: bool = True
    """
    Whether the ``"asinh"`` scaling clips each channel to its ``vmin`` and ``vmax`` first.

    It changes the image only when ``ctransform_kwargs`` sets a limit inside the channel's
    range. It clips by default, and ``"linear"`` ignores it. The mixed RGB image is always
    clipped to ``[0, 1]``.
    """


class ImageRenderer(RasterRenderer):
    """Image renderer for spatial plots."""

    style: ImageStyle

    def _display_image(self) -> np.ndarray | da.Array:
        """Return the image through the style's color transform."""
        ctransform = ColorTransform(
            image=self.data,
            cmap=self.style.cmap,
            ctransform=self.style.ctransform,
            gamma=self.style.gamma,
            linear_width=self.style.linear_width,
            clip=self.style.clip,
            **self.style.ctransform_kwargs,
        )
        return ctransform.get_display_image()


class ImageRendererFactory(RasterRendererFactory):
    """Renderer factory for images in spatial plots."""

    ELEMENT_TYPE = DataElementType.IMAGES
    STYLE = ImageStyle
    RENDERER = ImageRenderer

    handler: ImageHandler | ElementRequest
    style: ImageStyle

    def _query_kwargs(self) -> dict[str, Any]:
        """Return the ``channels`` and ``scale`` keywords of the style."""
        return {"channels": self.style.channels, "scale": self.style.scale}
