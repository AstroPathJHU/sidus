"""Unit tests for label image styles and the label image renderer.

Style validation is covered at the ``LabelsStyle`` seam; rendering through
``LabelsRendererFactory.resolve_renderer`` and ``render``.
"""

import numpy as np
import pytest
from spatialdata import SpatialData

from sidus.logging.exceptions import AlphaRangeError, SidusValueError
from sidus.plotting._spatial._images import ImageRendererFactory, ImageStyle
from sidus.plotting._spatial._labels import LabelsRenderer, LabelsRendererFactory, LabelsStyle
from sidus.testing import ImageConfig, LabelsConfig, create_image, create_labels
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.handlers._labels import LabelsHandler


class TestLabelsStyle:
    """Coverage for label image style validation."""

    def test_from_inputs_raises_when_cmap_names_unlabeled_id(self):
        """Building the style validates ``cmap`` through the colour seam before any read."""
        with pytest.raises(SidusValueError, match="Id 0 is unlabeled"):
            LabelsStyle.from_inputs(cmap={0: "red", 9: "cyan"})

    @pytest.mark.parametrize("alpha", [-0.1, 1.5], ids=["below-zero", "above-one"])
    def test_from_inputs_raises_when_alpha_outside_unit_range(self, alpha):
        """An ``alpha`` outside ``[0, 1]`` raises before any label image is read."""
        with pytest.raises(AlphaRangeError, match=r"opacity in \[0, 1\]"):
            LabelsStyle.from_inputs(alpha=alpha)


class TestLabelsRenderer:
    """Coverage for label image renderer integration flow."""

    @pytest.mark.parametrize(
        ("multiscale", "scale"),
        [(True, "/scale0"), (False, None)],
        ids=["multiscale-resolves", "single-scale-stays-none"],
    )
    def test_queries_2d_ids_at_scale_when_multiscale(self, plot_context, multiscale, scale):
        """The renderer holds a 2-D integer label image, and a scale only when multiscale."""
        config = LabelsConfig(
            shape=(32, 32), label_ids=(1, 9), multiscale=multiscale, as_spatialdata=True
        )
        handler = LabelsHandler.from_inputs(create_labels(config), labels="test_labels")
        factory = LabelsRendererFactory(handler, plot_context, LabelsStyle())
        renderer = factory.resolve_renderer("test_labels")
        #
        assert isinstance(renderer, LabelsRenderer)
        assert isinstance(renderer.style, LabelsStyle)
        assert renderer.style.scale == scale
        assert renderer.data.dims == ("y", "x")
        assert np.issubdtype(renderer.data.dtype, np.integer)

    @pytest.mark.parametrize(
        ("inputs", "interp"),
        [({}, "nearest"), ({"interpolation": "bilinear"}, "bilinear")],
        ids=["nearest-by-default", "user-interpolation-wins"],
    )
    def test_one_artist_nearest_unless_given(self, sdata_labels, plot_context, inputs, interp):
        """One artist draws nearest-neighbour unless given ``interpolation``, with no alpha."""
        handler = LabelsHandler.from_inputs(sdata_labels, labels="test_labels")
        style = LabelsStyle.from_inputs(alpha=0.3, **inputs)
        factory = LabelsRendererFactory(handler, plot_context, style)
        factory.resolve_renderer("test_labels").render()
        #
        (artist,) = plot_context.ax.images
        assert artist.get_interpolation() == interp
        assert artist.get_alpha() is None

    def test_render_extent_matches_image_when_on_one_grid(self, plot_context):
        """A label image draws at the extent of an image on its pixel-centre grid."""
        labels = create_labels(LabelsConfig(shape=(32, 32), label_ids=(1, 9)))
        image = create_image(ImageConfig(shape=(32, 32))).assign_coords(y=labels.y, x=labels.x)
        sdata = SpatialData(images={"test_image": image}, labels={"test_labels": labels})
        image_handler = ImageHandler.from_inputs(sdata, images="test_image")
        labels_handler = LabelsHandler.from_inputs(sdata, labels="test_labels")
        image_factory = ImageRendererFactory(image_handler, plot_context, ImageStyle())
        labels_factory = LabelsRendererFactory(labels_handler, plot_context, LabelsStyle())
        #
        image_factory.resolve_renderer("test_image").render()
        labels_factory.resolve_renderer("test_labels").render()
        #
        image_extent, labels_extent = (
            artist.get_extent() for artist in plot_context.ax.images
        )
        assert labels_extent == pytest.approx(image_extent)
        assert labels_extent == pytest.approx((0.0, 32.0, 32.0, 0.0))
