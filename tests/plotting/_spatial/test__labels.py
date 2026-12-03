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

    @pytest.mark.parametrize(
        ("inputs", "error", "match"),
        [
            ({"cmap": {0: "red", 9: "cyan"}}, SidusValueError, "Id 0 is unlabeled"),
            ({"alpha": -0.1}, AlphaRangeError, "opacity in"),
            ({"alpha": 1.5}, AlphaRangeError, "opacity in"),
        ],
        ids=["cmap-names-id-0", "alpha-below-zero", "alpha-above-one"],
    )
    def test_from_inputs_raises_when_cmap_or_alpha_invalid(self, inputs, error, match):
        """Building the style validates ``cmap`` at the colour seam and ``alpha`` in [0, 1]."""
        with pytest.raises(error, match=match):
            LabelsStyle.from_inputs(**inputs)


class TestLabelsRenderer:
    """Coverage for label image renderer integration flow."""

    @pytest.mark.parametrize(
        ("sdata_labels", "scale", "inputs", "interp"),
        [
            (True, "/scale0", {}, "nearest"),
            (False, None, {"interpolation": "bilinear"}, "bilinear"),
        ],
        indirect=["sdata_labels"],
        ids=["multiscale-nearest-by-default", "single-scale-user-interpolation-wins"],
    )
    def test_draws_rgba_when_rendered(self, sdata_labels, plot_context, scale, inputs, interp):
        """One artist draws the style's RGBA, nearest unless given ``interpolation``.

        The renderer holds 2-D integer ids, at a scale only when the label image is multiscale.
        """
        handler = LabelsHandler.from_inputs(sdata_labels, labels="test_labels")
        style = LabelsStyle.from_inputs(cmap=["red", "lime", "blue"], alpha=0.3, **inputs)
        factory = LabelsRendererFactory(handler, plot_context, style)
        renderer = factory.resolve_renderer("test_labels")
        #
        assert isinstance(renderer, LabelsRenderer)
        assert isinstance(renderer.style, LabelsStyle)
        assert renderer.style.scale == scale
        assert renderer.data.dims == ("y", "x")
        assert np.issubdtype(renderer.data.dtype, np.integer)
        #
        renderer.render()
        (artist,) = plot_context.ax.images
        assert artist.get_interpolation() == interp
        assert artist.get_alpha() is None
        #
        ids = renderer.data.values
        rgba = np.asarray(artist.get_array())
        assert rgba.shape == (32, 32, 4)
        assert rgba.dtype == np.float32
        np.testing.assert_array_equal(rgba[ids == 0, 3], 0)
        colours = [np.unique(rgba[ids == label_id], axis=0) for label_id in (1, 9)]
        np.testing.assert_allclose(colours, [[[1, 0, 0, 0.3]], [[0, 0, 1, 0.3]]], rtol=1e-6)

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
        extents = [artist.get_extent() for artist in plot_context.ax.images]
        np.testing.assert_array_equal(extents, [[0, 32, 32, 0], [0, 32, 32, 0]])
