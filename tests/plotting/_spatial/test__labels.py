"""Unit tests for label image styles and the label image renderer.

Style validation is covered at the ``LabelsStyle`` seam; rendering through
``LabelsRendererFactory.resolve_renderer`` and ``render``.
"""

import numpy as np
import pytest

from sidus.logging.exceptions import AlphaRangeError, ColorMapError, SidusTypeError
from sidus.plotting._spatial._labels import LabelsRenderer, LabelsRendererFactory, LabelsStyle
from sidus.tools.handlers._labels import LabelsHandler


class TestLabelsStyle:
    """Coverage for label image style validation and the ``imshow`` export."""

    @pytest.mark.parametrize(
        ("inputs", "expected"),
        [
            ({}, {"interpolation": "nearest", "zorder": 0.25}),
            (
                {"zorder": 2, "interpolation": "bilinear"},
                {"interpolation": "bilinear", "zorder": 2},
            ),
        ],
        ids=["defaults", "set"],
    )
    def test_exports_interpolation_and_zorder_when_inputs_vary(self, inputs, expected):
        """Label images paint at zorder 0.25 and nearest-neighbour unless given otherwise."""
        assert LabelsStyle.from_inputs(**inputs).to_kwargs() == expected

    @pytest.mark.parametrize(
        ("inputs", "error", "match"),
        [
            ({"cmap": {0: "red", 9: "cyan"}}, ColorMapError, "Id 0 is unlabeled"),
            ({"alpha": -0.1}, AlphaRangeError, "opacity in"),
            ({"alpha": 1.5}, AlphaRangeError, "opacity in"),
            ({"alpha": "0.5"}, SidusTypeError, "Invalid input type for 'alpha'"),
        ],
        ids=["cmap-names-id-0", "alpha-below-zero", "alpha-above-one", "alpha-not-a-number"],
    )
    def test_from_inputs_raises_when_cmap_or_alpha_invalid(self, inputs, error, match):
        """The style checks ``cmap`` at the colour seam and ``alpha`` as a number in [0, 1]."""
        with pytest.raises(error, match=match):
            LabelsStyle.from_inputs(**inputs)


class TestLabelsRenderer:
    """Coverage for label image renderer integration flow."""

    @pytest.mark.parametrize(
        ("sdata_labels", "inputs", "interp"),
        [(True, {}, "nearest"), (False, {"interpolation": "bilinear"}, "bilinear")],
        indirect=["sdata_labels"],
        ids=["multiscale-nearest-by-default", "single-scale-user-interpolation-wins"],
    )
    def test_draws_rgba_when_rendered(self, sdata_labels, plot_context, inputs, interp):
        """One artist draws the style's RGBA, nearest unless given ``interpolation``.

        The renderer holds 2-D integer ids, from a multiscale label image as from a single one.
        """
        handler = LabelsHandler.from_inputs(sdata_labels, labels="test_labels")
        style = LabelsStyle.from_inputs(cmap=["red", "lime", "blue"], alpha=0.3, **inputs)
        factory = LabelsRendererFactory(handler, plot_context, style)
        renderer = factory.resolve_renderer("test_labels")
        #
        assert isinstance(renderer, LabelsRenderer)
        assert isinstance(renderer.style, LabelsStyle)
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
