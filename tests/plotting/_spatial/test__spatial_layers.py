"""Unit tests for spatial layer orchestration.

Layers are covered at their ``show`` seam with real handlers and renderers:
the missing-element error, per-element renderer fan-out, and the empty-frame
policies (shapes skip; points keep). Per-renderer drawing behavior is owned
by ``test__images.py`` and ``test__shapes_render.py``.
"""

import pytest

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._spatial_layers import ImageLayer, PointsLayer, ShapesLayer
from sidus.tools.handlers._handler import get_element_handler


class TestImageLayer:
    """Coverage for image layer show behavior and renderer delegation."""

    def test_raises_lookup_error_when_no_images_are_selected(self, mock_sdata, plot_context):
        """ImageLayer.show should raise useful error when images are absent."""
        image_layer = ImageLayer()
        ehandler = get_element_handler(mock_sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'images' found"):
            image_layer.show(ehandler, plot_context)

    @pytest.mark.parametrize(
        ("mock_sdata_image", "image_names"),
        [
            pytest.param(1, ["test_hires_image"], id="one-image"),
            pytest.param(2, ["test_hires_image", "test_1_image"], id="two-images"),
        ],
        indirect=["mock_sdata_image"],
    )
    def test_renders_every_selected_image_element(
        self, mock_sdata_image, image_names, plot_context
    ):
        """Image layer draws one image per selected element id."""
        image_layer = ImageLayer()
        ehandler = get_element_handler(mock_sdata_image, images=image_names)
        #
        image_layer.show(ehandler, plot_context)
        #
        assert sorted(image_layer.renderers) == sorted(image_names)
        assert len(plot_context.ax.images) == len(image_names)


class TestShapesLayer:
    """Coverage for shapes layer error/skip/delegate behavior."""

    def test_raises_lookup_error_when_no_shapes_are_selected(
        self, mock_sdata_image, plot_context
    ):
        """ShapesLayer.show should raise useful error when shapes are absent."""
        shape_layer = ShapesLayer()
        ehandler = get_element_handler(mock_sdata_image, images="test_hires_image")
        with pytest.raises(ElementLookupError, match="No 'shapes' found"):
            shape_layer.show(ehandler, plot_context)

    def test_skips_empty_shape_frames_and_renders_non_empty_ones(
        self, mock_sdata, plot_context
    ):
        """A selection that filters an element to no rows gets no renderer.

        The non-empty element is still drawn.
        """
        shape_layer = ShapesLayer()
        mock_sdata["other_shapes"] = mock_sdata["test_shapes"]
        ehandler = get_element_handler(
            mock_sdata,
            shapes={"test_shapes": {}, "other_shapes": {"where": {"phenotype": "missing"}}},
        )
        #
        shape_layer.show(ehandler, plot_context)
        #
        assert list(shape_layer.renderers) == ["test_shapes"]
        assert plot_context.ax.collections


class TestPointsLayer:
    """Coverage for points layer error/keep/delegate behavior."""

    def test_raises_lookup_error_when_no_points_are_selected(self, mock_sdata, plot_context):
        """PointsLayer.show should raise useful error when points are absent."""
        points_layer = PointsLayer()
        ehandler = get_element_handler(mock_sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'points' found"):
            points_layer.show(ehandler, plot_context)

    def test_renders_every_selected_points_element(self, mock_sdata, plot_context):
        """Two selected points elements each get a renderer and a drawn image."""
        points_layer = PointsLayer()
        mock_sdata["other_points"] = mock_sdata["test_points"]
        ehandler = get_element_handler(mock_sdata, points=["test_points", "other_points"])
        #
        points_layer.show(ehandler, plot_context)
        #
        assert sorted(points_layer.renderers) == ["other_points", "test_points"]
        assert len(plot_context.ax.images) == 2

    def test_keeps_a_draw_nothing_renderer_when_the_selection_is_empty(
        self, mock_sdata, plot_context
    ):
        """An empty selection leaves a draw-nothing renderer rather than being dropped.

        Emptiness is decided in the render path, so the layer has no reason to know
        about it; how many passes that costs is the renderer's own contract.
        """
        points_layer = PointsLayer()
        ehandler = get_element_handler(
            mock_sdata, points="test_points", where={"genes": "missing"}
        )
        #
        points_layer.show(ehandler, plot_context)
        #
        assert "test_points" in points_layer.renderers
        assert not plot_context.ax.images
