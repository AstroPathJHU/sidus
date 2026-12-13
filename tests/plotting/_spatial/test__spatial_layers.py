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


class TestSpatialLayer:
    """Coverage for the renderer lookup every layer shares."""

    def test_raises_lookup_error_when_no_images_are_selected(self, sdata, plot_context):
        """A layer with nothing selected of its type raises a lookup error naming that type."""
        image_layer = ImageLayer()
        ehandler = get_element_handler(sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'images' found"):
            image_layer.show(ehandler, plot_context)


class TestImageLayer:
    """Coverage for image layer show behavior and renderer delegation."""

    def test_renders_every_image_when_two_are_selected(self, sdata_image, plot_context):
        """Image layer draws one image per selected element id."""
        image_layer = ImageLayer()
        sdata_image["test_1_image"] = sdata_image["test_hires_image"]
        image_ids = ["test_hires_image", "test_1_image"]
        ehandler = get_element_handler(sdata_image, images=image_ids)
        #
        image_layer.show(ehandler, plot_context)
        #
        assert sorted(image_layer.renderers) == sorted(image_ids)
        assert len(plot_context.ax.images) == 2


class TestShapesLayer:
    """Coverage for shapes layer skip/delegate behavior."""

    def test_skips_empty_shape_frame_when_filter_matches_nothing(self, sdata, plot_context):
        """An element filtered to no rows gets no renderer while the other is still drawn."""
        shape_layer = ShapesLayer()
        sdata["other_shapes"] = sdata["test_shapes"]
        ehandler = get_element_handler(
            sdata,
            shapes={"test_shapes": {}, "other_shapes": {"where": {"phenotype": "missing"}}},
        )
        #
        shape_layer.show(ehandler, plot_context)
        #
        assert list(shape_layer.renderers) == ["test_shapes"]
        assert plot_context.ax.collections


class TestPointsLayer:
    """Coverage for points layer keep/delegate behavior."""

    def test_keeps_renderer_per_points_element_when_one_is_empty(self, sdata, plot_context):
        """Every selected points element keeps a renderer, and only non-empty ones draw."""
        points_layer = PointsLayer()
        sdata["other_points"] = sdata["test_points"]
        sdata["empty_points"] = sdata["test_points"]
        where = {"where": {"genes": "missing"}}
        points = {"test_points": {}, "other_points": {}, "empty_points": where}
        ehandler = get_element_handler(sdata, points=points)
        #
        points_layer.show(ehandler, plot_context)
        #
        assert sorted(points_layer.renderers) == sorted(points)
        assert len(plot_context.ax.images) == 2
