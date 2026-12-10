"""Unit tests for spatial layer orchestration.

Layers are covered at their ``show`` seam with real handlers and renderers:
the missing-element error, per-element renderer fan-out, and the empty-frame
policies (shapes skip; points keep). Per-renderer drawing behavior is owned
by ``test__images.py``, ``test__labels.py``, and ``test__shapes_render.py``.
"""

import pytest
from spatialdata import SpatialData

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._labels import LabelsStyle
from sidus.plotting._spatial._spatial_layers import (
    ImageLayer,
    LabelsLayer,
    PointsLayer,
    ShapesLayer,
)
from sidus.testing import LabelsConfig, create_labels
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


class TestLabelsLayer:
    """Coverage for label image layer show behavior and style inputs."""

    def test_raises_lookup_error_when_no_labels_selected(self, sdata_labels, plot_context):
        """LabelsLayer.show raises a lookup error naming labels when none are selected."""
        labels_layer = LabelsLayer()
        ehandler = get_element_handler(sdata_labels, sampleid="test", element_type="shapes")
        with pytest.raises(ElementLookupError, match="No 'labels' found"):
            labels_layer.show(ehandler, plot_context)

    def test_renders_each_label_image_when_sample_holds_two(self, plot_context):
        """A sample-only selection draws each label image of the sample in resolution order."""
        names = ["test_nucleus_labels", "test_cells_labels"]
        config = LabelsConfig(shape=(32, 32), label_ids=(1, 9))
        sdata = SpatialData(labels={name: create_labels(config) for name in names})
        ehandler = get_element_handler(sdata, sampleid="test", element_type="labels")
        labels_layer = LabelsLayer()
        #
        labels_layer.show(ehandler, plot_context)
        #
        assert list(labels_layer.renderers) == names
        assert len(plot_context.ax.images) == 2

    def test_style_holds_labels_kwargs_when_updated(self):
        """``labels_kwargs`` and ``update_style`` land on the label image style's fields."""
        labels_layer = LabelsLayer(labels_kwargs={"cmap": "tab20", "alpha": 0.3})
        #
        labels_layer.update_style(color="red")
        #
        style = labels_layer.style
        assert isinstance(style, LabelsStyle)
        assert (style.cmap, style.alpha, style.color) == ("tab20", 0.3, "red")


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
