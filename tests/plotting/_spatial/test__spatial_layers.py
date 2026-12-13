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
from sidus.testing import ImageConfig, LabelsConfig, create_image, create_labels
from sidus.tools.handlers._handler import get_element_handler


class TestSpatialLayer:
    """Coverage for the renderer lookup every layer shares."""

    def test_raises_lookup_error_when_no_images_are_selected(self, sdata, plot_context):
        """A layer with nothing selected of its type raises a lookup error naming that type."""
        image_layer = ImageLayer()
        ehandler = get_element_handler(sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'images' found"):
            image_layer.show(ehandler, plot_context)


class TestRasterLayer:
    """Coverage for the renderer loop the image and label image layers share."""

    @pytest.mark.parametrize(
        ("layer_cls", "element_type", "names"),
        [
            (ImageLayer, "images", ["test_b_image", "test_a_image"]),
            (LabelsLayer, "labels", ["test_nucleus_labels", "test_cells_labels"]),
        ],
        ids=["images", "labels"],
    )
    def test_renders_each_element_in_resolution_order_when_sample_holds_two(
        self, plot_context, layer_cls, element_type, names
    ):
        """Selecting by sample draws each element of the layer's type in resolution order."""
        labels = create_labels(LabelsConfig(shape=(32, 32), label_ids=(1, 9)))
        image = create_image(ImageConfig(shape=(32, 32)))
        sdata = SpatialData(
            images={"test_b_image": image, "test_a_image": image},
            labels={"test_nucleus_labels": labels, "test_cells_labels": labels},
        )
        ehandler = get_element_handler(sdata, sampleid="test", element_type=element_type)
        layer = layer_cls()
        #
        layer.show(ehandler, plot_context)
        #
        assert list(layer.renderers) == names
        assert len(plot_context.ax.images) == 2


class TestLabelsLayer:
    """Coverage for label image layer style inputs."""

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
