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


class TestImageLayer:
    """Coverage for image layer show behavior and renderer delegation."""

    def test_raises_lookup_error_when_no_images_are_selected(self, sdata, plot_context):
        """ImageLayer.show should raise useful error when images are absent."""
        image_layer = ImageLayer()
        ehandler = get_element_handler(sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'images' found"):
            image_layer.show(ehandler, plot_context)

    @pytest.mark.parametrize(
        ("sdata_image", "image_names"),
        [
            pytest.param(1, ["test_hires_image"], id="one-image"),
            pytest.param(2, ["test_hires_image", "test_1_image"], id="two-images"),
        ],
        indirect=["sdata_image"],
    )
    def test_renders_every_selected_image_element(
        self, sdata_image, image_names, plot_context
    ):
        """Image layer draws one image per selected element id."""
        image_layer = ImageLayer()
        ehandler = get_element_handler(sdata_image, images=image_names)
        #
        image_layer.show(ehandler, plot_context)
        #
        assert sorted(image_layer.renderers) == sorted(image_names)
        assert len(plot_context.ax.images) == len(image_names)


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

    def test_style_takes_labels_kwargs_then_updates(self):
        """``labels_kwargs`` and ``update_style`` land on the label image style's fields."""
        labels_layer = LabelsLayer(labels_kwargs={"cmap": "tab20", "alpha": 0.3})
        #
        labels_layer.update_style(color="red", interpolation="bilinear")
        #
        style = labels_layer.style
        assert isinstance(style, LabelsStyle)
        assert (style.cmap, style.alpha, style.color) == ("tab20", 0.3, "red")
        assert style.kwargs == {"interpolation": "bilinear"}


class TestShapesLayer:
    """Coverage for shapes layer error/skip/delegate behavior."""

    def test_raises_lookup_error_when_no_shapes_are_selected(self, sdata_image, plot_context):
        """ShapesLayer.show should raise useful error when shapes are absent."""
        shape_layer = ShapesLayer()
        ehandler = get_element_handler(sdata_image, images="test_hires_image")
        with pytest.raises(ElementLookupError, match="No 'shapes' found"):
            shape_layer.show(ehandler, plot_context)

    def test_skips_empty_shape_frames_and_renders_non_empty_ones(self, sdata, plot_context):
        """A selection that filters an element to no rows gets no renderer.

        The non-empty element is still drawn.
        """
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
    """Coverage for points layer error/keep/delegate behavior."""

    def test_raises_lookup_error_when_no_points_are_selected(self, sdata, plot_context):
        """PointsLayer.show should raise useful error when points are absent."""
        points_layer = PointsLayer()
        ehandler = get_element_handler(sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'points' found"):
            points_layer.show(ehandler, plot_context)

    def test_renders_every_selected_points_element(self, sdata, plot_context):
        """Two selected points elements each get a renderer and a drawn image."""
        points_layer = PointsLayer()
        sdata["other_points"] = sdata["test_points"]
        ehandler = get_element_handler(sdata, points=["test_points", "other_points"])
        #
        points_layer.show(ehandler, plot_context)
        #
        assert sorted(points_layer.renderers) == ["other_points", "test_points"]
        assert len(plot_context.ax.images) == 2

    def test_keeps_a_draw_nothing_renderer_when_the_selection_is_empty(
        self, sdata, plot_context
    ):
        """An empty selection leaves a draw-nothing renderer rather than being dropped.

        Emptiness is decided in the render path, so the layer has no reason to know
        about it; how many passes that costs is the renderer's own contract.
        """
        points_layer = PointsLayer()
        ehandler = get_element_handler(sdata, points="test_points", where={"genes": "missing"})
        #
        points_layer.show(ehandler, plot_context)
        #
        assert "test_points" in points_layer.renderers
        assert not plot_context.ax.images
