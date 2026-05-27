"""Unit tests for spatial layer helper APIs and orchestration."""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._spatial_layers import (
    ImageLayer,
    ShapesLayer,
    images,
    labels,
    layer,
    points,
    shapes,
)
from sidus.tools.elements._elements import DataElementType


class TestLayerHelpers:
    """Coverage for helper constructors returning ElementRequest objects."""

    def test_should_build_generic_layer_request_with_kwargs(self):
        """Layer helper should preserve selector fields and kwargs."""
        req = layer(
            element_type=DataElementType.IMAGES,
            element_id="sampleid_test_hires_image",
            sampleid="pt15",
            name="main",
            alpha=0.5,
        )
        assert req.element_type == DataElementType.IMAGES
        assert req.element_id == "sampleid_test_hires_image"
        assert req.sampleid == "pt15"
        assert req.name == "main"
        assert req.kwargs["alpha"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("helper", "expected_type"),
        [
            (images, DataElementType.IMAGES),
            (shapes, DataElementType.SHAPES),
            (points, DataElementType.POINTS),
            (labels, DataElementType.LABELS),
        ],
    )
    def test_should_build_typed_layer_requests(self, helper, expected_type):
        """Typed helper wrappers should set the expected element type."""
        req = helper(element_id="x")
        assert req.element_type == expected_type


class TestImageLayer:
    """Coverage for image layer show behavior and renderer delegation."""

    def test_should_return_early_when_images_are_not_visible(self, mocker):
        """ImageLayer.show should skip rendering when imvisible is False."""
        image_layer = ImageLayer(imshow_kwargs={"imvisible": False})
        ehandler = mocker.Mock()
        plot_context = mocker.Mock()
        image_layer.show(ehandler, plot_context)

    def test_should_raise_when_image_handler_missing(self, mocker):
        """ImageLayer.show should raise useful error when images are absent."""
        image_layer = ImageLayer()
        ehandler = mocker.Mock()
        ehandler.images = None
        ehandler.element_ids = ["missing"]
        with pytest.raises(ElementLookupError, match=r"No images found.*"):
            image_layer.show(ehandler, mocker.Mock())

    def test_should_delegate_each_image_id_to_renderer(self, mocker):
        """Image layer should render every selected image element id."""
        image_layer = ImageLayer()
        renderer = mocker.Mock()
        mocker.patch.object(image_layer, "get_renderer", return_value=renderer)

        ehandler = mocker.Mock()
        ehandler.images = mocker.Mock()
        ehandler.images.element_ids.return_value = ["im1", "im2"]

        image_layer.show(ehandler, mocker.Mock())

        assert renderer.render_image.call_count == 2


class TestShapesLayer:
    """Coverage for shapes layer error/skip/delegate behavior."""

    def test_should_raise_when_shapes_handler_missing(self, mocker):
        """ShapesLayer.show should raise useful error when shapes are absent."""
        shape_layer = ShapesLayer()
        ehandler = mocker.Mock()
        ehandler.shapes = None
        ehandler.element_ids = ["missing"]
        with pytest.raises(ElementLookupError, match=r"No shapes found.*"):
            shape_layer.show(ehandler, mocker.Mock())

    def test_should_skip_empty_shapes_and_render_non_empty(self, mocker):
        """Shapes layer should skip empty frames and render non-empty ones."""
        shape_layer = ShapesLayer()
        factory = mocker.Mock()
        mocker.patch.object(shape_layer, "get_renderer", return_value=factory)

        empty = gpd.GeoDataFrame({"geometry": []}, geometry="geometry")
        non_empty = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)]}, geometry="geometry"
        )

        render_instance = mocker.Mock()
        factory.resolve_shape_renderer.return_value = render_instance

        ehandler = mocker.Mock()
        ehandler.shapes = mocker.Mock()
        ehandler.shapes.get_shapes.return_value = {
            "empty": empty,
            "filled": non_empty,
        }

        shape_layer.show(ehandler, mocker.Mock())

        factory.resolve_shape_renderer.assert_called_once()
        render_instance.render.assert_called_once()
