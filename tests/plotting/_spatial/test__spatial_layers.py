"""Unit tests for spatial layer helper APIs and orchestration."""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._spatial_layers import ImageLayer, ShapesLayer


class TestImageLayer:
    """Coverage for image layer show behavior and renderer delegation."""

    def test_should_raise_when_image_handler_elements_missing(self, mocker):
        """ImageLayer.show should raise useful error when images are absent."""
        image_layer = ImageLayer()
        element_handler = mocker.Mock()
        ehandler = mocker.Mock()
        ehandler.handler_for_element_type.return_value = element_handler
        element_handler.elements = None
        ehandler.element_ids = ["missing"]
        with pytest.raises(ElementLookupError, match="No images found"):
            image_layer.show(ehandler, mocker.Mock())

    def test_should_delegate_each_image_id_to_renderer(self, mocker):
        """Image layer should render every selected image element id."""
        image_layer = ImageLayer()
        factory = mocker.Mock()
        mocker.patch.object(image_layer, "get_renderer", return_value=factory)
        #
        render_instance = mocker.Mock()
        factory.resolve_renderer.return_value = render_instance

        ehandler = mocker.Mock()
        ehandler.images = mocker.Mock()
        ehandler.images.element_ids.return_value = ["im1", "im2"]

        image_layer.show(ehandler, mocker.Mock())
        factory.resolve_renderer.assert_has_calls(
            [mocker.call("im1"), mocker.call("im2")]
        )
        assert render_instance.render.call_count == 2


class TestShapesLayer:
    """Coverage for shapes layer error/skip/delegate behavior."""

    def test_should_raise_when_shapes_handler_elements_missing(self, mocker):
        """ShapesLayer.show should raise useful error when shapes are absent."""
        shape_layer = ShapesLayer()
        ehandler = mocker.Mock()
        ehandler.handler_for_element_type.return_value = mocker.Mock()
        ehandler.handler_for_element_type.return_value.elements = None
        ehandler.element_ids = ["missing"]
        with pytest.raises(ElementLookupError, match="No shapes found"):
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
        factory.resolve_renderer.return_value = render_instance

        ehandler = mocker.Mock()
        ehandler.shapes = mocker.Mock()
        ehandler.shapes.get_shapes.return_value = {
            "empty": empty,
            "filled": non_empty,
        }

        shape_layer.show(ehandler, mocker.Mock())

        factory.resolve_renderer.assert_called_once()
        render_instance.render.assert_called_once()
