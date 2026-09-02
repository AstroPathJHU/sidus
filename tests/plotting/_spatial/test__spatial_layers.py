"""Unit tests for spatial layer helper APIs and orchestration."""

import dask.dataframe as dd
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from sidus.logging.exceptions import ElementLookupError
from sidus.plotting._spatial._spatial_layers import ImageLayer, PointsLayer, ShapesLayer
from sidus.tools.handlers._handler import get_element_handler


class TestImageLayer:
    """Coverage for image layer show behavior and renderer delegation."""

    def test_should_raise_when_image_handler_elements_missing(self, mock_sdata, plot_context):
        """ImageLayer.show should raise useful error when images are absent."""
        image_layer = ImageLayer()
        # create an element handler with no images (shapes only)
        ehandler = get_element_handler(mock_sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'images' found"):
            image_layer.show(ehandler, plot_context)

    @pytest.mark.parametrize(
        ("mock_sdata_image", "image_names"),
        [(1, ["test_hires_image"]), (2, ["test_hires_image", "test_1_image"])],
        indirect=["mock_sdata_image"],
    )
    def test_should_delegate_each_image_id_to_renderer(
        self, mock_sdata_image, image_names, plot_context, mocker
    ):
        """Image layer should render every selected image element id."""
        image_layer = ImageLayer()
        ehandler = get_element_handler(mock_sdata_image, images=image_names)
        factory = mocker.Mock()
        mocker.patch.object(image_layer, "get_renderer", return_value=factory)
        #
        render_instance = mocker.Mock()
        factory.resolve_renderer.return_value = render_instance

        ehandler = mocker.Mock()
        ehandler.images = mocker.Mock()
        ehandler.images.element_ids.return_value = image_names

        image_layer.show(ehandler, plot_context)
        factory.resolve_renderer.assert_has_calls([mocker.call(name) for name in image_names])
        assert render_instance.render.call_count == len(image_names)


class TestShapesLayer:
    """Coverage for shapes layer error/skip/delegate behavior."""

    def test_should_raise_when_shapes_handler_elements_missing(
        self, mock_sdata_image, plot_context
    ):
        """ShapesLayer.show should raise useful error when shapes are absent."""
        shape_layer = ShapesLayer()
        # create an element handler with no shapes (images only)
        ehandler = get_element_handler(mock_sdata_image, images="hires_image")
        with pytest.raises(ElementLookupError, match="No 'shapes' found"):
            shape_layer.show(ehandler, plot_context)

    def test_should_skip_empty_shapes_and_render_non_empty(self, mocker):
        """Shapes layer should skip empty frames and render non-empty ones."""
        shape_layer = ShapesLayer()
        factory = mocker.Mock()
        mocker.patch.object(shape_layer, "get_renderer", return_value=factory)

        empty = gpd.GeoDataFrame({"geometry": []}, geometry="geometry")
        non_empty = gpd.GeoDataFrame({"geometry": [Point(0.0, 0.0)]}, geometry="geometry")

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


class TestPointsLayer:
    """Coverage for points layer error/skip/delegate behavior."""

    def test_should_raise_when_points_handler_elements_missing(self, mock_sdata, plot_context):
        """PointsLayer.show should raise useful error when points are absent."""
        points_layer = PointsLayer()
        ehandler = get_element_handler(mock_sdata, shapes="test_shapes")
        with pytest.raises(ElementLookupError, match="No 'points' found"):
            points_layer.show(ehandler, plot_context)

    def test_should_resolve_renderers_for_every_selection(self, mocker):
        """Points layer defers emptiness to the render path and resolves every frame."""
        points_layer = PointsLayer()
        factory = mocker.Mock()
        mocker.patch.object(points_layer, "get_renderer", return_value=factory)

        empty = dd.from_pandas(pd.DataFrame({"x": [], "y": []}), npartitions=1)
        non_empty = dd.from_pandas(pd.DataFrame({"x": [0.0], "y": [0.0]}), npartitions=1)

        render_instance = mocker.Mock()
        factory.resolve_renderer.return_value = render_instance

        ehandler = mocker.Mock()
        ehandler.points = mocker.Mock()
        ehandler.points.get_points_tables.return_value = {"empty": empty, "filled": non_empty}

        points_layer.show(ehandler, mocker.Mock())

        factory.resolve_renderer.assert_has_calls(
            [
                mocker.call("empty", empty),
                mocker.call("filled", non_empty),
            ]
        )
        assert render_instance.render.call_count == 2

    def test_should_keep_the_renderer_for_an_empty_selection(self, mock_sdata, plot_context):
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
