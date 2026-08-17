"""Tests for datashader shapes rendering aggregation behavior."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point
from spatialdata.models import PointsModel
from spatialdata.transformations import Scale, get_transformation, set_transformation
from spatialdata.transformations.transformations import Identity

from sidus.plotting._spatial._shapes_render import (
    DatashaderRender,
    PointsRendererFactory,
    ShapesRendererFactory,
)
from sidus.plotting._spatial._shapes_styles import (
    DatashaderStyle,
    DiscreteDatashaderStyle,
    PointsStyle,
    ShapeStyle,
)
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler

# pylint: disable=protected-access


def _factory(mock_sdata, plot_context, style=None):
    """Build a ShapesRenderer with mocked shape handlers."""
    shapes_handler = ShapesHandler.from_inputs(mock_sdata, shapes="test_shapes")
    return ShapesRendererFactory(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style or ShapeStyle(),
    )


def _datashader_factory(mock_sdata, plot_context, ganno, style=None, categorical=None):
    """Build a ShapesRenderer with mocked shape handlers."""
    mock_sdata["shape_id"] = ganno
    shapes_handler = ShapesHandler.from_inputs(
        mock_sdata, shapes={"shape_id": {"name": "shape"}}
    )
    #
    style = style or ShapeStyle()
    style.backend = "datashader"
    style.categorical = categorical
    #
    return ShapesRendererFactory(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style,
    ).resolve_renderer("shape_id", ganno)


class TestDatashaderRenderContinuous:
    """Validate continuous aggregation renderer behavior."""

    def test_should_render_continuous_column_with_datashader(
        self, points_gdf, plot_context, mock_sdata
    ):
        """Continuous column data should render as an image on the axis."""
        style = DatashaderStyle(data=points_gdf, column="value")
        plot_context.context.bbox = (0, 256, 0, 256)
        render = _datashader_factory(
            mock_sdata, plot_context, points_gdf, style=style, categorical=False
        )
        render.render()
        assert len(plot_context.ax.images) == 1

    @pytest.mark.parametrize("agg_func", [None, "mean", "sum"])
    def test_should_render_continuous_agg_without_error(
        self, points_gdf, plot_context, agg_func, mock_sdata
    ):
        """Continuous agg=None should render without raising errors."""
        style = DatashaderStyle(data=points_gdf, column="value", agg=agg_func)
        render = _datashader_factory(
            mock_sdata, plot_context, points_gdf, style=style, categorical=False
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1

    def test_should_render_continuous_agg_count_without_error(
        self, points_gdf, plot_context, mock_sdata
    ):
        """Continuous agg='count' should render without raising errors."""
        points_gdf = points_gdf.copy()
        # Create non-uniform bin counts so count aggregation has non-zero span.
        points_gdf.loc[1, "geometry"] = points_gdf.loc[0, "geometry"]

        style = DatashaderStyle(data=points_gdf, column="value", agg="count")
        render = _datashader_factory(
            mock_sdata, plot_context, points_gdf, style=style, categorical=False
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestDatashaderRenderDiscrete:
    """Validate discrete aggregation renderer behavior."""

    def test_should_render_discrete_column_with_datashader(
        self, points_gdf, plot_context, mock_sdata
    ):
        """Discrete column data should render and coerce group dtype."""
        style = DiscreteDatashaderStyle(data=points_gdf, column="group")
        render = _datashader_factory(
            mock_sdata, plot_context, points_gdf, style=style, categorical=True
        )
        plot_context.context.bbox = (0, 256, 0, 256)

        render.render()

        assert len(plot_context.ax.images) == 1
        assert str(render.style.data["group"].dtype) == "category"

    @pytest.mark.parametrize("agg_func", [None, "count"])
    def test_should_render_discrete_agg_without_error(
        self, points_gdf, plot_context, agg_func, mock_sdata
    ):
        """Discrete agg=None should render without raising errors."""
        style = DiscreteDatashaderStyle(data=points_gdf, column="group", agg=agg_func)
        render = _datashader_factory(
            mock_sdata, plot_context, points_gdf, style=style, categorical=True
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestDatashaderRenderEdgeCases:
    """Validate edge cases for datashader shapes rendering."""

    def test_should_drop_na_before_building_agg_for_column(
        self, points_gdf, plot_context, mock_sdata
    ):
        """Renderer should remove NA rows from selected aggregation column."""
        points_gdf = points_gdf.copy()
        points_gdf.loc[0, "value"] = pd.NA

        style = DatashaderStyle(data=points_gdf, column="value")
        render = _datashader_factory(mock_sdata, plot_context, points_gdf, style=style)
        plot_context.context.bbox = (0, 256, 0, 256)

        render.render()

        assert len(render.style.data) == 3

    @pytest.mark.parametrize(
        ("origin", "expected_extent"),
        [
            ("upper", (0.0, 256.0, 256.0, 0.0)),
            ("lower", (0.0, 256.0, 0.0, 256.0)),
        ],
    )
    def test_should_place_canvas_row_zero_at_ymin_for_origin(
        self, points_gdf, plot_context, mock_sdata, origin, expected_extent
    ):
        """Datashader row 0 is ymin; imshow extent must honor the origin."""
        plot_context.update_styles(origin=origin)
        style = DatashaderStyle(data=points_gdf, column="value")
        render = _datashader_factory(
            mock_sdata, plot_context, points_gdf, style=style, categorical=False
        )
        canvas, extent = render._get_canvas()
        # the canvas aggregates with an ascending y range regardless of origin
        assert canvas.y_range == (0.0, 256.0)
        assert extent == pytest.approx(expected_extent)
        #
        render.render()
        image = plot_context.ax.images[0]
        assert image.origin == origin
        assert image.get_extent() == pytest.approx(expected_extent)


class TestShapesRendererFactory:
    """Validate renderer selection and shape key resolution behavior."""

    @pytest.mark.parametrize(
        ("column_name", "expected"),
        [
            ("lname", "annotations"),
            ("cellid", "cells"),
            ("cell_id", "cells"),
            ("spot_id", "spots"),
            (None, None),
        ],
    )
    def test_should_detect_shape_key_from_columns(
        self, mock_sdata, plot_context, column_name, expected
    ):
        """Factory should classify shape types from standard id columns."""
        factory = _factory(mock_sdata, plot_context)
        data = {"geometry": [Point(0.0, 0.0)]}
        if column_name is not None:
            data[column_name] = ["x"]
        gdf = gpd.GeoDataFrame(data, geometry="geometry")
        _, out_type = factory._get_shape_key(gdf)
        assert out_type == expected

    def test_should_resolve_default_annotation_column_when_unset(
        self, mock_sdata, plot_context
    ):
        """Annotation shapes should default plotting column to lname."""
        factory = _factory(mock_sdata, plot_context, style=ShapeStyle(column=None))
        data = {"geometry": [Point(0.0, 0.0)], "lname": ["thing"]}
        gdf = gpd.GeoDataFrame(data, geometry="geometry")
        factory._resolve_column_for_shapes(gdf, "annotations")
        assert factory.style.resolved_column == "lname"

    def test_should_choose_datashader_backend_when_over_threshold(
        self, mock_sdata, plot_context
    ):
        """Auto backend should resolve to datashader for large shape tables."""
        style = ShapeStyle(backend="auto", datashader_threshold=1, column="value")
        factory = _factory(mock_sdata, plot_context, style=style)
        gdf = gpd.GeoDataFrame(
            {
                "value": [1.0, 2.0],
                "geometry": [Point(0.0, 0.0), Point(1.0, 1.0)],
            },
            geometry="geometry",
        )
        gdf.attrs = {"transform": {"global": Identity()}}
        renderer = factory.resolve_renderer("test_shapes", gdf)
        assert isinstance(renderer, DatashaderRender)

    def test_should_return_none_when_selected_column_is_all_nan(
        self, mock_sdata, plot_context
    ):
        """Factory should skip rendering when color column is all NA."""
        style = ShapeStyle(column="value", backend="geopandas")
        factory = _factory(mock_sdata, plot_context, style=style)
        gdf = gpd.GeoDataFrame(
            {"value": [pd.NA], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        out = factory.resolve_renderer("test_shapes", gdf)
        assert out is None


def _with_column(sdata, name, series):
    """Replace ``test_points`` with a copy carrying an extra column (dask drops attrs)."""
    points = sdata["test_points"]
    sdata["test_points"] = PointsModel.parse(
        points.assign(**{name: series}),
        transformations=get_transformation(points, get_all=True),
    )


def _points_renderer(mock_sdata, plot_context, **handler_kwargs):
    """Resolve the points renderer for ``test_points`` through the handler."""
    points_handler = PointsHandler.from_inputs(
        mock_sdata, points="test_points", **handler_kwargs
    )
    panno = points_handler.get_points_tables()["test_points"]
    factory = PointsRendererFactory(
        points=points_handler, plot_context=plot_context, style=PointsStyle()
    )
    return factory.resolve_renderer("test_points", panno)


class TestPointsRendererFactory:
    """Validate style resolution for dask points elements."""

    @pytest.mark.parametrize(
        ("column", "expected_style"),
        [
            pytest.param(None, "DatashaderStyle", id="no-column"),
            pytest.param("x", "DatashaderStyle", id="continuous-column"),
            pytest.param("instance_id", "DiscreteDatashaderStyle", id="few-unique-int-column"),
            pytest.param("genes", "DiscreteDatashaderStyle", id="string-column"),
        ],
    )
    def test_resolves_datashader_style_when_column_varies(
        self, mock_sdata, plot_context, column, expected_style
    ):
        """The style is discrete for string or few-unique columns and continuous otherwise."""
        render = _points_renderer(mock_sdata, plot_context, column=column)
        #
        assert isinstance(render, DatashaderRender)
        assert type(render.style).__name__ == expected_style
        assert render.style.resolved_column == column
        assert "global" in get_transformation(render.style.data, get_all=True)

    def test_returns_none_when_selected_column_is_all_null(self, mock_sdata, plot_context):
        """No renderer is created when the coloring column has no values."""
        points = mock_sdata["test_points"]
        _with_column(mock_sdata, "empty", points["x"] * np.nan)
        #
        render = _points_renderer(mock_sdata, plot_context, column="empty")
        #
        assert render is None


class TestDatashaderRenderPoints:
    """Validate rendering of dask points elements."""

    @pytest.mark.parametrize("column", [None, "genes", "instance_id"])
    def test_renders_image_when_column_varies(self, mock_sdata, plot_context, column):
        """Rendering draws one image spanning the context bbox for any column type."""
        render = _points_renderer(mock_sdata, plot_context, column=column)
        raw_x = mock_sdata["test_points"]["x"].compute()
        raw_y = mock_sdata["test_points"]["y"].compute()
        plot_context.context.bbox = (min(raw_x), max(raw_x), min(raw_y), max(raw_y))
        # default origin is "upper": row 0 (ymin) is drawn at the top slot
        expected_extent = (min(raw_x), max(raw_x), max(raw_y), min(raw_y))
        #
        render.render()
        #
        assert len(plot_context.ax.images) == 1
        np.testing.assert_allclose(plot_context.ax.images[0].get_extent(), expected_extent)
        assert (plot_context.ax.images[0].get_array()[..., 3] > 0).any()

    def test_renders_transformed_coordinates_when_coordinate_system_is_scaled(
        self, mock_sdata, plot_context
    ):
        """Points are transformed into the plotting coordinate system before shading."""
        set_transformation(
            mock_sdata["test_points"], Scale([10, 10], axes=("x", "y")), "scaled"
        )
        raw_x = mock_sdata["test_points"]["x"].compute()
        plot_context.context.coordinate_system = "scaled"
        render = _points_renderer(mock_sdata, plot_context, coordinate_system="scaled")
        #
        render.render()
        #
        np.testing.assert_allclose(render.style.data["x"].compute(), raw_x * 10)
        assert len(plot_context.ax.images) == 1

    def test_drops_null_rows_when_column_has_missing_values(self, mock_sdata, plot_context):
        """Rows with a null coloring value are removed before aggregation."""
        points = mock_sdata["test_points"]
        score = points["x"].where(points["instance_id"] > 0)
        n_valid = int(score.notnull().sum().compute())
        _with_column(mock_sdata, "score", score)
        render = _points_renderer(mock_sdata, plot_context, column="score")
        #
        render.render()
        #
        assert 0 < n_valid < 100
        assert len(render.style.data.index) == n_valid
        assert not render.style.data["score"].isnull().any().compute()
