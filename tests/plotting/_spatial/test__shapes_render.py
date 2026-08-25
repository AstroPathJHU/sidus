"""Tests for datashader shapes rendering aggregation behavior."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection
from shapely.geometry import Point
from spatialdata.models import PointsModel
from spatialdata.transformations import Scale, get_transformation, set_transformation
from spatialdata.transformations.transformations import Identity

from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._shapes_render import (
    DatashaderRender,
    PointsRendererFactory,
    ShapesGeomRender,
    ShapesRendererFactory,
)
from sidus.plotting._spatial._shapes_styles import (
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    PointsStyle,
    ShapeStyle,
)
from sidus.tools.elements._elements import SpatialContext
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.utils._spatial import BBox

# pylint: disable=protected-access


def _factory(mock_sdata, plot_context, style=None):
    """Build a ShapesRenderer with mocked shape handlers."""
    shapes_handler = ShapesHandler.from_inputs(mock_sdata, shapes="test_shapes")
    return ShapesRendererFactory(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style or ShapeStyle(),
    )


def _datashader_factory(mock_sdata, plot_context, style=None, categorical=None):
    """Build a ShapesRenderer with mocked shape handlers."""
    shapes_handler = ShapesHandler.from_inputs(
        mock_sdata, shapes={"test_shapes": {"name": "shape"}}
    )
    style = style or ShapeStyle()
    style.backend = "datashader"
    style.categorical = categorical

    rng = np.random.default_rng(seed=42)
    mock_sdata["test_shapes"] = mock_sdata["test_shapes"]
    mock_sdata["test_shapes"]["value"] = rng.random(len(mock_sdata["test_shapes"]))

    return ShapesRendererFactory(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style,
    ).resolve_renderer("test_shapes", mock_sdata["test_shapes"])


class TestShapesGeomRender:
    """Validate boundary line-collection rendering for geometry shapes."""

    def test_clamps_boundary_alpha_when_edgealpha_near_one(self, polygon_small, plot_context):
        """Boundary alpha should clamp to 1.0 instead of exceeding matplotlib's range."""
        style = GeomStyle(column="phenotype", edgealpha=1.0)
        renderer = ShapesGeomRender(
            data=polygon_small, style=style, shape_key="test_shapes", plot_context=plot_context
        )
        renderer._column_boundaries(polygon_small)
        collections = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(collections) == 1
        assert collections[0].get_alpha() == pytest.approx(1.0)

    def test_skips_boundaries_when_all_geometries_are_points(self, points_gdf, plot_context):
        """Boundary drawing should skip cleanly when every geometry has an empty boundary."""
        style = GeomStyle(column="group")
        renderer = ShapesGeomRender(
            data=points_gdf, style=style, shape_key="test_points", plot_context=plot_context
        )
        renderer._column_boundaries(points_gdf)
        assert not any(isinstance(c, LineCollection) for c in plot_context.ax.collections)


class TestDatashaderRenderContinuous:
    """Validate continuous aggregation renderer behavior."""

    @pytest.fixture(autouse=True)
    def plot_context(self) -> PlotContext:
        """Build a minimal plot context with bbox and matplotlib axes."""
        context = SpatialContext(
            coordinate_system="global", bbox=BBox.from_input((0, 256, 0, 256))
        )
        out = PlotContext(context=context)
        out.create_axes()
        return out

    def test_should_render_continuous_column_with_datashader(
        self, mock_sdata_spots, plot_context
    ):
        """Continuous column data should render as an image on the axis."""
        style = DatashaderStyle(column="value")
        rng = np.random.default_rng(seed=42)
        mock_sdata_spots["test_shapes"]["value"] = rng.random(
            len(mock_sdata_spots["test_shapes"])
        )
        render = _datashader_factory(
            mock_sdata_spots, plot_context, style=style, categorical=False
        )
        render.render()
        assert len(plot_context.ax.images) == 1

    @pytest.mark.parametrize("agg_func", [None, "mean", "sum", "count"])
    def test_should_render_continuous_agg_without_error(
        self, mock_sdata_spots, plot_context, agg_func
    ):
        """Continuous agg=None should render without raising errors."""
        style = DatashaderStyle(column="value", agg=agg_func)
        rng = np.random.default_rng(seed=42)
        mock_sdata_spots["test_shapes"]["value"] = rng.random(
            len(mock_sdata_spots["test_shapes"])
        )
        render = _datashader_factory(
            mock_sdata_spots, plot_context, style=style, categorical=False
        )
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestDatashaderRenderDiscrete:
    """Validate discrete aggregation renderer behavior."""

    def test_should_render_discrete_column_with_datashader(
        self, mock_sdata_spots, plot_context
    ):
        """Discrete column data should render and coerce group dtype."""
        style = DiscreteDatashaderStyle(column="phenotype")
        render = _datashader_factory(
            mock_sdata_spots, plot_context, style=style, categorical=True
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        data = render.data.copy()
        render.style.get_agg_func(data)
        assert str(data["phenotype"].dtype) == "category"
        render.render()
        assert len(plot_context.ax.images) == 1

    @pytest.mark.parametrize("agg_func", [None, "count"])
    def test_should_render_discrete_agg_without_error(
        self, mock_sdata_spots, plot_context, agg_func
    ):
        """Discrete agg=None should render without raising errors."""
        style = DiscreteDatashaderStyle(column="phenotype", agg=agg_func)
        render = _datashader_factory(
            mock_sdata_spots, plot_context, style=style, categorical=True
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestDatashaderRenderEdgeCases:
    """Validate edge cases for datashader shapes rendering."""

    def test_should_drop_na_before_building_agg_for_column(self, mock_sdata, plot_context):
        """Renderer should remove NA rows from selected aggregation column."""
        mock_sdata["test_shapes"].loc[:, "data"] = np.arange(len(mock_sdata["test_shapes"]))
        mock_sdata["test_shapes"].loc["test_cell_1", "data"] = pd.NA
        style = DatashaderStyle(column="data")
        plot_context.context.bbox = (0, 256, 0, 256)
        render = _datashader_factory(mock_sdata, plot_context, style=style)
        data = render.resolve_data_values()
        assert len(data) == 7

    @pytest.mark.parametrize(
        ("origin", "expected_extent"),
        [
            ("upper", (0.0, 256.0, 256.0, 0.0)),
            ("lower", (0.0, 256.0, 0.0, 256.0)),
        ],
    )
    def test_should_place_canvas_row_zero_at_ymin_for_origin(
        self,
        mock_sdata,
        points_gdf,
        plot_context,
        origin,
        expected_extent,
    ):
        """Datashader row 0 is ymin; imshow extent must honor the origin."""
        plot_context.update_styles(origin=origin)
        style = DatashaderStyle(column="value")
        mock_sdata["test_shapes"] = points_gdf
        plot_context.context.bbox = (0, 256, 0, 256)
        render = _datashader_factory(mock_sdata, plot_context, style=style, categorical=False)
        canvas, extent = render._get_canvas(mock_sdata["test_shapes"])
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
        assert "global" in get_transformation(render.data, get_all=True)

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
        data = render.resolve_data_values()
        #
        np.testing.assert_allclose(data["x"].compute(), raw_x * 10)
        assert len(plot_context.ax.images) == 1

    def test_drops_null_rows_when_column_has_missing_values(self, mock_sdata, plot_context):
        """Rows with a null coloring value are removed before aggregation."""
        points = mock_sdata["test_points"]
        score = points["x"].where(points["instance_id"] > 0)
        n_valid = int(score.notnull().sum().compute())
        _with_column(mock_sdata, "score", score)
        render = _points_renderer(mock_sdata, plot_context, column="score")
        #
        data = render.resolve_data_values()
        #
        assert 0 < n_valid < 100
        assert len(data.index) == n_valid
        assert not data["score"].isnull().any().compute()
