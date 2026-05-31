"""Tests for datashader shapes rendering aggregation behavior."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point
from spatialdata.transformations.transformations import Identity

from sidus.plotting._spatial._base_styles import ShapeStyle
from sidus.plotting._spatial._shade import (
    DataShadeStyle,
    DiscreteDataShadeStyle,
)
from sidus.plotting._spatial._shapes_render import (
    DataShadeShapesRender,
    ShapesRendererFactory,
)
from sidus.tools.elements._elements import ShapesElement

# pylint: disable=protected-access


class TestDataShadeShapesRenderMethods:
    """Validate continuous aggregation renderer behavior."""

    def test_transform_geoms(self, points_gdf, plot_context):
        """Continuous column data should render as an image on the axis."""
        style = DataShadeStyle(data=points_gdf, column="value")
        render = DataShadeShapesRender(style, "shapes", plot_context)
        #
        render.transform_geoms()
        assert render._geom_data.equals(points_gdf)

    def test_shapes_get_canvas(self, points_gdf, plot_context):
        """Continuous column data should render as an image on the axis."""
        style = DataShadeStyle(data=points_gdf, column="value")
        render = DataShadeShapesRender(style, "shapes", plot_context)
        #
        width, height = render.compute_canvas_size()
        assert width == 2
        assert height == 2


class TestDataShadeShapesRenderContinuous:
    """Validate continuous aggregation renderer behavior."""

    def test_should_render_continuous_column_with_datashader(
        self, points_gdf, plot_context
    ):
        """Continuous column data should render as an image on the axis."""
        style = DataShadeStyle(data=points_gdf, column="value")
        plot_context.context.bbox = (0, 256, 0, 256)
        render = DataShadeShapesRender(style, "shapes", plot_context)

        render.render()

        assert len(plot_context.ax.images) == 1

    @pytest.mark.parametrize("agg_func", [None, "mean", "sum"])
    def test_should_render_continuous_agg_without_error(
        self, points_gdf, plot_context, agg_func
    ):
        """Continuous agg=None should render without raising errors."""
        style = DataShadeStyle(data=points_gdf, column="value", agg=agg_func)
        render = DataShadeShapesRender(style, "shapes", plot_context)
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1

    def test_should_render_continuous_agg_count_without_error(
        self, points_gdf, plot_context
    ):
        """Continuous agg='count' should render without raising errors."""
        points_gdf = points_gdf.copy()
        # Create non-uniform bin counts so count aggregation has non-zero span.
        points_gdf.loc[1, "geometry"] = points_gdf.loc[0, "geometry"]

        style = DataShadeStyle(data=points_gdf, column="value", agg="count")
        render = DataShadeShapesRender(style, "shapes", plot_context)
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestDataShadeShapesRenderDiscrete:
    """Validate discrete aggregation renderer behavior."""

    # pylint: disable=protected-access
    def test_should_render_discrete_column_with_datashader(
        self, points_gdf, plot_context
    ):
        """Discrete column data should render and coerce group dtype."""
        style = DiscreteDataShadeStyle(data=points_gdf, column="group")
        render = DataShadeShapesRender(style, "shapes", plot_context)
        plot_context.context.bbox = (0, 256, 0, 256)

        render.render()

        assert len(plot_context.ax.images) == 1
        assert str(render._geom_data["group"].dtype) == "category"

    @pytest.mark.parametrize("agg_func", [None, "count"])
    def test_should_render_discrete_agg_without_error(
        self, points_gdf, plot_context, agg_func
    ):
        """Discrete agg=None should render without raising errors."""
        style = DiscreteDataShadeStyle(
            data=points_gdf, column="group", agg=agg_func
        )
        render = DataShadeShapesRender(style, "shapes", plot_context)
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestDataShadeShapesRenderEdgeCases:
    """Validate edge cases for datashader shapes rendering."""

    # pylint: disable=protected-access
    def test_should_drop_na_before_building_agg_for_column(
        self, points_gdf, plot_context
    ):
        """Renderer should remove NA rows from selected aggregation column."""
        points_gdf = points_gdf.copy()
        points_gdf.loc[0, "value"] = pd.NA

        style = DataShadeStyle(data=points_gdf, column="value")
        render = DataShadeShapesRender(style, "shapes", plot_context)
        plot_context.context.bbox = (0, 256, 0, 256)

        render.render()

        assert len(render._geom_data) == 3


class TestShapesRendererFactory:
    """Validate renderer selection and shape key resolution behavior."""

    def _factory(self, mocker, plot_context, style=None):
        """Build a ShapesRendererFactory with mocked shape handlers."""
        shapes_handler = mocker.Mock()
        shapes_handler.get_element.return_value = ShapesElement.from_inputs(
            name="shape",
            element_id="shape_id",
            element_type="shapes",
        )
        return ShapesRendererFactory(
            shapes_handler=shapes_handler,
            plot_context=plot_context,
            style=style or ShapeStyle(),
        )

    @pytest.mark.parametrize(
        ("column_name", "expected"),
        [
            ("lname", "annos"),
            ("cellid", "cells"),
            ("cell_id", "cells"),
            ("spot_id", "spots"),
            (None, "shapes"),
        ],
    )
    def test_should_detect_shape_key_from_columns(
        self, mocker, plot_context, column_name, expected
    ):
        """Factory should classify shape types from standard id columns."""
        factory = self._factory(mocker, plot_context)
        data = {"geometry": [Point(0.0, 0.0)]}
        if column_name is not None:
            data[column_name] = ["x"]
        gdf = gpd.GeoDataFrame(data, geometry="geometry")
        _, out_type = factory._get_shape_key(gdf)
        assert out_type == expected

    def test_should_resolve_default_annotation_column_when_unset(
        self, mocker, plot_context
    ):
        """Annotation shapes should default plotting column to lname."""
        factory = self._factory(
            mocker, plot_context, style=ShapeStyle(column=None)
        )
        factory._resolve_column("annos")
        assert factory.style.column == "lname"

    def test_should_raise_for_unsupported_column_filter_type(
        self, mocker, plot_context
    ):
        """Unsupported column filter types should raise a clear ValueError."""
        factory = self._factory(
            mocker, plot_context, style=ShapeStyle(column=["x"])
        )
        with pytest.raises(ValueError, match="Unsupported column filter type"):
            factory._resolve_column("shapes")

    def test_should_choose_datashader_backend_when_over_threshold(
        self, mocker, plot_context
    ):
        """Auto backend should resolve to datashader for large shape tables."""
        style = ShapeStyle(
            backend="auto", datashader_threshold=1, column="value"
        )
        factory = self._factory(mocker, plot_context, style=style)
        gdf = gpd.GeoDataFrame(
            {
                "value": [1.0, 2.0],
                "geometry": [Point(0.0, 0.0), Point(1.0, 1.0)],
            },
            geometry="geometry",
        )
        gdf.attrs = {"transform": {"global": Identity()}}
        renderer = factory.resolve_shape_renderer("shape_id", gdf)
        assert isinstance(renderer, DataShadeShapesRender)

    def test_should_return_none_when_selected_column_is_all_nan(
        self, mocker, plot_context
    ):
        """Factory should skip rendering when color column is all NA."""
        style = ShapeStyle(column="value", backend="geopandas")
        factory = self._factory(mocker, plot_context, style=style)
        gdf = gpd.GeoDataFrame(
            {"value": [pd.NA], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        out = factory.resolve_shape_renderer("shape_id", gdf)
        assert out is None
