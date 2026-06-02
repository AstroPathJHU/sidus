"""Tests for datashader shapes rendering aggregation behavior."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point
from spatialdata.transformations.transformations import Identity

from sidus.plotting._spatial._base_styles import ShapeStyle
from sidus.plotting._spatial._shapes_render import (
    ShapesDatashaderRender,
    ShapesRenderer,
)
from sidus.plotting._spatial._shapes_styles import (
    DatashaderStyle,
    DiscreteDatashaderStyle,
)
from sidus.tools.elements._elements import ShapesElement

# pylint: disable=protected-access


def _factory(mocker, plot_context, style=None):
    """Build a ShapesRenderer with mocked shape handlers."""
    shapes_handler = mocker.Mock()
    shapes_handler.get_element.return_value = ShapesElement.from_inputs(
        name="shape",
        element_id="shape_id",
        element_type="shapes",
    )
    return ShapesRenderer(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style or ShapeStyle(),
    )


def _datashader_factory(
    mocker, plot_context, ganno, style=None, categorical=None
):
    """Build a ShapesRenderer with mocked shape handlers."""
    shapes_handler = mocker.Mock()
    shapes_handler.get_element.return_value = ShapesElement.from_inputs(
        name="shape",
        element_id="shape_id",
        element_type="shapes",
    )
    #
    style = style or ShapeStyle()
    style.backend = "datashader"
    style.categorical = categorical
    #
    return ShapesRenderer(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style,
    ).resolve_shape_renderer("shape_id", ganno)


class TestShapesDatashaderRenderMethods:
    """Validate continuous aggregation renderer behavior."""

    def test_transform_geoms(self, points_gdf, plot_context, mocker):
        """Continuous column data should render as an image on the axis."""
        style = DatashaderStyle(data=points_gdf, column="value")
        render = _datashader_factory(
            mocker, plot_context, points_gdf, style=style
        )
        #
        render._transform_geometries()
        assert render.style.data.equals(points_gdf)


class TestShapesDatashaderRenderContinuous:
    """Validate continuous aggregation renderer behavior."""

    def test_should_render_continuous_column_with_datashader(
        self, points_gdf, plot_context, mocker
    ):
        """Continuous column data should render as an image on the axis."""
        style = DatashaderStyle(data=points_gdf, column="value")
        plot_context.context.bbox = (0, 256, 0, 256)
        render = _datashader_factory(
            mocker, plot_context, points_gdf, style=style, categorical=False
        )
        render.render()
        assert len(plot_context.ax.images) == 1

    @pytest.mark.parametrize("agg_func", [None, "mean", "sum"])
    def test_should_render_continuous_agg_without_error(
        self, points_gdf, plot_context, agg_func, mocker
    ):
        """Continuous agg=None should render without raising errors."""
        style = DatashaderStyle(data=points_gdf, column="value", agg=agg_func)
        render = _datashader_factory(
            mocker, plot_context, points_gdf, style=style, categorical=False
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1

    def test_should_render_continuous_agg_count_without_error(
        self, points_gdf, plot_context, mocker
    ):
        """Continuous agg='count' should render without raising errors."""
        points_gdf = points_gdf.copy()
        # Create non-uniform bin counts so count aggregation has non-zero span.
        points_gdf.loc[1, "geometry"] = points_gdf.loc[0, "geometry"]

        style = DatashaderStyle(data=points_gdf, column="value", agg="count")
        render = _datashader_factory(
            mocker, plot_context, points_gdf, style=style, categorical=False
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestShapesDatashaderRenderDiscrete:
    """Validate discrete aggregation renderer behavior."""

    # pylint: disable=protected-access
    def test_should_render_discrete_column_with_datashader(
        self, points_gdf, plot_context, mocker
    ):
        """Discrete column data should render and coerce group dtype."""
        style = DiscreteDatashaderStyle(data=points_gdf, column="group")
        render = _datashader_factory(
            mocker, plot_context, points_gdf, style=style, categorical=True
        )
        plot_context.context.bbox = (0, 256, 0, 256)

        render.render()

        assert len(plot_context.ax.images) == 1
        assert str(render.style.data["group"].dtype) == "category"

    @pytest.mark.parametrize("agg_func", [None, "count"])
    def test_should_render_discrete_agg_without_error(
        self, points_gdf, plot_context, agg_func, mocker
    ):
        """Discrete agg=None should render without raising errors."""
        style = DiscreteDatashaderStyle(
            data=points_gdf, column="group", agg=agg_func
        )
        render = _datashader_factory(
            mocker, plot_context, points_gdf, style=style, categorical=True
        )
        plot_context.context.bbox = (0, 256, 0, 256)
        render.render()
        assert len(plot_context.ax.images) >= 1


class TestShapesDatashaderRenderEdgeCases:
    """Validate edge cases for datashader shapes rendering."""

    def test_should_drop_na_before_building_agg_for_column(
        self, points_gdf, plot_context, mocker
    ):
        """Renderer should remove NA rows from selected aggregation column."""
        points_gdf = points_gdf.copy()
        points_gdf.loc[0, "value"] = pd.NA

        style = DatashaderStyle(data=points_gdf, column="value")
        render = _datashader_factory(
            mocker, plot_context, points_gdf, style=style
        )
        plot_context.context.bbox = (0, 256, 0, 256)

        render.render()

        assert len(render.style.data) == 3


class TestShapesRendererFactory:
    """Validate renderer selection and shape key resolution behavior."""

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
        factory = _factory(mocker, plot_context)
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
        factory = _factory(mocker, plot_context, style=ShapeStyle(column=None))
        factory._resolve_column("annos")
        assert factory.style.column == "lname"

    def test_should_raise_for_unsupported_column_filter_type(
        self, mocker, plot_context
    ):
        """Unsupported column filter types should raise a clear ValueError."""
        factory = _factory(mocker, plot_context, style=ShapeStyle(column=["x"]))
        with pytest.raises(ValueError, match="Unsupported column filter type"):
            factory._resolve_column("shapes")

    def test_should_choose_datashader_backend_when_over_threshold(
        self, mocker, plot_context
    ):
        """Auto backend should resolve to datashader for large shape tables."""
        style = ShapeStyle(
            backend="auto", datashader_threshold=1, column="value"
        )
        factory = _factory(mocker, plot_context, style=style)
        gdf = gpd.GeoDataFrame(
            {
                "value": [1.0, 2.0],
                "geometry": [Point(0.0, 0.0), Point(1.0, 1.0)],
            },
            geometry="geometry",
        )
        gdf.attrs = {"transform": {"global": Identity()}}
        renderer = factory.resolve_shape_renderer("shape_id", gdf)
        assert isinstance(renderer, ShapesDatashaderRender)

    def test_should_return_none_when_selected_column_is_all_nan(
        self, mocker, plot_context
    ):
        """Factory should skip rendering when color column is all NA."""
        style = ShapeStyle(column="value", backend="geopandas")
        factory = _factory(mocker, plot_context, style=style)
        gdf = gpd.GeoDataFrame(
            {"value": [pd.NA], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        out = factory.resolve_shape_renderer("shape_id", gdf)
        assert out is None
