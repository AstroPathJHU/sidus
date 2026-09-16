"""Tests for datashader and geopandas shapes rendering behavior.

Renderer selection, style classification, and drawing are covered through the
factories' public ``resolve_renderer`` and the renderers' ``render`` surface.
Style construction rules live in ``test__shapes_styles.py``.
"""

from collections.abc import MutableMapping
from types import MappingProxyType
from typing import Any

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from IPython.lib.pretty import pretty
from matplotlib.collections import LineCollection
from pandas import CategoricalDtype
from shapely.geometry import Point
from spatialdata.models import PointsModel
from spatialdata.transformations import Scale, get_transformation, set_transformation
from spatialdata.transformations.transformations import Identity

from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._shapes_render import (
    DatashaderRenderer,
    GeometryRenderer,
    PointsRendererFactory,
    ShapesRendererFactory,
)
from sidus.plotting._spatial._shapes_styles import (
    AnnoGeomsStyle,
    CellsPointsGeomStyle,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    PointsGeomStyle,
    PointsStyle,
    ShapeStyle,
    SpotsGeomStyle,
)
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.utils import _spatial as sp
from tests._factories import SpotPolygonConfig, create_polygons


class TestGeometryRenderer:
    """Validate boundary line-collection rendering for geometry shapes."""

    def _style(
        self,
        column="phenotype",
        kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        **extra,
    ) -> ShapeStyle:
        """A style with a column and a matched alpha for the fill and outline."""
        kwargs = dict(kwargs)
        kwargs.setdefault("alpha", 0.6)
        kwargs.setdefault("edgealpha", 0.6)
        return ShapeStyle(column=column, kwargs=kwargs, **extra)

    @staticmethod
    def _assert_drawn_colors(
        plot_context: PlotContext, renderer: GeometryRenderer, test_len: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the polygon fill RGBA and the boundary outline RGBA drawn on ``ax``."""
        __tracebackhide__ = True  # pylint: disable=unused-variable
        #
        renderer.render()
        #
        for collection in plot_context.ax.collections:
            collection.update_scalarmappable()
        fills = [c for c in plot_context.ax.collections if not isinstance(c, LineCollection)]
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        fills, outlines = fills[0].get_facecolors(), outlines[0].get_edgecolors()
        assert np.allclose(fills, outlines)
        if test_len is not None:
            assert len(outlines) == test_len

    def test_matches_outlines_to_fills_for_string_column(self, sdata, plot_context):
        """The previously safe plain-string column must keep agreeing."""
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=self._style(),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        #
        self._assert_drawn_colors(plot_context, renderer)

    def test_matches_outlines_to_fills_for_non_lexicographic_categories(
        self, sdata, plot_context
    ):
        """A pre-categorised column must colour outlines by its own category order."""
        shapes = sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=self._style(),
        ).resolve_renderer("test_shapes", shapes)
        #
        self._assert_drawn_colors(plot_context, renderer)

    def test_maintain_correct_outline_rendering_when_cats_are_missing_or_geoms_mixed(
        self, sdata, plot_context
    ):
        """A category as points does not rescale polygons; missing cats are not outlined."""
        shapes = sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        #
        without_boundary = shapes["phenotype"] == "Macrophage"
        shapes.loc[without_boundary, "geometry"] = shapes.loc[
            without_boundary, "geometry"
        ].centroid
        shapes.loc[shapes.index[:2], "phenotype"] = None
        #
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=self._style(),
        ).resolve_renderer("test_shapes", shapes)
        #
        self._assert_drawn_colors(
            plot_context, renderer, test_len=len(shapes.index) - (2 + sum(without_boundary))
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({}, id="default"),
            pytest.param({"vmin": 0.0, "vmax": 100.0}, id="explicit_limits"),
        ],
    )
    def test_matches_outlines_to_fills_for_continuous_column(
        self, sdata, plot_context, kwargs
    ):
        """Continuous outlines must share the fills' full-column normalization."""
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=self._style(column="score", categorical=False, kwargs=kwargs),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        #
        self._assert_drawn_colors(plot_context, renderer)

    def test_skips_boundary_lines_when_all_geometries_are_points(
        self, spot_shapes, plot_context
    ):
        """Point geometries have empty boundaries, so a render draws no line collection."""
        renderer = GeometryRenderer(
            data=spot_shapes,
            style=GeomStyle(column="group", backend="geopandas"),
            plot_context=plot_context,
        )
        renderer.render()
        assert plot_context.ax.collections
        assert not any(isinstance(c, LineCollection) for c in plot_context.ax.collections)

    @pytest.mark.parametrize("edgealpha", [0.4, 1.0])
    def test_draws_column_boundaries_at_the_configured_edge_alpha(
        self, sdata, plot_context, edgealpha
    ):
        """Column-coloured boundaries must use ``edgealpha`` unchanged."""
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=self._style(kwargs={"edgealpha": edgealpha}),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        #
        renderer.render()
        #
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert outlines[0].get_alpha() == pytest.approx(edgealpha)


class TestDatashaderRenderer:
    """Validate aggregation renderer behavior."""

    @pytest.mark.parametrize(
        ("agg_func", "categorical"),
        [
            (None, False),
            ("mean", False),
            ("sum", False),
            ("count", False),
            (None, True),
            ("count", True),
        ],
    )
    def test_renders_discrete_or_continuous_column_when_agg_varies_drops_na(
        self, plot_context, agg_func, categorical
    ):
        """A column renders one image for the default and named aggs."""
        sdata_spots = create_polygons(SpotPolygonConfig(as_spatialdata=True))
        sdata_spots["test_shapes"].loc["test_spot_1", "score"] = pd.NA
        #
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata_spots, shapes="test_shapes"),
            plot_context=plot_context,
            style=DatashaderStyle(
                column="score", agg=agg_func, categorical=categorical, backend="datashader"
            ),
        ).resolve_renderer("test_shapes", sdata_spots["test_shapes"])
        data = renderer.resolve_data_values()
        renderer.render()
        assert len(plot_context.ax.images) == 1
        assert len(sdata_spots["test_shapes"]) == 6
        assert len(data) == 5

    def test_keeps_stored_polygons_when_resolving_data_values(self, sdata, plot_context):
        """Centroid conversion happens on a per-render copy, not the stored frame."""
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=DatashaderStyle(backend="datashader"),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        #
        out = renderer.resolve_data_values()
        assert (out.geometry.geom_type == "Point").all()
        assert (renderer.data.geometry.geom_type == "Polygon").all()


class TestDatashaderCanvasDerivesFromElement:
    """A canvas comes from its element's bounds and density, not the viewport."""

    def test_aggregates_over_the_element_extent_not_the_viewport(
        self, sdata, spot_shapes, plot_context
    ):
        """The canvas ranges follow the element's own bounds, not the plot bbox."""
        plot_context.context.bbox = (0, 2, 0, 8)
        sdata["test_shapes"] = spot_shapes
        #
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=DatashaderStyle(column="value", categorical=False, backend="datashader"),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        data = renderer.resolve_data_values()
        renderer._resolve_cache_keys(data)
        #
        canvas = renderer._get_canvas()
        bbox = sdata["test_shapes"].total_bounds
        assert canvas.x_range == pytest.approx((bbox[0], bbox[2]))
        assert canvas.y_range == pytest.approx((bbox[1], bbox[3]))

    @pytest.mark.parametrize("origin", ["upper", "lower"])
    def test_places_canvas_row_zero_at_ymin_for_origin(
        self, sdata, spot_shapes, plot_context, origin
    ):
        """Datashader row 0 is always ymin; the imshow extent honors the origin."""
        plot_context.update_styles(origin=origin)
        plot_context.context.bbox = (0, 2, 0, 8)
        sdata["test_shapes"] = spot_shapes
        #
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=DatashaderStyle(column="value", categorical=False, backend="datashader"),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        data = renderer.resolve_data_values()
        renderer._resolve_cache_keys(data)
        #
        canvas = renderer._get_canvas()
        extent = renderer.plot_context.axes_style.bounds_to_extent(renderer._canvas_extent)
        #
        bbox = sdata["test_shapes"].total_bounds
        assert canvas.y_range == pytest.approx((bbox[1], bbox[3]))
        expected = (
            (bbox[0], bbox[2], bbox[3], bbox[1])
            if origin == "upper"
            else (bbox[0], bbox[2], bbox[1], bbox[3])
        )
        assert extent == pytest.approx(expected)
        #
        renderer.render()
        image = plot_context.ax.images[0]
        assert image.origin == origin
        assert image.get_extent() == pytest.approx(expected)

    def test_keeps_the_viewport_bbox_when_the_element_extent_is_cached(
        self, sdata, spot_shapes, plot_context
    ):
        """The cached element extent stays internal and never becomes the plot bbox."""
        plot_context.context.bbox = (0, 2, 0, 8)
        sdata["test_shapes"] = spot_shapes
        #
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=DatashaderStyle(column="value", categorical=False, backend="datashader"),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        renderer.resolve_data_values()
        before = plot_context.context.bbox
        renderer.render()
        assert plot_context.context.bbox == before

    def test_repr_prints_string_before_resolution_and_the_resolved_resolution_after(
        self, sdata, spot_shapes, plot_context
    ):
        """The repr's canvas line says "Data Extent" before and the canvas size after."""
        plot_context.context.bbox = (0, 2, 0, 8)
        sdata["test_shapes"] = spot_shapes
        renderer = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=DatashaderStyle(column="value", categorical=False, backend="datashader"),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        assert "canvas_size: 'Data Extent'" in pretty(renderer)
        renderer.render()
        width, height = renderer._canvas_size
        assert f"canvas_size: ({width}, {height})" in pretty(renderer)
        data = renderer.resolve_data_values()
        renderer._resolve_cache_keys(data)
        canvas = renderer._get_canvas()
        assert width == canvas.plot_width
        assert height == canvas.plot_height


class TestShapesRendererFactory:
    """Validate renderer selection and shape classification behavior."""

    @pytest.mark.parametrize(
        ("extra_columns", "expected_style"),
        [
            pytest.param({"lname": ["x"]}, AnnoGeomsStyle, id="annotation-by-lname"),
            pytest.param({"cellid": ["x"]}, CellsPointsGeomStyle, id="cells-by-cellid"),
            pytest.param({"cell_id": ["x"]}, CellsPointsGeomStyle, id="cells-by-cell-id"),
            pytest.param({"spot_id": ["x"]}, SpotsGeomStyle, id="spots-by-spot-id"),
            pytest.param({}, PointsGeomStyle, id="no-id-column-plain-points"),
        ],
    )
    def test_resolves_style_class_from_shape_id_columns(
        self, sdata, plot_context, extra_columns, expected_style
    ):
        """The factory classifies shapes by their standard id columns into typed styles."""
        factory = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=ShapeStyle(),
        )
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)], **extra_columns}, geometry="geometry"
        )
        renderer = factory.resolve_renderer("test_shapes", gdf)
        assert isinstance(renderer.style, expected_style)

    def test_defaults_annotation_column_to_lname_when_unset(self, sdata, plot_context):
        """Annotation shapes default their plotting column to lname."""
        factory = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=ShapeStyle(column=None),
        )
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)], "lname": ["thing"]}, geometry="geometry"
        )
        renderer = factory.resolve_renderer("test_shapes", gdf)
        assert renderer.style.resolved_column == "lname"

    def test_chooses_datashader_backend_when_over_threshold(self, sdata, plot_context):
        """Auto backend should resolve to datashader for large shape tables."""
        factory = ShapesRendererFactory(
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
            style=ShapeStyle(backend="auto", datashader_threshold=1, column="value"),
        )
        gdf = gpd.GeoDataFrame(
            {
                "value": [1.0, 2.0],
                "geometry": [Point(0.0, 0.0), Point(1.0, 1.0)],
            },
            geometry="geometry",
        )
        gdf.attrs = {"transform": {"global": Identity()}}
        renderer = factory.resolve_renderer("test_shapes", gdf)
        assert isinstance(renderer, DatashaderRenderer)


def _with_column(sdata, name, series):
    """Replace ``test_points`` with a copy carrying an extra column (dask drops attrs)."""
    points = sdata["test_points"]
    sdata["test_points"] = PointsModel.parse(
        points.assign(**{name: series}),
        transformations=get_transformation(points, get_all=True),
    )


def _points_factory(sdata, plot_context, style=None, **handler_kwargs):
    """Build the points factory and the frame it resolves, computing nothing."""
    points_handler = PointsHandler.from_inputs(sdata, points="test_points", **handler_kwargs)
    panno = points_handler.get_points_tables()["test_points"]
    factory = PointsRendererFactory(
        handler=points_handler, plot_context=plot_context, style=style or PointsStyle()
    )
    return factory, panno


class TestPointsRendererFactory:
    """Validate style resolution for dask points elements."""

    @pytest.mark.parametrize(
        ("column", "expected_style"),
        [
            pytest.param(None, DatashaderStyle, id="no-column"),
            pytest.param("x", DatashaderStyle, id="continuous-column"),
            pytest.param("instance_id", DiscreteDatashaderStyle, id="few-unique-int-column"),
            pytest.param("genes", DiscreteDatashaderStyle, id="string-column"),
        ],
    )
    def test_resolves_datashader_style_when_column_varies(
        self, sdata, plot_context, column, expected_style
    ):
        """The style is discrete for string or few-unique columns and continuous otherwise."""
        factory, panno = _points_factory(sdata, plot_context, column=column)
        render = factory.resolve_renderer("test_points", panno)
        #
        assert isinstance(render, DatashaderRenderer)
        assert isinstance(render.style, expected_style)
        assert render.style.resolved_column == column
        assert "global" in get_transformation(render.data, get_all=True)

    @pytest.mark.parametrize(
        "dtype",
        [
            pytest.param("float64", id="numeric"),
            pytest.param("string", id="string"),
            pytest.param("category", id="unknown-categorical"),
        ],
    )
    def test_returns_none_when_selected_column_is_all_null(self, sdata, plot_context, dtype):
        """No renderer is created when the coloring column has no values."""
        points = sdata["test_points"]
        col = points["genes_anno"].where(points["x"].isnull()).astype(dtype)
        _with_column(sdata, "empty", col)
        #
        factory, panno = _points_factory(sdata, plot_context, column="empty")
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render is None

    def test_returns_none_when_selected_column_is_all_null_with_categories_false(
        self, sdata, plot_context
    ):
        """No renderer is created when the coloring column has no values."""
        points = sdata["test_points"]
        col = points["genes_anno"].where(points["x"].isnull()).astype("float64")
        _with_column(sdata, "empty", col)
        #
        factory, panno = _points_factory(
            sdata, plot_context, column="empty", style=PointsStyle(categorical=False)
        )
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render is None

    def test_returns_none_when_an_all_null_column_still_declares_categories(
        self, sdata, plot_context
    ):
        """Declared categories are not values: the column has nothing to colour by."""
        points = sdata["test_points"]
        col = (
            points["genes_anno"]
            .where(points["x"].isnull())
            .astype(CategoricalDtype(["absent"]))
        )
        _with_column(sdata, "empty", col)
        #
        factory, panno = _points_factory(sdata, plot_context, column="empty")
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render is None

    @pytest.mark.parametrize("column", ["genes_anno", "instance_id"])
    def test_types_the_rendered_frame_without_retyping_the_handlers_frame(
        self, sdata, plot_context, column
    ):
        """The renderer and handler's frames are untouched."""
        factory, panno = _points_factory(sdata, plot_context, column=column)
        source_dtype = panno[column].dtype
        #
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render.data[column].dtype == source_dtype
        assert panno[column].dtype == source_dtype


class TestDatashaderRendererPoints:
    """Validate rendering of dask points elements."""

    @pytest.mark.parametrize("column", [None, "genes", "instance_id"])
    def test_renders_image_when_column_varies(self, sdata, plot_context, column):
        """Rendering draws one image spanning the context bbox for any column type."""
        factory, panno = _points_factory(sdata, plot_context, column=column)
        render = factory.resolve_renderer("test_points", panno)
        raw_x = sdata["test_points"]["x"].compute()
        raw_y = sdata["test_points"]["y"].compute()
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
        self, sdata, plot_context
    ):
        """Points are transformed into the plotting coordinate system before shading."""
        set_transformation(sdata["test_points"], Scale([10, 10], axes=("x", "y")), "scaled")
        raw_x = sdata["test_points"]["x"].compute()
        plot_context.context.coordinate_system = "scaled"
        factory, panno = _points_factory(sdata, plot_context, coordinate_system="scaled")
        render = factory.resolve_renderer("test_points", panno)
        #
        render.render()
        data = render.resolve_data_values()
        #
        np.testing.assert_allclose(data["x"].compute(), raw_x * 10)
        assert len(plot_context.ax.images) == 1

    def test_drops_null_rows_when_column_has_missing_values(self, sdata, plot_context):
        """Rows with a null coloring value are removed before aggregation."""
        points = sdata["test_points"]
        score = points["x"].where(points["instance_id"] > 0)
        n_valid = int(score.notnull().sum().compute())
        _with_column(sdata, "score", score)
        factory, panno = _points_factory(sdata, plot_context, column="score")
        render = factory.resolve_renderer("test_points", panno)
        #
        data = render.resolve_data_values()
        #
        assert 0 < n_valid < 100
        assert len(data.index) == n_valid
        assert not data["score"].isnull().any().compute()

    def test_renders_when_only_a_later_partition_matches_the_selection(
        self, sdata, plot_context
    ):
        """A multi-partition selection draws the same pixels as a single-partition one."""
        factory, panno = _points_factory(sdata, plot_context, where={"genes": "CD8"})
        render_single = factory.resolve_renderer("test_points", panno)
        render_single.render()
        single_pixels = plot_context.ax.images[0].get_array()
        assert (single_pixels[..., 3] > 0).any()
        #
        points = sdata["test_points"].compute()
        ordered = pd.concat(
            [
                points[points["genes"] != "CD8"],
                points[points["genes"] == "CD8"],
            ]
        ).reset_index(drop=True)
        n_other = int((points["genes"] != "CD8").sum())
        split = dd.concat(
            [
                dd.from_pandas(ordered.iloc[:n_other], npartitions=1),
                dd.from_pandas(ordered.iloc[n_other:], npartitions=1),
            ]
        )
        sdata["test_points"] = PointsModel.parse(
            split, feature_key="genes", instance_key="instance_id"
        )
        #
        factory, panno = _points_factory(sdata, plot_context, where={"genes": "CD8"})
        render_split = factory.resolve_renderer("test_points", panno)
        render_split.render()
        #
        np.testing.assert_array_equal(plot_context.ax.images[1].get_array(), single_pixels)


class TestDatashaderRendererCanvasFacts:
    """The renderer computes its canvas facts once and reuses them for its lifetime.

    The element extent and the count of the drawn frame come back from one fused
    execution at first render. That execution is the only thing in the render path
    routed through the shared spatial module's ``dd.compute``, so spying it counts
    the canvas-facts pass and nothing else.
    """

    def test_computes_bounds_and_count_in_one_pass_at_first_render(
        self, sdata, plot_context, mocker
    ):
        """First render pays a single fused execution and caches both facts."""
        factory, panno = _points_factory(sdata, plot_context)
        render = factory.resolve_renderer("test_points", panno)
        spy = mocker.spy(sp.dd, "compute")
        #
        render.render()
        #
        assert spy.call_count == 1
        assert render.n_points == 100
        assert render._canvas_extent is not None

    def test_reuses_cached_facts_when_render_repeats_and_when_printed(
        self, sdata, plot_context, mocker
    ):
        """A re-render and a post-render repr add no pass and redraw the same pixels."""
        factory, panno = _points_factory(sdata, plot_context)
        render = factory.resolve_renderer("test_points", panno)
        render.render()
        first = plot_context.ax.images[0].get_array()
        spy = mocker.spy(sp.dd, "compute")
        #
        render.render()
        pretty(render)
        #
        spy.assert_not_called()
        np.testing.assert_array_equal(plot_context.ax.images[1].get_array(), first)

    def test_counts_the_drawn_frame_when_the_colour_column_has_nulls(
        self, sdata, plot_context
    ):
        """The cached count is the null-dropped frame's, so the repr describes what is drawn."""
        points = sdata["test_points"]
        score = points["x"].where(points["instance_id"] > 0)
        n_valid = int(score.notnull().sum().compute())
        _with_column(sdata, "score", score)
        factory, panno = _points_factory(sdata, plot_context, column="score")
        render = factory.resolve_renderer("test_points", panno)
        #
        render.render()
        #
        assert 0 < n_valid < 100
        assert render.n_points == n_valid
        canvas = render._get_canvas()
        assert f"canvas_size: ({canvas.plot_width}, {canvas.plot_height})" in pretty(render)

    def test_draws_nothing_and_still_prints_when_the_selection_is_empty(
        self, sdata, plot_context
    ):
        """An empty selection caches a zero count, draws nothing, and prints its placeholder."""
        factory, panno = _points_factory(sdata, plot_context, where={"genes": "missing"})
        render = factory.resolve_renderer("test_points", panno)
        #
        render.render()
        #
        assert render.n_points == 0
        assert not plot_context.ax.images
        assert "canvas_size: 'Data Extent'" in pretty(render)

    @staticmethod
    def _collapsed_renderer(sdata, plot_context, collapse):
        """Build a points renderer whose named axes are pinned to one value."""
        points = sdata["test_points"]
        for axis, value in collapse.items():
            _with_column(sdata, axis, points[axis] * 0 + value)
        factory, panno = _points_factory(sdata, plot_context)
        return factory.resolve_renderer("test_points", panno)

    @pytest.mark.parametrize(
        "collapse",
        [
            pytest.param({"x": 4.0, "y": 4.0}, id="single-point-extent"),
            pytest.param({"x": 4.0}, id="collapsed-onto-one-x"),
            pytest.param({"y": 0.0}, id="collapsed-onto-one-y"),
        ],
    )
    def test_pads_a_degenerate_extent_into_a_positive_canvas_range(
        self, sdata, plot_context, collapse
    ):
        """A zero-width extent reaches datashader padded, never as a zero-width range."""
        render = self._collapsed_renderer(sdata, plot_context, collapse)
        data = render.resolve_data_values()
        render._resolve_cache_keys(data)
        #
        canvas = render._get_canvas()
        #
        assert canvas.x_range[1] > canvas.x_range[0]
        assert canvas.y_range[1] > canvas.y_range[0]

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_renders_a_selection_collapsed_onto_one_axis(self, sdata, plot_context, axis):
        """A line of points draws instead of raising from a zero-width canvas range."""
        render = self._collapsed_renderer(sdata, plot_context, {axis: 4.0})
        #
        render.render()
        #
        assert len(plot_context.ax.images) == 1
        assert (plot_context.ax.images[0].get_array()[..., 3] > 0).any()
