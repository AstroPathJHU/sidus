"""Tests for the shapes renderers and the factories that resolve them.

Renderer classes construct ``GeometryRenderer`` and ``DatashaderRenderer`` directly
from a style and an element frame and pin what ``render`` draws. Factory classes pin
what ``resolve_renderer`` resolves and never render. Classes follow the source order
of ``_shapes_render.py``; style construction and ``scheme`` classification rules live
in ``test__shapes_styles.py``.
"""

from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from IPython.lib.pretty import pretty
from matplotlib.collections import LineCollection
from pandas import CategoricalDtype
from shapely.geometry import Point
from spatialdata.models import PointsModel

from sidus.logging.exceptions import PlotBackendError, SchemeNonNumericColumnError
from sidus.plotting._spatial._shapes_render import (
    DatashaderRenderer,
    GeometryRenderer,
    PointsRendererFactory,
    ShapesRendererFactory,
)
from sidus.plotting._spatial._shapes_styles import (
    AnnoGeomsStyle,
    CellsPointsGeomStyle,
    CellsPolygonGeomStyle,
    ContinuousGeomLegend,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    DiscreteGeomLegend,
    GeomStyle,
    PointsGeomStyle,
    PointsStyle,
    ShapeStyle,
    SpotsGeomStyle,
)
from sidus.testing import (
    CellPolygonConfig,
    PointsConfig,
    SpotPolygonConfig,
    assert_fills_match_outlines,
    create_points,
    create_polygons,
    scaled_cs,
)
from sidus.tools import where
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.utils import _spatial as sp


class TestGeometryRenderer:
    """``render`` draws fills and column-coded outlines for geometry shapes."""

    def test_outlines_match_fills_and_skip_missing_rows_when_categorical(self, plot_context):
        """Outlines span every dtype category; a missing value or geometry draws none."""
        categories = ["Tumor", "CD8", "Treg", "Macrophage"]
        values = pd.Categorical(["Treg", None, "CD8", "Tumor"], categories, ordered=True)
        shapes = create_polygons(CellPolygonConfig(count=4, cols={"phenotype": values}))
        shapes.loc[shapes.index[2], "geometry"] = None
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.6, edgealpha=0.6)
        style.categories = ["Treg", "Tumor", "CD8"]
        #
        GeometryRenderer(shapes, style, plot_context).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=2)

    @pytest.mark.parametrize(
        "span", [{}, {"vmin": 0.0, "vmax": 100.0}], ids=["default", "explicit-limits"]
    )
    def test_outlines_match_fills_when_continuous(self, cell_shapes, plot_context, span):
        """Outlines share the fills' full-column normalization and any explicit limits."""
        style = GeomStyle(column="score", categorical=False, alpha=0.6, edgealpha=0.6, **span)
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=6)

    def test_skips_boundary_lines_when_geometries_are_points(self, spot_shapes, plot_context):
        """Point geometries have empty boundaries, so a render draws no line collection."""
        style = GeomStyle(column="group", categorical=True)
        style.categories = ["a", "b"]
        #
        GeometryRenderer(spot_shapes, style, plot_context).render()
        #
        assert plot_context.ax.collections
        assert not any(isinstance(c, LineCollection) for c in plot_context.ax.collections)

    def test_draws_boundaries_at_edge_alpha_when_column_set(self, cell_shapes, plot_context):
        """Column-coloured boundaries take ``edgealpha``, not the fills' ``alpha``."""
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.9, edgealpha=0.4)
        style.categories = ["CD8", "Treg", "Tumor", "Macrophage"]
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert outlines[0].get_alpha() == pytest.approx(0.4)

    def test_draws_boundaries_in_style_colour_when_no_column(self, cell_shapes, plot_context):
        """Without a column the boundary pass uses the style colour at the edge alpha."""
        style = GeomStyle(color="red", edgealpha=0.6)
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert {tuple(row) for row in outlines[0].get_edgecolors()} == {(1.0, 0.0, 0.0, 0.6)}

    def test_draws_edges_with_the_fill_when_edgecolor_is_set(self, cell_shapes, plot_context):
        """A set ``edgecolor`` colours the polygon edges at the fill alpha, with no outline pass."""
        style = GeomStyle(color="red", edgecolor="black", alpha=0.5, edgealpha=0.9)
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        (fills,) = plot_context.ax.collections
        assert not isinstance(fills, LineCollection)
        assert {tuple(row) for row in fills.get_edgecolors()} == {(0.0, 0.0, 0.0, 0.5)}

    @pytest.mark.parametrize(
        "inputs",
        [{"column": "phenotype", "categorical": True}, {"color": "red"}],
        ids=["column-outline", "plain-outline"],
    )
    def test_paints_outline_over_fill_at_style_zorder_when_drawn(
        self, cell_shapes, plot_context, inputs
    ):
        """Fill and outline take the style's zorder; the outline is added after the fill."""
        style = GeomStyle(zorder=0.6, **inputs)
        style.categories = ["CD8", "Treg", "Tumor", "Macrophage"]
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        fill, outline = plot_context.ax.collections
        assert isinstance(outline, LineCollection)
        assert not isinstance(fill, LineCollection)
        assert (fill.get_zorder(), outline.get_zorder()) == (0.6, 0.6)

    def test_draws_nothing_when_the_selection_is_empty(self, cell_shapes, plot_context):
        """An empty frame renders no collections on the axes."""
        style = GeomStyle(column="score", categorical=False)
        #
        GeometryRenderer(cell_shapes.iloc[:0], style, plot_context).render()
        #
        assert not plot_context.ax.collections

    def test_colours_by_index_on_a_copy_when_column_names_it(self, cell_shapes, plot_context):
        """An index-held colour column is read on the resolved copy, not the stored frame."""
        style = GeomStyle(column="cell_id", categorical=True, alpha=0.6, edgealpha=0.6)
        style.categories = cell_shapes.index.tolist()
        renderer = GeometryRenderer(cell_shapes, style, plot_context)
        #
        resolved = renderer.resolve_data_values()
        renderer.render()
        #
        assert resolved["cell_id"].tolist() == cell_shapes.index.tolist()
        assert renderer.data is cell_shapes
        assert "cell_id" not in renderer.data.columns
        assert_fills_match_outlines(plot_context.ax, n_outlines=6)

    def test_draws_classes_lowest_first_when_scheme_is_set(self, plot_context):
        """A scheme'd column draws one colour per class, lowest first, under range labels."""
        scores = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        shapes = create_polygons(CellPolygonConfig(count=6, cols={"score": scores}))
        legend = {"legend": True, "legend_cls": DiscreteGeomLegend}
        style = GeomStyle(
            column="score", scheme="quantiles", k=3, alpha=0.6, edgealpha=0.6, **legend
        )
        #
        GeometryRenderer(shapes, style, plot_context).render()
        #
        tab10 = [(0.1216, 0.4667, 0.7059), (1.0, 0.498, 0.0549), (0.1725, 0.6275, 0.1725)]
        expected = [(*tab10[i], 0.6) for i in (0, 0, 1, 1, 2, 2)]
        labels = [t.get_text() for t in plot_context.ax.get_legend().get_texts()]
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert_fills_match_outlines(plot_context.ax, n_outlines=6)
        assert labels == ["1.00, 2.67", "2.67, 4.33", "4.33, 6.00"]
        np.testing.assert_allclose(outlines[0].get_edgecolors(), expected, atol=1e-4)


class TestDatashaderRendererShapes:
    """``render`` rasterises a shapes frame onto a canvas derived from the element."""

    @pytest.fixture(autouse=True)
    def setup(self, spot_shapes, plot_context):
        """Four spots and the fixture viewport they draw into."""
        # pylint: disable=attribute-defined-outside-init
        self.plot_context = plot_context
        self.shapes = spot_shapes

    def test_renders_present_rows_when_a_colour_value_is_null(self):
        """A shapes frame draws one image from the rows whose colour value is present."""
        values = [np.nan, 2.0, 3.0, 4.0, 5.0, 6.0]
        shapes = create_polygons(SpotPolygonConfig(count=6, cols={"value": values}))
        style = DatashaderStyle(column="value", categorical=False)
        renderer = DatashaderRenderer(shapes, style, self.plot_context)
        #
        renderer.render()
        #
        assert len(self.plot_context.ax.images) == 1
        assert len(renderer.resolve_data_values().index) == 5

    def test_paints_at_style_zorder_when_rendered(self):
        """The shaded image takes the style's zorder, which never reaches ``shade``."""
        style = DatashaderStyle(column="value", categorical=False, zorder=0.6)
        #
        DatashaderRenderer(self.shapes, style, self.plot_context).render()
        #
        (image,) = self.plot_context.ax.images
        assert image.get_zorder() == 0.6

    def test_resolves_centroids_on_a_copy_when_column_is_the_index(self, cell_shapes):
        """Centroids and the index colour column land on a copy, never on the stored frame."""
        style = DiscreteDatashaderStyle(column="cell_id", categorical=True)
        style.categories = cell_shapes.index.tolist()
        renderer = DatashaderRenderer(cell_shapes, style, self.plot_context)
        #
        renderer.render()
        out = renderer.resolve_data_values()
        #
        assert len(self.plot_context.ax.images) == 1
        assert (out.geometry.geom_type == "Point").all()
        assert out["cell_id"].tolist() == cell_shapes.index.tolist()
        assert renderer.data is cell_shapes
        assert (cell_shapes.geometry.geom_type == "Polygon").all()
        assert "cell_id" not in cell_shapes.columns

    def test_flips_only_the_extent_when_origin_varies(self):
        """The repr waits on a render; both origins draw one raster at flipped extents."""
        renderer = DatashaderRenderer(
            self.shapes, DatashaderStyle(column="value", categorical=False), self.plot_context
        )
        xmin, ymin, xmax, ymax = self.shapes.total_bounds
        assert "canvas_size: 'Data Extent'" in pretty(renderer)
        #
        renderer.render()
        self.plot_context.update_styles(origin="lower")
        renderer.render()
        #
        upper, lower = self.plot_context.ax.images
        assert (upper.origin, lower.origin) == ("upper", "lower")
        assert upper.get_extent() == pytest.approx((xmin, xmax, ymax, ymin))
        assert lower.get_extent() == pytest.approx((xmin, xmax, ymin, ymax))
        np.testing.assert_array_equal(lower.get_array(), upper.get_array())

    @pytest.mark.parametrize(
        ("rows", "agg"), [(4, None), (1, "count")], ids=["constant-mean", "single-pixel-count"]
    )
    def test_raises_when_a_continuous_colormap_has_zero_span(self, rows, agg):
        """Shaded values with no spread cannot be normalised onto a continuous colormap."""
        shapes = self.shapes.iloc[:rows].assign(value=1.0)
        style = DatashaderStyle(column="value", categorical=False, agg=agg)
        #
        with pytest.raises(ValueError, match=r"span of ds\.agg was zero"):
            DatashaderRenderer(shapes, style, self.plot_context).render()

    def test_raises_when_an_undeclared_key_reaches_shade(self):
        """A key the style does not declare passes to ``shade``, which rejects it."""
        style = DatashaderStyle(kwargs={"hwo": "linear"})
        #
        with pytest.raises(TypeError, match="unexpected keyword argument 'hwo'"):
            DatashaderRenderer(self.shapes, style, self.plot_context).render()

    def test_renders_when_zero_is_a_shaded_value_of_a_mean_aggregate(self):
        """Only empty pixels leave the span, so zeros beside one other value still draw."""
        shapes = self.shapes.assign(value=[0.0, 0.0, 5.0, 5.0])
        style = DatashaderStyle(column="value", categorical=False)
        #
        DatashaderRenderer(shapes, style, self.plot_context).render()
        #
        assert len(self.plot_context.ax.images) == 1


class TestDatashaderRendererPoints:
    """``render`` rasterises a dask points frame lazily onto an element-derived canvas."""

    def test_draws_at_element_extent_when_coordinate_system_scales(self, points, plot_context):
        """One image spans the element bounds, transformed into the plotting system."""
        DatashaderRenderer(points, DatashaderStyle(), plot_context).render()
        plot_context.context.coordinate_system = "scaled"
        DatashaderRenderer(scaled_cs(points), DatashaderStyle(), plot_context).render()
        #
        plain, scaled = plot_context.ax.images
        assert plain.get_extent() == pytest.approx((-2.132, 2.142, 2.914, -1.727), abs=1e-3)
        assert scaled.get_extent() == pytest.approx((-21.32, 21.42, 29.14, -17.27), abs=1e-2)
        assert (plain.get_array()[..., 3] > 0).any()

    def test_keeps_stored_dtype_when_a_column_is_categorised(self, points, plot_context):
        """Categorisation lands on the resolved copy, never on the renderer's stored frame."""
        style = DiscreteDatashaderStyle(column="instance_id", categorical=True)
        style.categories = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        renderer = DatashaderRenderer(points, style, plot_context)
        #
        renderer.render()
        #
        assert len(plot_context.ax.images) == 1
        assert (plot_context.ax.images[0].get_array()[..., 3] > 0).any()
        assert str(renderer.data["instance_id"].dtype) == "int64"

    def test_colours_by_index_on_a_copy_when_dask_index_names_it(self, points, plot_context):
        """A dask frame keyed by its colour column is reset on the resolved copy."""
        keyed = points.map_partitions(pd.DataFrame.rename_axis, "point_id")
        style = DatashaderStyle(column="point_id", categorical=False)
        renderer = DatashaderRenderer(keyed, style, plot_context)
        #
        renderer.render()
        #
        assert len(plot_context.ax.images) == 1
        assert (plot_context.ax.images[0].get_array()[..., 3] > 0).any()
        ids = renderer.resolve_data_values()["point_id"].compute().tolist()
        assert ids == list(range(100))
        assert renderer.data is keyed
        assert "point_id" not in renderer.data.columns

    def test_draws_and_counts_present_rows_when_colour_values_are_null(self, plot_context):
        """Null colour rows are dropped before aggregation and left out of the cached count."""
        score = np.r_[np.full(8, np.nan), np.arange(92.0)]
        points = create_points(PointsConfig(count=100, cols={"score": score}))
        style = DatashaderStyle(column="score", categorical=False)
        renderer = DatashaderRenderer(points, style, plot_context)
        #
        renderer.render()
        #
        drawn = renderer.resolve_data_values()
        height, width = plot_context.ax.images[0].get_array().shape[:2]
        assert renderer.n_points == 92
        assert len(drawn.index) == 92
        assert not drawn["score"].isnull().any().compute()
        assert f"canvas_size: ({width}, {height})" in pretty(renderer)

    def test_renders_same_pixels_when_only_a_later_partition_matches(self, plot_context):
        """A selection with an empty first partition draws what a single partition draws."""
        flag = [0] * 50 + [1] * 50
        single = create_points(PointsConfig(count=100, cols={"flag": flag}))
        split = create_points(PointsConfig(count=100, cols={"flag": flag}, npartitions=2))
        style = DatashaderStyle()
        #
        DatashaderRenderer(single[single["flag"] == 1], style, plot_context).render()
        DatashaderRenderer(split[split["flag"] == 1], style, plot_context).render()
        #
        first, second = (image.get_array() for image in plot_context.ax.images)
        assert (first[..., 3] > 0).any()
        np.testing.assert_array_equal(second, first)

    def test_spreads_pixels_when_spread_is_set(self, points, plot_context):
        """A spread renders strictly more opaque pixels than the same frame without it."""
        DatashaderRenderer(points, DatashaderStyle(), plot_context).render()
        DatashaderRenderer(points, DatashaderStyle(spread=2), plot_context).render()
        #
        plain, spread = (image.get_array()[..., 3] > 0 for image in plot_context.ax.images)
        assert spread.sum() > plain.sum()

    def test_computes_canvas_once_when_rendered_twice(self, points, plot_context, mocker):
        """First render pays a single fused execution and caches both canvas facts."""
        renderer = DatashaderRenderer(points, DatashaderStyle(), plot_context)
        spy = mocker.spy(sp.dd, "compute")
        #
        renderer.render()
        renderer.render()
        pretty(renderer)
        #
        first, second = (image.get_array() for image in plot_context.ax.images)
        assert spy.call_count == 1
        assert renderer.n_points == 100
        np.testing.assert_array_equal(second, first)

    def test_draws_nothing_but_prints_when_selection_is_empty(self, points, plot_context):
        """An empty selection caches a zero count, draws nothing, and prints a placeholder."""
        empty = points[points["genes"] == "missing"]
        renderer = DatashaderRenderer(empty, DatashaderStyle(), plot_context)
        #
        renderer.render()
        #
        assert renderer.n_points == 0
        assert not plot_context.ax.images
        assert "canvas_size: 'Data Extent'" in pretty(renderer)

    @pytest.mark.parametrize(
        "coords",
        [[(4.0, 4.0), (4.0, 4.0)], [(4.0, 0.0), (4.0, 2.0)]],
        ids=["single-point-extent", "collapsed-onto-one-x"],
    )
    def test_renders_when_the_element_extent_is_degenerate(self, plot_context, coords):
        """A zero-width extent is padded so the element still draws into a positive range."""
        points = PointsModel.parse(np.array(coords))
        DatashaderRenderer(points, DatashaderStyle(), plot_context).render()
        #
        image = plot_context.ax.images[0]
        xmin, xmax, ymax, ymin = image.get_extent()
        assert len(plot_context.ax.images) == 1
        assert xmax > xmin
        assert ymax > ymin
        assert (image.get_array()[..., 3] > 0).any()

    def test_classifies_lazy_column_once_when_rendered_twice(self, plot_context, mocker):
        """A scheme'd points column is computed once and the fitted classes drawn twice."""
        scores = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        points = create_points(PointsConfig(count=6, cols={"score": scores}))
        style = DiscreteDatashaderStyle(column="score", scheme="quantiles", k=3)
        renderer = DatashaderRenderer(points, style, plot_context)
        spy = mocker.spy(sp.dd.Series, "compute")
        #
        renderer.render()
        renderer.render()
        #
        assert spy.call_count == 1
        assert len(plot_context.ax.images) == 2
        np.testing.assert_allclose(style.bin_edges, [2.666667, 4.333333, 6.0], rtol=1e-6)


class TestShapesRendererFactory:
    """``resolve_renderer`` resolves the style, backend, and renderer for a shapes frame."""

    @pytest.fixture(autouse=True)
    def setup(self, sdata, plot_context):
        """A factory bound to the fixture's ``test_shapes`` element and viewport."""
        # pylint: disable=attribute-defined-outside-init
        self.shapes = sdata["test_shapes"]
        self.factory = partial(
            ShapesRendererFactory,
            handler=ShapesHandler.from_inputs(sdata, shapes="test_shapes"),
            plot_context=plot_context,
        )

    @pytest.mark.parametrize(
        ("extra_columns", "expected_style"),
        [
            pytest.param({"cell_id": ["x"]}, CellsPointsGeomStyle, id="cells-by-cell-id"),
            pytest.param({"spot_id": ["x"]}, SpotsGeomStyle, id="spots-by-spot-id"),
            pytest.param({}, PointsGeomStyle, id="no-id-column-plain-points"),
        ],
    )
    def test_resolves_the_style_class_when_shape_id_columns_vary(
        self, extra_columns, expected_style
    ):
        """The factory classifies shapes by their standard id columns into typed styles."""
        shapes = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)], **extra_columns}, geometry="geometry"
        )
        #
        renderer = self.factory(style=ShapeStyle()).resolve_renderer("test_shapes", shapes)
        #
        assert isinstance(renderer.style, expected_style)

    @pytest.mark.parametrize("key", ["cell_id", "lname"], ids=["cell-id", "lname"])
    def test_keeps_spots_style_when_a_join_brings_an_id_key(self, sdata, key):
        """A key only the joined table brings never reclassifies spots or sets a column."""
        table = sdata["test_rna"]
        table.obs["lname"] = table.obs["cell_id"].astype(str).to_numpy()
        shapes = sdata["test_shapes"].copy()
        shapes["spot_id"] = table.obs["cell_id"].astype(str).to_numpy()
        sdata["test_shapes"] = shapes.reset_index(drop=True).set_index("spot_id")
        join = {"left_on": "spot_id", "right_on": key}
        query = where("total_counts", 0, ">")
        handler = ShapesHandler.from_inputs(sdata, "test", where=query, join=join)
        annotated = handler.query("test_shapes")
        #
        factory = self.factory(handler=handler, style=ShapeStyle())
        renderer = factory.resolve_renderer("test_shapes", annotated)
        #
        assert key in annotated.columns
        assert isinstance(renderer.style, SpotsGeomStyle)
        assert renderer.style.resolved_column is None

    @pytest.mark.parametrize(
        ("columns", "index_name"),
        [({"lname": ["thing"]}, None), ({}, "lname")],
        ids=["lname-column", "lname-index"],
    )
    def test_colours_by_lname_when_shapes_are_annotations(self, columns, index_name):
        """Annotation shapes colour by their layer name, held as a column or as the index."""
        index = pd.Index(["thing"], name=index_name)
        shapes = gpd.GeoDataFrame({"geometry": [Point(0.0, 0.0)], **columns}, index=index)
        #
        renderer = self.factory(style=ShapeStyle()).resolve_renderer("test_shapes", shapes)
        #
        assert isinstance(renderer.style, AnnoGeomsStyle)
        assert renderer.style.resolved_column == "lname"
        assert renderer.style.categorical is True
        assert renderer.style.categories == ["thing"]
        assert renderer.data is shapes

    @pytest.mark.parametrize(
        ("backend", "threshold", "render_cls", "style_cls"),
        [
            ("auto", 1, DatashaderRenderer, DatashaderStyle),
            ("auto", 100, GeometryRenderer, CellsPolygonGeomStyle),
            ("geopandas", 1, GeometryRenderer, CellsPolygonGeomStyle),
            ("datashader", 100, DatashaderRenderer, DatashaderStyle),
        ],
        ids=["auto-over", "auto-under", "explicit-geopandas", "explicit-datashader"],
    )
    def test_routes_by_threshold_when_auto(self, backend, threshold, render_cls, style_cls):
        """Auto picks datashader at the threshold; an explicit backend ignores it."""
        style = ShapeStyle(backend=backend, datashader_threshold=threshold, column="score")
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert isinstance(renderer, render_cls)
        assert isinstance(renderer.style, style_cls)

    def test_raises_when_the_backend_is_unsupported(self):
        """Only geopandas, datashader, and auto resolve for shapes."""
        factory = self.factory(style=ShapeStyle(backend="unknown", column="score"))
        #
        with pytest.raises(ValueError, match="Unsupported backend"):
            factory.resolve_renderer("test_shapes", self.shapes)

    @pytest.mark.parametrize(
        ("inputs", "color"),
        [({"column": "phenotype", "color": "red"}, "red"), ({"column": None}, None)],
        ids=["colour-wins", "no-column"],
    )
    def test_leaves_scheme_inert_when_no_colour_column_resolves(self, inputs, color):
        """A style colour or a missing column leaves a scheme nothing to classify."""
        style = ShapeStyle(scheme="quantiles", **inputs)
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert renderer.style.resolved_column is None
        assert renderer.style.color == color

    @pytest.mark.parametrize(
        ("column", "declared", "categorical", "categories", "legend_cls"),
        [
            ("phenotype", None, True, ["a", "b"], DiscreteGeomLegend),
            ("score", False, False, None, ContinuousGeomLegend),
        ],
        ids=["discrete-column", "declared-continuous-column"],
    )
    def test_resolves_column_facts_when_column_kind_varies(
        self, column, declared, categorical, categories, legend_cls
    ):
        """The resolved style carries the column kind, its present categories, and legend."""
        shapes = create_polygons(
            CellPolygonConfig(count=4, cols={"phenotype": ["b", "a", "b", "a"]})
        )
        style = ShapeStyle(column=column, categorical=declared)
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", shapes)
        #
        assert renderer.style.resolved_column == column
        assert renderer.style.categorical is categorical
        assert renderer.style.categories == categories
        assert renderer.style.legend_cls is legend_cls

    def test_returns_none_when_a_scheme_column_is_all_null(self):
        """A scheme'd column with no values leaves nothing to classify or colour by."""
        shapes = self.shapes.assign(score=np.nan)
        style = ShapeStyle(column="score", scheme="quantiles")
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", shapes)
        #
        assert renderer is None

    def test_resolves_a_scheme_column_as_discrete_when_scheme_is_set(self):
        """A scheme'd column settles as discrete with its legend and keeps the given frame."""
        style = ShapeStyle(column="score", scheme="quantiles", k=3)
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert renderer.style.categorical is True
        assert renderer.style.legend_cls is DiscreteGeomLegend
        assert renderer.data is self.shapes
        assert str(self.shapes["score"].dtype) == "float64"

    def test_raises_when_a_scheme_column_is_non_numeric(self):
        """A `scheme` on a non-numeric column raises before any data is read."""
        shapes = create_polygons(
            CellPolygonConfig(count=4, cols={"phenotype": ["a", "b", "c", "d"]})
        )
        factory = self.factory(style=ShapeStyle(column="phenotype", scheme="quantiles"))
        #
        with pytest.raises(SchemeNonNumericColumnError, match="requires a numeric column"):
            factory.resolve_renderer("test_shapes", shapes)

    def test_warns_and_classifies_when_categorical_false_meets_scheme(self, caplog):
        """An explicit `categorical=False` alongside a scheme warns and resolves discrete."""
        style = ShapeStyle(column="score", scheme="quantiles", k=3, categorical=False)
        #
        with caplog.at_level("WARNING", logger="sidus"):
            renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert renderer.style.categorical is True
        assert "'scheme' classifies 'score'" in caplog.text


class TestPointsRendererFactory:
    """``resolve_renderer`` resolves the datashader style for a dask points frame."""

    @pytest.fixture(autouse=True)
    def setup(self, sdata, plot_context):
        """A factory bound to the fixture's ``test_points`` element and viewport."""
        # pylint: disable=attribute-defined-outside-init
        self.points = sdata["test_points"]
        self.factory = partial(
            PointsRendererFactory,
            handler=PointsHandler.from_inputs(sdata, points="test_points"),
            plot_context=plot_context,
        )

    @pytest.mark.parametrize(
        ("column", "expected_style"),
        [(None, DatashaderStyle), ("x", DatashaderStyle), ("genes", DiscreteDatashaderStyle)],
        ids=["no-column", "continuous-column", "categorical-column"],
    )
    def test_resolves_the_datashader_style_when_column_varies(self, column, expected_style):
        """Discrete columns get the discrete style, others the continuous; the frame passes."""
        style = PointsStyle(column=column)
        #
        renderer = self.factory(style=style).resolve_renderer("test_points", self.points)
        #
        assert isinstance(renderer, DatashaderRenderer)
        assert isinstance(renderer.style, expected_style)
        assert renderer.data is self.points

    def test_resolves_sorted_categories_when_declared_categorical(self):
        """A declared-categorical column's present categories come back sorted."""
        style = PointsStyle(column="instance_id", categorical=True)
        #
        renderer = self.factory(style=style).resolve_renderer("test_points", self.points)
        #
        assert renderer.style.categories == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    def test_raises_when_the_backend_is_geopandas(self):
        """Points draw only with datashader; the error points geopandas at the shapes route."""
        factory = self.factory(style=PointsStyle(backend="geopandas"))
        #
        with pytest.raises(PlotBackendError, match="as a shapes element"):
            factory.resolve_renderer("test_points", self.points)

    @pytest.mark.parametrize("declared", [None, False], ids=["numeric", "declared-continuous"])
    def test_returns_none_when_the_colour_column_is_all_null(self, declared):
        """A column with no values leaves nothing to colour by, so no renderer is built."""
        empty = pd.Series([None] * 100, dtype="float64")
        points = create_points(PointsConfig(count=100, cols={"empty": empty}))
        style = PointsStyle(column="empty", categorical=declared)
        #
        renderer = self.factory(style=style).resolve_renderer("test_points", points)
        #
        assert renderer is None

    @pytest.mark.parametrize("categories", [["absent"], None], ids=["declared", "unknown"])
    def test_returns_none_when_an_all_null_column_has_categories(self, categories):
        """Declared and unknown categories are not values: there is nothing to colour by."""
        empty = self.points["genes_anno"].where(self.points["x"].isnull())
        points = self.points.assign(empty=empty.astype(CategoricalDtype(categories)))
        style = PointsStyle(column="empty")
        #
        renderer = self.factory(style=style).resolve_renderer("test_points", points)
        #
        assert renderer is None
