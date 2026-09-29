"""Tests for the shapes renderers and the factories that resolve them.

Renderer classes construct ``GeometryRenderer`` and ``DatashaderRenderer`` directly
from a style and an element frame and pin what ``render`` draws. Factory classes pin
what ``resolve_renderer`` resolves and never render. Classes follow the source order
of ``_shapes_render.py``; style construction rules live in ``test__shapes_styles.py``.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from IPython.lib.pretty import pretty
from matplotlib.collections import LineCollection
from pandas import CategoricalDtype
from shapely.geometry import Point
from spatialdata.models import PointsModel

from sidus.plotting._spatial._shapes_render import (
    DatashaderRenderer,
    GeometryRenderer,
    PointsRendererFactory,
    ShapesRendererFactory,
)
from sidus.plotting._spatial._shapes_styles import (
    AnnoGeomsStyle,
    CellsPointsGeomStyle,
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
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.utils import _spatial as sp
from sidus.utils._spatial import BBox
from tests._factories import (
    CellPolygonConfig,
    PointsConfig,
    SpotPolygonConfig,
    create_points,
    create_polygons,
)
from tests._helpers_tests import _scaled_cs, assert_fills_match_outlines


class TestGeometryRenderer:
    """``render`` draws fills and column-coded outlines for geometry shapes."""

    def test_matches_outlines_to_fills_when_column_is_discrete_string(self, plot_context):
        """Every drawn outline takes its geometry's fill colour under one category coding."""
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.6, edgealpha=0.6)
        style.categories = ["Treg", "Tumor", "CD8"]
        GeometryRenderer(
            create_polygons(
                CellPolygonConfig(
                    count=4, cols={"phenotype": ["Treg", "Tumor", "CD8", "Tumor"]}
                )
            ),
            style,
            plot_context,
        ).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=4)

    @pytest.mark.parametrize(
        ("values", "n_outlines"),
        [
            pytest.param(["Treg", "Tumor", "CD8", "Tumor"], 4, id="ordered-categorical"),
            pytest.param(["Treg", "Tumor", None, None], 2, id="ordered-with-nulls"),
        ],
    )
    def test_matches_outlines_to_fills_when_column_is_discrete_ordered_categorical(
        self, plot_context, values, n_outlines
    ):
        """Every drawn outline takes its geometry's fill colour under one category coding."""
        values = pd.Categorical(
            values, categories=["Tumor", "CD8", "Treg", "Macrophage"], ordered=True
        )
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.6, edgealpha=0.6)
        style.categories = ["Treg", "Tumor", "CD8"]
        GeometryRenderer(
            create_polygons(CellPolygonConfig(count=4, cols={"phenotype": values})),
            style,
            plot_context,
        ).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=n_outlines)

    def test_skips_outlines_for_missing_geometries_when_column_is_set(self, plot_context):
        """A missing geometry draws no outline and leaves the other outlines matched."""
        shapes = create_polygons(
            CellPolygonConfig(count=4, cols={"phenotype": ["Treg", "Tumor", "CD8", "Tumor"]})
        )
        shapes.loc[shapes.index[1], "geometry"] = None
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.6, edgealpha=0.6)
        style.categories = ["Treg", "Tumor", "CD8"]
        #
        GeometryRenderer(shapes, style, plot_context).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=3)

    @pytest.mark.parametrize(
        "limits",
        [
            pytest.param({}, id="default"),
            pytest.param({"vmin": 0.0, "vmax": 100.0}, id="explicit-limits"),
        ],
    )
    def test_matches_outlines_to_fills_when_column_is_continuous(
        self, cell_shapes, plot_context, limits
    ):
        """Outlines share the fills' full-column normalization and any explicit limits."""
        style = GeomStyle(
            column="score",
            categorical=False,
            alpha=0.6,
            edgealpha=0.6,
            **limits,
        )
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=6)

    def test_skips_boundary_lines_when_all_geometries_are_points(
        self, spot_shapes, plot_context
    ):
        """Point geometries have empty boundaries, so a render draws no line collection."""
        style = GeomStyle(column="group", categorical=True)
        style.categories = ["a", "b"]
        #
        GeometryRenderer(spot_shapes, style, plot_context).render()
        #
        assert plot_context.ax.collections
        assert not any(isinstance(c, LineCollection) for c in plot_context.ax.collections)

    @pytest.mark.parametrize(
        "edgealpha", [pytest.param(0.4, id="translucent"), pytest.param(1.0, id="opaque")]
    )
    def test_draws_column_boundaries_at_the_edge_alpha_when_column_is_set(
        self, cell_shapes, plot_context, edgealpha
    ):
        """Column-coloured boundaries take ``edgealpha`` unchanged."""
        style = GeomStyle(column="phenotype", categorical=True, edgealpha=edgealpha)
        style.categories = ["CD8", "Treg", "Tumor", "Macrophage"]
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert outlines[0].get_alpha() == pytest.approx(edgealpha)

    def test_draws_boundaries_in_the_style_colour_when_no_column_is_set(
        self, cell_shapes, plot_context
    ):
        """Without a column the boundary pass uses the style colour at the edge alpha."""
        GeometryRenderer(
            cell_shapes, GeomStyle(color="red", edgealpha=0.6), plot_context
        ).render()
        #
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert {tuple(row) for row in outlines[0].get_edgecolors()} == {(1.0, 0.0, 0.0, 0.6)}

    def test_draws_nothing_when_the_selection_is_empty(self, cell_shapes, plot_context):
        """An empty frame renders no collections on the axes."""
        GeometryRenderer(
            cell_shapes.iloc[:0], GeomStyle(column="score", categorical=False), plot_context
        ).render()
        #
        assert not plot_context.ax.collections


class TestDatashaderRendererShapes:
    """``render`` rasterises a shapes frame onto a canvas derived from the element."""

    @pytest.fixture(autouse=True)
    def setup(self, spot_shapes, plot_context):
        """A continuous renderer over four spots, drawn into the fixture viewport."""
        # pylint: disable=attribute-defined-outside-init
        self.plot_context = plot_context
        self.shapes = spot_shapes
        self.renderer = DatashaderRenderer(
            spot_shapes, DatashaderStyle(column="value", categorical=False), plot_context
        )

    @pytest.mark.parametrize(
        ("style_cls", "agg", "categorical", "categories"),
        [
            (DatashaderStyle, None, False, None),
            (DatashaderStyle, "mean", False, None),
            (DatashaderStyle, "sum", False, None),
            (DatashaderStyle, "count", False, None),
            (DiscreteDatashaderStyle, None, True, [2.0, 3.0, 4.0, 5.0, 6.0]),
            (DiscreteDatashaderStyle, "count", True, [2.0, 3.0, 4.0, 5.0, 6.0]),
        ],
        ids=[
            "continuous-default-mean",
            "continuous-mean",
            "continuous-sum",
            "continuous-count",
            "discrete-default-count",
            "discrete-count",
        ],
    )
    def test_renders_one_image_from_the_non_null_rows_when_agg_varies(
        self, style_cls, agg, categorical, categories
    ):
        """Any valid agg draws one image from the rows whose colour value is present."""
        shapes = create_polygons(
            SpotPolygonConfig(count=6, cols={"value": [np.nan, 2.0, 3.0, 4.0, 5.0, 6.0]})
        )
        style = style_cls(column="value", agg=agg, categorical=categorical)
        style.categories = categories
        renderer = DatashaderRenderer(shapes, style, self.plot_context)
        #
        renderer.render()
        #
        assert len(self.plot_context.ax.images) == 1
        assert len(renderer.resolve_data_values().index) == 5

    def test_keeps_stored_polygons_when_resolving_data_values(self, cell_shapes):
        """Centroid conversion lands on a per-render copy, not the stored frame."""
        renderer = DatashaderRenderer(cell_shapes, DatashaderStyle(), self.plot_context)
        #
        out = renderer.resolve_data_values()
        #
        assert (out.geometry.geom_type == "Point").all()
        assert (renderer.data.geometry.geom_type == "Polygon").all()

    def test_draws_at_the_element_extent_and_keeps_the_viewport_bbox(self):
        """The image spans the element's own bounds; the plot bbox is left as it was."""
        xmin, ymin, xmax, ymax = self.shapes.total_bounds
        #
        self.renderer.render()
        #
        image = self.plot_context.ax.images[0]
        assert image.get_extent() == pytest.approx((xmin, xmax, ymax, ymin))
        assert self.plot_context.context.bbox == BBox(xmin=0.0, xmax=2.0, ymin=0.0, ymax=2.0)

    def test_places_row_zero_at_ymin_for_either_origin(self):
        """The raster is identical for both origins; only the imshow extent flips."""
        xmin, ymin, xmax, ymax = self.shapes.total_bounds
        #
        self.renderer.render()
        self.plot_context.update_styles(origin="lower")
        self.renderer.render()
        #
        upper, lower = self.plot_context.ax.images
        assert (upper.origin, lower.origin) == ("upper", "lower")
        assert upper.get_extent() == pytest.approx((xmin, xmax, ymax, ymin))
        assert lower.get_extent() == pytest.approx((xmin, xmax, ymin, ymax))
        np.testing.assert_array_equal(lower.get_array(), upper.get_array())

    def test_repr_reports_the_canvas_size_only_after_render(self):
        """The canvas line reads "Data Extent" before a render and the drawn size after."""
        assert "canvas_size: 'Data Extent'" in pretty(self.renderer)
        #
        self.renderer.render()
        #
        height, width = self.plot_context.ax.images[0].get_array().shape[:2]
        assert f"canvas_size: ({width}, {height})" in pretty(self.renderer)

    @pytest.mark.parametrize(
        ("rows", "value", "agg"),
        [
            pytest.param(4, 1.0, None, id="constant-mean"),
            pytest.param(4, 0.0, None, id="all-zero-mean"),
            pytest.param(1, 1.0, "count", id="single-pixel-count"),
        ],
    )
    def test_raises_when_a_continuous_colormap_has_zero_span(self, rows, value, agg):
        """Shaded values with no spread cannot be normalised onto a continuous colormap."""
        with pytest.raises(ValueError, match=r"span of ds\.agg was zero"):
            DatashaderRenderer(
                self.shapes.iloc[:rows].assign(value=value),
                DatashaderStyle(column="value", categorical=False, agg=agg),
                self.plot_context,
            ).render()

    def test_renders_when_zero_is_a_shaded_value_of_a_mean_aggregate(self):
        """Only empty pixels leave the span, so zeros beside one other value still draw."""
        DatashaderRenderer(
            self.shapes.assign(value=[0.0, 0.0, 5.0, 5.0]),
            DatashaderStyle(column="value", categorical=False),
            self.plot_context,
        ).render()
        #
        assert len(self.plot_context.ax.images) == 1


class TestDatashaderRendererPoints:
    """``render`` rasterises a dask points frame lazily onto an element-derived canvas."""

    @pytest.mark.parametrize(
        ("style_cls", "column", "categorical", "categories"),
        [
            (DatashaderStyle, None, None, None),
            (DiscreteDatashaderStyle, "genes", True, ["CD8", "Treg", "Tumor", "Macrophage"]),
            (DiscreteDatashaderStyle, "instance_id", True, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ],
        ids=["no-column", "string-column", "int-column"],
    )
    def test_renders_one_image_at_the_element_extent_when_column_varies(
        self, points, plot_context, style_cls, column, categorical, categories
    ):
        """One image spans the element bounds, not the viewport, for any column kind."""
        style = style_cls(column=column, categorical=categorical)
        style.categories = categories
        #
        DatashaderRenderer(points, style, plot_context).render()
        #
        image = plot_context.ax.images[0]
        assert len(plot_context.ax.images) == 1
        assert image.get_extent() == pytest.approx((-2.132, 2.142, 2.914, -1.727), abs=1e-3)
        assert (image.get_array()[..., 3] > 0).any()

    def test_renders_transformed_coordinates_when_coordinate_system_is_scaled(
        self, points, plot_context
    ):
        """Points are transformed into the plotting coordinate system before shading."""
        plot_context.context.coordinate_system = "scaled"
        DatashaderRenderer(_scaled_cs(points), DatashaderStyle(), plot_context).render()
        extent = plot_context.ax.images[0].get_extent()
        assert extent == pytest.approx((-21.32, 21.42, 29.14, -17.27), abs=1e-2)

    def test_draws_and_counts_only_the_rows_whose_colour_value_is_present(self, plot_context):
        """Null colour rows are dropped before aggregation and left out of the cached count."""
        score = np.r_[np.full(8, np.nan), np.arange(92.0)]
        renderer = DatashaderRenderer(
            create_points(PointsConfig(count=100, cols={"score": score})),
            DatashaderStyle(column="score", categorical=False),
            plot_context,
        )
        #
        renderer.render()
        #
        drawn = renderer.resolve_data_values()
        height, width = plot_context.ax.images[0].get_array().shape[:2]
        assert renderer.n_points == 92
        assert len(drawn.index) == 92
        assert not drawn["score"].isnull().any().compute()
        assert f"canvas_size: ({width}, {height})" in pretty(renderer)

    def test_renders_the_same_pixels_when_only_a_later_partition_matches(self, plot_context):
        """A selection with an empty first partition draws what a single partition draws."""
        flag = [0] * 50 + [1] * 50
        single = create_points(PointsConfig(count=100, cols={"flag": flag}))
        split = create_points(PointsConfig(count=100, cols={"flag": flag}, npartitions=2))
        #
        DatashaderRenderer(
            single[single["flag"] == 1], DatashaderStyle(), plot_context
        ).render()
        DatashaderRenderer(split[split["flag"] == 1], DatashaderStyle(), plot_context).render()
        #
        first, second = (image.get_array() for image in plot_context.ax.images)
        assert (first[..., 3] > 0).any()
        np.testing.assert_array_equal(second, first)

    def test_spreads_pixels_when_spread_is_set(self, points, plot_context):
        """A spread renders strictly more opaque pixels than the same frame without it."""
        DatashaderRenderer(points, DatashaderStyle(), plot_context).render()
        style = DatashaderStyle(spread=2)
        #
        DatashaderRenderer(points, style, plot_context).render()
        #
        plain, spread = (image.get_array()[..., 3] > 0 for image in plot_context.ax.images)
        assert spread.sum() > plain.sum()

    def test_computes_cache_on_first_render_and_reuses_afterward_when_rendered_and_repeated(
        self, points, plot_context, mocker
    ):
        """First render pays a single fused execution and caches both canvas facts."""
        renderer = DatashaderRenderer(points, DatashaderStyle(), plot_context)
        spy = mocker.spy(sp.dd, "compute")
        #
        renderer.render()
        #
        assert spy.call_count == 1
        assert renderer.n_points == 100
        assert len(plot_context.ax.images) == 1
        #
        renderer.render()
        pretty(renderer)
        #
        first, second = (image.get_array() for image in plot_context.ax.images)
        assert spy.call_count == 1
        np.testing.assert_array_equal(second, first)

    def test_draws_nothing_and_still_prints_when_the_selection_is_empty(
        self, points, plot_context
    ):
        """An empty selection caches a zero count, draws nothing, and prints its placeholder."""
        renderer = DatashaderRenderer(
            points[points["genes"] == "missing"], DatashaderStyle(), plot_context
        )
        #
        renderer.render()
        #
        assert renderer.n_points == 0
        assert not plot_context.ax.images
        assert "canvas_size: 'Data Extent'" in pretty(renderer)

    @pytest.mark.parametrize(
        "coords",
        [
            pytest.param([(4.0, 4.0), (4.0, 4.0)], id="single-point-extent"),
            pytest.param([(4.0, 0.0), (4.0, 2.0)], id="collapsed-onto-one-x"),
            pytest.param([(0.0, 4.0), (2.0, 4.0)], id="collapsed-onto-one-y"),
        ],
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

    @pytest.mark.parametrize(
        ("column", "categories", "expected_dtype"),
        [
            ("genes", ["CD8", "Treg", "Tumor", "Macrophage"], "category"),
            ("instance_id", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "int64"),
        ],
        ids=["string-column", "int-column"],
    )
    def test_keeps_the_stored_frame_dtype_when_a_column_is_categorised(
        self, points, plot_context, column, categories, expected_dtype
    ):
        """Categorisation lands on the resolved copy, never on the renderer's stored frame."""
        style = DiscreteDatashaderStyle(column=column, categorical=True)
        style.categories = categories
        renderer = DatashaderRenderer(points, style, plot_context)
        #
        renderer.render()
        #
        assert str(renderer.data[column].dtype) == expected_dtype


class TestShapesRendererFactory:
    """``resolve_renderer`` resolves the style, backend, and renderer for a shapes frame."""

    @pytest.fixture
    def handler(self, sdata) -> ShapesHandler:
        """A shapes handler over the fixture's ``test_shapes`` element."""
        return ShapesHandler.from_inputs(sdata, shapes="test_shapes")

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
    def test_resolves_the_style_class_when_shape_id_columns_vary(
        self, handler, plot_context, extra_columns, expected_style
    ):
        """The factory classifies shapes by their standard id columns into typed styles."""
        renderer = ShapesRendererFactory(
            handler=handler, plot_context=plot_context, style=ShapeStyle()
        ).resolve_renderer(
            "test_shapes",
            gpd.GeoDataFrame(
                {"geometry": [Point(0.0, 0.0)], **extra_columns}, geometry="geometry"
            ),
        )
        #
        assert isinstance(renderer.style, expected_style)

    def test_defaults_the_column_to_lname_when_shapes_are_annotations(
        self, handler, plot_context
    ):
        """Annotation shapes colour by their layer name unless a column is given."""
        renderer = ShapesRendererFactory(
            handler=handler, plot_context=plot_context, style=ShapeStyle(column=None)
        ).resolve_renderer(
            "test_shapes",
            gpd.GeoDataFrame(
                {"geometry": [Point(0.0, 0.0)], "lname": ["thing"]}, geometry="geometry"
            ),
        )  #
        assert renderer.style.resolved_column == "lname"

    @pytest.mark.parametrize(
        ("backend", "threshold", "expected_renderer"),
        [
            pytest.param("auto", 1, DatashaderRenderer, id="auto-over-threshold"),
            pytest.param("auto", 100, GeometryRenderer, id="auto-under-threshold"),
            pytest.param("geopandas", 1, GeometryRenderer, id="explicit-geopandas"),
            pytest.param("datashader", 100, DatashaderRenderer, id="explicit-datashader"),
        ],
    )
    def test_resolves_the_renderer_when_backend_and_threshold_vary(
        self, sdata, handler, plot_context, backend, threshold, expected_renderer
    ):
        """Auto picks datashader at the threshold; an explicit backend ignores it."""
        renderer = ShapesRendererFactory(
            handler=handler,
            plot_context=plot_context,
            style=ShapeStyle(backend=backend, datashader_threshold=threshold, column="score"),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        #
        assert isinstance(renderer, expected_renderer)

    def test_raises_when_the_backend_is_unsupported(self, sdata, handler, plot_context):
        """Only geopandas, datashader, and auto resolve for shapes."""
        factory = ShapesRendererFactory(
            handler=handler,
            plot_context=plot_context,
            style=ShapeStyle(backend="unknown", column="score"),
        )
        #
        with pytest.raises(ValueError, match="Unsupported backend"):
            factory.resolve_renderer("test_shapes", sdata["test_shapes"])

    def test_drops_the_column_when_an_explicit_colour_is_set(
        self, sdata, handler, plot_context
    ):
        """A style colour wins over the colour column."""
        renderer = ShapesRendererFactory(
            handler=handler,
            plot_context=plot_context,
            style=ShapeStyle(column="phenotype", color="red"),
        ).resolve_renderer("test_shapes", sdata["test_shapes"])
        #
        assert renderer.style.resolved_column is None
        assert renderer.style.color == "red"

    @pytest.mark.parametrize(
        ("column", "declared", "categorical", "categories", "legend_cls"),
        [
            ("phenotype", None, True, ["a", "b"], DiscreteGeomLegend),
            ("score", False, False, None, ContinuousGeomLegend),
        ],
        ids=["discrete-column", "declared-continuous-column"],
    )
    def test_resolves_column_facts_when_column_kind_varies(
        self, handler, plot_context, column, declared, categorical, categories, legend_cls
    ):
        """The resolved style carries the column kind, its present categories, and legend."""
        renderer = ShapesRendererFactory(
            handler=handler,
            plot_context=plot_context,
            style=ShapeStyle(column=column, categorical=declared),
        ).resolve_renderer(
            "test_shapes",
            create_polygons(
                CellPolygonConfig(count=4, cols={"phenotype": ["b", "a", "b", "a"]})
            ),
        )
        #
        assert renderer.style.resolved_column == column
        assert renderer.style.categorical is categorical
        assert renderer.style.categories == categories
        assert renderer.style.legend_cls is legend_cls

    def test_returns_none_when_the_colour_column_is_all_null(
        self, sdata, handler, plot_context
    ):
        """A column with no values leaves nothing to colour by, so no renderer is built."""
        renderer = ShapesRendererFactory(
            handler=handler, plot_context=plot_context, style=ShapeStyle(column="score")
        ).resolve_renderer("test_shapes", sdata["test_shapes"].assign(score=np.nan))
        #
        assert renderer is None


class TestPointsRendererFactory:
    """``resolve_renderer`` resolves the datashader style for a dask points frame."""

    @pytest.fixture
    def handler(self, sdata) -> PointsHandler:
        """A points handler over the fixture's ``test_points`` element."""
        return PointsHandler.from_inputs(sdata, points="test_points")

    @pytest.mark.parametrize(
        ("column", "expected_style"),
        [
            pytest.param(None, DatashaderStyle, id="no-column"),
            pytest.param("x", DatashaderStyle, id="continuous-column"),
            pytest.param("instance_id", DiscreteDatashaderStyle, id="few-unique-int-column"),
            pytest.param("genes", DiscreteDatashaderStyle, id="categorical-column"),
        ],
    )
    def test_resolves_the_datashader_style_when_column_varies(
        self, sdata, handler, plot_context, column, expected_style
    ):
        """Categorical or few-unique columns get the discrete style, others the continuous."""
        renderer = PointsRendererFactory(
            handler=handler, plot_context=plot_context, style=PointsStyle(column=column)
        ).resolve_renderer("test_points", sdata["test_points"])
        #
        assert isinstance(renderer, DatashaderRenderer)
        assert isinstance(renderer.style, expected_style)

    @pytest.mark.parametrize(
        ("declared", "npartitions"),
        [
            pytest.param(None, 1, id="discovered-one-partition"),
            pytest.param(None, 3, id="discovered-three-partitions"),
            pytest.param(True, 3, id="declared-three-partitions"),
        ],
    )
    def test_resolves_categories_in_value_order_when_partition_count_varies(
        self, sdata, handler, plot_context, declared, npartitions
    ):
        """Discovered or declared, the present categories come back sorted on any layout."""
        renderer = PointsRendererFactory(
            handler=handler,
            plot_context=plot_context,
            style=PointsStyle(column="instance_id", categorical=declared),
        ).resolve_renderer(
            "test_points", sdata["test_points"].repartition(npartitions=npartitions)
        )
        #
        assert renderer.style.categories == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    @pytest.mark.parametrize(
        ("column", "expected_dtype"),
        [
            pytest.param("genes_anno", "string", id="string-column"),
            pytest.param("instance_id", "int64", id="int-column"),
        ],
    )
    def test_keeps_the_frame_and_its_dtype_when_resolving(
        self, sdata, handler, plot_context, column, expected_dtype
    ):
        """Resolution hands the renderer the given frame without retyping its column."""
        renderer = PointsRendererFactory(
            handler=handler, plot_context=plot_context, style=PointsStyle(column=column)
        ).resolve_renderer("test_points", sdata["test_points"])
        #
        assert renderer.data is sdata["test_points"]
        assert str(sdata["test_points"][column].dtype) == expected_dtype

    @pytest.mark.parametrize(
        ("dtype", "categorical"),
        [
            pytest.param("float64", None, id="numeric"),
            pytest.param("string", None, id="string"),
            pytest.param("category", None, id="categorical-without-categories"),
            pytest.param("float64", False, id="numeric-declared-continuous"),
        ],
    )
    def test_returns_none_when_the_colour_column_is_all_null(
        self, handler, plot_context, dtype, categorical
    ):
        """A column with no values leaves nothing to colour by, so no renderer is built."""
        points = create_points(
            PointsConfig(count=100, cols={"empty": pd.Series([None] * 100, dtype=dtype)})
        )
        renderer = PointsRendererFactory(
            handler=handler,
            plot_context=plot_context,
            style=PointsStyle(column="empty", categorical=categorical),
        ).resolve_renderer("test_points", points)
        #
        assert renderer is None

    def test_returns_none_when_an_all_null_column_declares_categories(
        self, handler, plot_context
    ):
        """Declared categories are not values: the column has nothing to colour by."""
        points = create_points(
            PointsConfig(
                count=100,
                cols={"empty": pd.Series([None] * 100, dtype=CategoricalDtype(["absent"]))},
            )
        )
        renderer = PointsRendererFactory(
            handler=handler, plot_context=plot_context, style=PointsStyle(column="empty")
        ).resolve_renderer("test_points", points)
        #
        assert renderer is None

    def test_returns_none_when_an_all_null_dask_column_has_unknown_categories(
        self, sdata, handler, plot_context
    ):
        """An unknown-categories column is read through its values, which are all null."""
        points = sdata["test_points"]
        empty = points["genes_anno"].where(points["x"].isnull()).astype("category")
        renderer = PointsRendererFactory(
            handler=handler, plot_context=plot_context, style=PointsStyle(column="empty")
        ).resolve_renderer("test_points", points.assign(empty=empty))
        #
        assert renderer is None
