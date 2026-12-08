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

from sidus.logging.exceptions import SchemeNonNumericColumnError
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
from sidus.utils._spatial import BBox

# the first three tab10 colours at the alpha the scheme tests draw with
CLASS_COLORS = [
    (0.1216, 0.4667, 0.7059, 0.6),
    (1.0, 0.498, 0.0549, 0.6),
    (0.1725, 0.6275, 0.1725, 0.6),
]


class TestGeometryRenderer:
    """``render`` draws fills and column-coded outlines for geometry shapes."""

    def test_matches_outlines_to_fills_when_an_absent_dtype_category_widens_the_span(
        self, plot_context
    ):
        """Outlines normalize over the dtype's categories, not the ones a row carries."""
        values = pd.Categorical(
            ["Treg", "Tumor", "CD8", "Tumor"],
            categories=["Tumor", "CD8", "Treg", "Macrophage"],
            ordered=True,
        )
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.6, edgealpha=0.6)
        style.categories = ["Treg", "Tumor", "CD8"]
        #
        GeometryRenderer(
            create_polygons(CellPolygonConfig(count=4, cols={"phenotype": values})),
            style,
            plot_context,
        ).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=4)

    def test_skips_outlines_for_rows_missing_a_colour_value_or_a_geometry(self, plot_context):
        """Neither a missing colour value nor a missing geometry draws an outline."""
        shapes = create_polygons(
            CellPolygonConfig(count=4, cols={"phenotype": ["Treg", None, "CD8", "Tumor"]})
        )
        shapes.loc[shapes.index[2], "geometry"] = None
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.6, edgealpha=0.6)
        style.categories = ["Treg", "Tumor", "CD8"]
        #
        GeometryRenderer(shapes, style, plot_context).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=2)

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
            column="score", categorical=False, alpha=0.6, edgealpha=0.6, **limits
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

    def test_draws_column_boundaries_at_the_edge_alpha_when_column_is_set(
        self, cell_shapes, plot_context
    ):
        """Column-coloured boundaries take ``edgealpha``, not the fills' ``alpha``."""
        style = GeomStyle(column="phenotype", categorical=True, alpha=0.9, edgealpha=0.4)
        style.categories = ["CD8", "Treg", "Tumor", "Macrophage"]
        #
        GeometryRenderer(cell_shapes, style, plot_context).render()
        #
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert outlines[0].get_alpha() == pytest.approx(0.4)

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

    def test_colours_by_the_index_and_keeps_the_stored_frame_when_column_names_it(
        self, cell_shapes, plot_context
    ):
        """A colour column held in the index is read on the resolved copy, not the stored frame."""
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

    @pytest.mark.parametrize(
        ("scheme_labels", "expected_labels"),
        [
            pytest.param("ranges", ["1.00, 2.67", "2.67, 4.33", "4.33, 6.00"], id="ranges"),
            pytest.param("classes", ["0", "1", "2"], id="classes"),
        ],
    )
    def test_draws_scheme_classes_lowest_first_whichever_labels_are_selected(
        self, plot_context, scheme_labels, expected_labels
    ):
        """A scheme'd column draws one colour per class, lowest first, under either mode."""
        shapes = create_polygons(
            CellPolygonConfig(count=6, cols={"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        )
        style = GeomStyle(
            column="score",
            scheme="quantiles",
            k=3,
            scheme_labels=scheme_labels,
            legend=True,
            legend_cls=DiscreteGeomLegend,
            alpha=0.6,
            edgealpha=0.6,
        )
        #
        GeometryRenderer(shapes, style, plot_context).render()
        #
        assert_fills_match_outlines(plot_context.ax, n_outlines=6)
        assert [t.get_text() for t in plot_context.ax.get_legend().get_texts()] == (
            expected_labels
        )
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        np.testing.assert_allclose(
            outlines[0].get_edgecolors(),
            [CLASS_COLORS[i] for i in (0, 0, 1, 1, 2, 2)],
            atol=1e-4,
        )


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
        ("style_cls", "categorical", "categories"),
        [
            pytest.param(DatashaderStyle, False, None, id="continuous"),
            pytest.param(
                DiscreteDatashaderStyle, True, [2.0, 3.0, 4.0, 5.0, 6.0], id="discrete"
            ),
        ],
    )
    def test_renders_one_image_from_the_non_null_rows_when_shading_kind_varies(
        self, style_cls, categorical, categories
    ):
        """Either shading draws one image from the rows whose colour value is present."""
        shapes = create_polygons(
            SpotPolygonConfig(count=6, cols={"value": [np.nan, 2.0, 3.0, 4.0, 5.0, 6.0]})
        )
        style = style_cls(column="value", categorical=categorical)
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

    def test_colours_by_the_index_and_keeps_the_stored_frame_when_column_names_it(self):
        """A colour column held in the index is reset on the resolved copy, not the stored frame."""
        style = DiscreteDatashaderStyle(column="spot_id", categorical=True)
        style.categories = self.shapes.index.tolist()
        renderer = DatashaderRenderer(self.shapes, style, self.plot_context)
        #
        renderer.render()
        #
        assert len(self.plot_context.ax.images) == 1
        assert renderer.resolve_data_values()["spot_id"].tolist() == self.shapes.index.tolist()
        assert renderer.data is self.shapes
        assert "spot_id" not in renderer.data.columns

    def test_draws_at_the_element_extent_and_reports_its_canvas_size(self):
        """The image spans the element's bounds and the repr reads the drawn size after."""
        xmin, ymin, xmax, ymax = self.shapes.total_bounds
        assert "canvas_size: 'Data Extent'" in pretty(self.renderer)
        #
        self.renderer.render()
        #
        image = self.plot_context.ax.images[0]
        height, width = image.get_array().shape[:2]
        assert image.get_extent() == pytest.approx((xmin, xmax, ymax, ymin))
        assert self.plot_context.context.bbox == BBox(xmin=0.0, xmax=2.0, ymin=0.0, ymax=2.0)
        assert f"canvas_size: ({width}, {height})" in pretty(self.renderer)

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

    def test_draws_one_image_from_a_classified_frame_when_scheme_is_set(self):
        """A scheme'd shapes frame classifies and draws through the discrete style."""
        shapes = create_polygons(
            SpotPolygonConfig(count=6, cols={"value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        )
        style = DiscreteDatashaderStyle(column="value", scheme="quantiles", k=3)
        #
        DatashaderRenderer(shapes, style, self.plot_context).render()
        #
        assert len(self.plot_context.ax.images) == 1
        np.testing.assert_allclose(style.bin_edges, [2.666667, 4.333333, 6.0], rtol=1e-6)


class TestDatashaderRendererPoints:
    """``render`` rasterises a dask points frame lazily onto an element-derived canvas."""

    def test_draws_at_the_element_extent_in_the_plotting_coordinate_system(
        self, points, plot_context
    ):
        """One image spans the element bounds, transformed into the plotting system."""
        DatashaderRenderer(points, DatashaderStyle(), plot_context).render()
        plot_context.context.coordinate_system = "scaled"
        DatashaderRenderer(scaled_cs(points), DatashaderStyle(), plot_context).render()
        #
        plain, scaled = plot_context.ax.images
        assert plain.get_extent() == pytest.approx((-2.132, 2.142, 2.914, -1.727), abs=1e-3)
        assert scaled.get_extent() == pytest.approx((-21.32, 21.42, 29.14, -17.27), abs=1e-2)
        assert (plain.get_array()[..., 3] > 0).any()

    @pytest.mark.parametrize(
        ("column", "categories", "expected_dtype"),
        [
            ("genes", ["CD8", "Treg", "Tumor", "Macrophage"], "category"),
            ("instance_id", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "int64"),
        ],
        ids=["string-column", "int-column"],
    )
    def test_draws_one_image_without_retyping_the_stored_frame_when_a_column_is_categorised(
        self, points, plot_context, column, categories, expected_dtype
    ):
        """Categorisation lands on the resolved copy, never on the renderer's stored frame."""
        style = DiscreteDatashaderStyle(column=column, categorical=True)
        style.categories = categories
        renderer = DatashaderRenderer(points, style, plot_context)
        #
        renderer.render()
        #
        assert len(plot_context.ax.images) == 1
        assert (plot_context.ax.images[0].get_array()[..., 3] > 0).any()
        assert str(renderer.data[column].dtype) == expected_dtype

    def test_colours_by_the_named_index_and_keeps_the_stored_frame(self, points, plot_context):
        """A dask frame keyed by its colour column is reset on the resolved copy, lazily."""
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
        DatashaderRenderer(points, DatashaderStyle(spread=2), plot_context).render()
        #
        plain, spread = (image.get_array()[..., 3] > 0 for image in plot_context.ax.images)
        assert spread.sum() > plain.sum()

    def test_computes_the_canvas_facts_once_across_repeated_renders(
        self, points, plot_context, mocker
    ):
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

    def test_materialises_a_classified_lazy_column_once_across_repeated_renders(
        self, plot_context, mocker
    ):
        """A scheme'd points column is computed once and the fitted classes drawn twice."""
        points = create_points(
            PointsConfig(count=6, cols={"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        )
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

    @pytest.fixture
    def spot_keyed(self, sdata, plot_context):
        """Build a factory and the annotated frame for a ``spot_id``-keyed shapes element.

        The primary table keys its rows by ``cell_id`` and carries an ``lname`` that repeats
        those ids, so a join on either name brings an annotation-side key into the frame.
        """
        table = sdata["test_rna"]
        table.obs["lname"] = table.obs["cell_id"].astype(str).to_numpy()
        shapes = sdata["test_shapes"].copy()
        shapes["spot_id"] = table.obs["cell_id"].astype(str).to_numpy()
        sdata["test_shapes"] = shapes.reset_index(drop=True).set_index("spot_id")

        def build(**query):
            handler = ShapesHandler.from_inputs(sdata, "test", **query)
            factory = ShapesRendererFactory(handler, plot_context, ShapeStyle())
            return factory, handler.query("test_shapes")

        return build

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

    def test_resolves_the_spots_style_when_a_joined_cell_id_differs_from_the_frame_key(
        self, spot_keyed
    ):
        """A ``cell_id`` the annotation relation brings never makes a spots frame cells."""
        factory, shapes = spot_keyed(
            column={"total_counts": {"table_name": "test_rna"}},
            join={"left_on": "spot_id", "right_on": "cell_id"},
        )
        #
        renderer = factory.resolve_renderer("test_shapes", shapes)
        #
        assert isinstance(renderer.style, SpotsGeomStyle)

    def test_leaves_the_column_unset_when_a_where_only_join_brings_an_lname_key(
        self, spot_keyed
    ):
        """A joined ``lname`` key never makes the frame an annotation, so no default column."""
        factory, shapes = spot_keyed(
            where=where("total_counts", 0, ">"),
            join={"left_on": "spot_id", "right_on": "lname"},
        )
        #
        renderer = factory.resolve_renderer("test_shapes", shapes)
        #
        assert "lname" in shapes.columns
        assert isinstance(renderer.style, SpotsGeomStyle)
        assert renderer.style.resolved_column is None

    def test_defaults_the_column_to_lname_when_shapes_are_annotations(self):
        """Annotation shapes colour by their layer name unless a column is given."""
        shapes = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)], "lname": ["thing"]}, geometry="geometry"
        )
        #
        renderer = self.factory(style=ShapeStyle(column=None)).resolve_renderer(
            "test_shapes", shapes
        )
        #
        assert renderer.style.resolved_column == "lname"

    def test_colours_by_the_index_when_annotations_are_keyed_by_their_layer_name(self):
        """Annotation shapes keyed by ``lname`` in the index colour by it, read off the index."""
        shapes = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)], "lname": ["thing"]}, geometry="geometry"
        ).set_index("lname")
        #
        renderer = self.factory(style=ShapeStyle(column=None)).resolve_renderer(
            "test_shapes", shapes
        )
        #
        assert renderer.style.resolved_column == "lname"
        assert renderer.style.categorical is True
        assert renderer.style.categories == ["thing"]
        assert renderer.data is shapes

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
        self, backend, threshold, expected_renderer
    ):
        """Auto picks datashader at the threshold; an explicit backend ignores it."""
        style = ShapeStyle(backend=backend, datashader_threshold=threshold, column="score")
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert isinstance(renderer, expected_renderer)

    def test_raises_when_the_backend_is_unsupported(self):
        """Only geopandas, datashader, and auto resolve for shapes."""
        factory = self.factory(style=ShapeStyle(backend="unknown", column="score"))
        #
        with pytest.raises(ValueError, match="Unsupported backend"):
            factory.resolve_renderer("test_shapes", self.shapes)

    def test_drops_the_column_and_leaves_a_scheme_inert_when_a_colour_is_set(self):
        """A style colour wins over the colour column, leaving a scheme nothing to classify."""
        style = ShapeStyle(column="phenotype", color="red", scheme="quantiles")
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert renderer.style.resolved_column is None
        assert renderer.style.color == "red"

    def test_is_inert_when_a_scheme_has_no_column_to_classify(self):
        """A scheme without a colour column resolves a renderer that colours by nothing."""
        style = ShapeStyle(column=None, scheme="quantiles")
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert renderer.style.resolved_column is None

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

    @pytest.mark.parametrize(
        "scheme",
        [pytest.param(None, id="plain-column"), pytest.param("quantiles", id="scheme-column")],
    )
    def test_returns_none_when_the_colour_column_is_all_null(self, scheme):
        """A column with no values leaves nothing to colour by, classified or not."""
        style = ShapeStyle(column="score", scheme=scheme)
        #
        renderer = self.factory(style=style).resolve_renderer(
            "test_shapes", self.shapes.assign(score=np.nan)
        )
        #
        assert renderer is None

    def test_resolves_a_scheme_column_as_discrete_without_reading_its_values(self):
        """A scheme'd column settles as discrete and keeps the given frame untouched."""
        style = ShapeStyle(column="score", scheme="quantiles", k=3)
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert renderer.style.categorical is True
        assert renderer.style.legend_cls is DiscreteGeomLegend
        assert renderer.data is self.shapes
        assert str(self.shapes["score"].dtype) == "float64"

    def test_raises_the_named_error_for_a_non_numeric_scheme_column(self):
        """A `scheme` on a non-numeric column raises before any data is read."""
        shapes = create_polygons(
            CellPolygonConfig(count=4, cols={"phenotype": ["a", "b", "c", "d"]})
        )
        factory = self.factory(style=ShapeStyle(column="phenotype", scheme="quantiles"))
        #
        with pytest.raises(SchemeNonNumericColumnError, match=r"phenotype.*quantiles"):
            factory.resolve_renderer("test_shapes", shapes)

    def test_warns_and_classifies_anyway_when_categorical_false_conflicts_with_scheme(
        self, caplog
    ):
        """An explicit `categorical=False` alongside a scheme warns and resolves discrete."""
        style = ShapeStyle(column="score", scheme="quantiles", k=3, categorical=False)
        #
        with caplog.at_level("WARNING", logger="sidus"):
            renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert renderer.style.categorical is True
        assert "'scheme' classifies 'score'" in caplog.text

    @pytest.mark.parametrize(
        ("threshold", "expected_renderer", "expected_style"),
        [
            pytest.param(1, DatashaderRenderer, DiscreteDatashaderStyle, id="over-threshold"),
            pytest.param(100, GeometryRenderer, CellsPolygonGeomStyle, id="under-threshold"),
        ],
    )
    def test_routes_a_scheme_column_by_the_datashader_threshold(
        self, threshold, expected_renderer, expected_style
    ):
        """A scheme routes like any discrete column: the threshold decides the backend."""
        style = ShapeStyle(
            column="score", scheme="quantiles", k=3, datashader_threshold=threshold
        )
        #
        renderer = self.factory(style=style).resolve_renderer("test_shapes", self.shapes)
        #
        assert isinstance(renderer, expected_renderer)
        assert isinstance(renderer.style, expected_style)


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
        [
            pytest.param(None, DatashaderStyle, id="no-column"),
            pytest.param("x", DatashaderStyle, id="continuous-column"),
            pytest.param("instance_id", DiscreteDatashaderStyle, id="few-unique-int-column"),
            pytest.param("genes", DiscreteDatashaderStyle, id="categorical-column"),
        ],
    )
    def test_resolves_the_datashader_style_when_column_varies(self, column, expected_style):
        """Categorical or few-unique columns get the discrete style, others the continuous."""
        renderer = self.factory(style=PointsStyle(column=column)).resolve_renderer(
            "test_points", self.points
        )
        #
        assert isinstance(renderer, DatashaderRenderer)
        assert isinstance(renderer.style, expected_style)

    @pytest.mark.parametrize(
        "declared", [pytest.param(None, id="discovered"), pytest.param(True, id="declared")]
    )
    def test_resolves_categories_in_value_order_when_discovered_or_declared(self, declared):
        """Discovered or declared, the present categories come back sorted."""
        style = PointsStyle(column="instance_id", categorical=declared)
        #
        renderer = self.factory(style=style).resolve_renderer("test_points", self.points)
        #
        assert renderer.style.categories == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    @pytest.mark.parametrize(
        ("column", "expected_dtype"),
        [
            pytest.param("genes_anno", "string", id="string-column"),
            pytest.param("instance_id", "int64", id="int-column"),
        ],
    )
    def test_keeps_the_frame_and_its_dtype_when_resolving(self, column, expected_dtype):
        """Resolution hands the renderer the given frame without retyping its column."""
        renderer = self.factory(style=PointsStyle(column=column)).resolve_renderer(
            "test_points", self.points
        )
        #
        assert renderer.data is self.points
        assert str(self.points[column].dtype) == expected_dtype

    @pytest.mark.parametrize(
        ("dtype", "categorical"),
        [
            pytest.param("float64", None, id="numeric"),
            pytest.param("string", None, id="string"),
            pytest.param("category", None, id="categorical-without-categories"),
            pytest.param("float64", False, id="numeric-declared-continuous"),
        ],
    )
    def test_returns_none_when_the_colour_column_is_all_null(self, dtype, categorical):
        """A column with no values leaves nothing to colour by, so no renderer is built."""
        points = create_points(
            PointsConfig(count=100, cols={"empty": pd.Series([None] * 100, dtype=dtype)})
        )
        style = PointsStyle(column="empty", categorical=categorical)
        #
        renderer = self.factory(style=style).resolve_renderer("test_points", points)
        #
        assert renderer is None

    def test_returns_none_when_an_all_null_column_carries_declared_or_unknown_categories(self):
        """Declared and unknown categories are not values: there is nothing to colour by."""
        declared = create_points(
            PointsConfig(
                count=100,
                cols={"empty": pd.Series([None] * 100, dtype=CategoricalDtype(["absent"]))},
            )
        )
        unknown = self.points.assign(
            empty=self.points["genes_anno"].where(self.points["x"].isnull()).astype("category")
        )
        #
        for points in (declared, unknown):
            resolved = self.factory(style=PointsStyle(column="empty")).resolve_renderer(
                "test_points", points
            )
            assert resolved is None

    def test_resolves_a_scheme_column_as_discrete_without_reading_its_values(self):
        """A scheme'd points column settles as discrete and keeps the given frame untouched."""
        points = create_points(PointsConfig(count=100, cols={"score": np.arange(100.0)}))
        style = PointsStyle(column="score", scheme="quantiles", k=3)
        #
        renderer = self.factory(style=style).resolve_renderer("test_points", points)
        #
        assert isinstance(renderer, DatashaderRenderer)
        assert isinstance(renderer.style, DiscreteDatashaderStyle)
        assert renderer.data is points
        assert str(points["score"].dtype) == "float64"
