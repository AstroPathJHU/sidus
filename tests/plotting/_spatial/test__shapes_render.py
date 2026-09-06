"""Tests for datashader and geopandas shapes rendering behavior.

Renderer selection, style classification, and drawing are covered through the
factories' public ``resolve_renderer`` and the renderers' ``render`` surface.
Style construction rules live in ``test__shapes_styles.py``.
"""

import warnings
from typing import ClassVar

import dask.base
import dask.dataframe as dd
import geopandas as gpd
import mapclassify
import numpy as np
import pandas as pd
import pytest
from IPython.lib.pretty import pretty
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from pandas import CategoricalDtype
from shapely.geometry import Point
from spatialdata.models import PointsModel
from spatialdata.transformations import Scale, get_transformation, set_transformation
from spatialdata.transformations.transformations import Identity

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

# pylint: disable=protected-access


def _factory(mock_sdata, plot_context, style=None):
    """Build a ShapesRendererFactory over the ``test_shapes`` element."""
    shapes_handler = ShapesHandler.from_inputs(mock_sdata, shapes="test_shapes")
    return ShapesRendererFactory(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style or ShapeStyle(),
    )


def _datashader_factory(mock_sdata, plot_context, style=None, categorical=None):
    """Resolve a datashader renderer for ``test_shapes`` through the factory."""
    shapes_handler = ShapesHandler.from_inputs(
        mock_sdata, shapes={"test_shapes": {"name": "shape"}}
    )
    style = style or ShapeStyle()
    style.backend = "datashader"
    style.categorical = categorical

    return ShapesRendererFactory(
        shapes=shapes_handler,
        plot_context=plot_context,
        style=style,
    ).resolve_renderer("test_shapes", mock_sdata["test_shapes"])


def _geometry_renderer(mock_sdata, plot_context, style):
    """Resolve the geopandas renderer for ``test_shapes`` through the factory."""
    return _factory(mock_sdata, plot_context, style=style).resolve_renderer(
        "test_shapes", mock_sdata["test_shapes"]
    )


class TestGeometryRenderer:
    """Validate boundary line-collection rendering for geometry shapes."""

    def test_skips_boundary_lines_when_all_geometries_are_points(
        self, points_gdf, plot_context
    ):
        """Point geometries have empty boundaries, so a render draws no line collection."""
        style = GeomStyle(column="group")
        renderer = GeometryRenderer(data=points_gdf, style=style, plot_context=plot_context)
        renderer.render()
        assert plot_context.ax.collections
        assert not any(isinstance(c, LineCollection) for c in plot_context.ax.collections)


class TestGeometryRendererBoundaryColors:
    """Column-coloured outlines must agree with the fills they trace."""

    #: Equal fill and edge alpha so the two RGBA arrays are directly comparable.
    MATCHED_ALPHA: ClassVar[dict[str, float]] = {"alpha": 0.6, "edgealpha": 0.6}

    @staticmethod
    def _drawn_colors(ax) -> tuple[np.ndarray, np.ndarray]:
        """Return the polygon fill RGBA and the boundary outline RGBA drawn on ``ax``."""
        for collection in ax.collections:
            collection.update_scalarmappable()
        fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
        outlines = [c for c in ax.collections if isinstance(c, LineCollection)]
        return fills[0].get_facecolors(), outlines[0].get_edgecolors()

    def test_matches_outlines_to_fills_for_non_lexicographic_categories(
        self, mock_sdata, plot_context
    ):
        """A pre-categorised column must colour outlines by its own category order."""
        shapes = mock_sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        style = ShapeStyle(column="phenotype", kwargs=dict(self.MATCHED_ALPHA))
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        fills, outlines = self._drawn_colors(plot_context.ax)
        assert np.allclose(fills, outlines)

    def test_matches_outlines_to_fills_for_string_column(self, mock_sdata, plot_context):
        """The previously safe plain-string column must keep agreeing."""
        style = ShapeStyle(column="phenotype", kwargs=dict(self.MATCHED_ALPHA))
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        fills, outlines = self._drawn_colors(plot_context.ax)
        assert np.allclose(fills, outlines)

    def test_matches_outlines_to_fills_for_continuous_column(self, mock_sdata, plot_context):
        """Continuous outlines must share the fills' full-column normalization."""
        shapes = mock_sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        style = ShapeStyle(column="score", categorical=False, kwargs=dict(self.MATCHED_ALPHA))
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        fills, outlines = self._drawn_colors(plot_context.ax)
        assert np.allclose(fills, outlines)

    def test_keeps_outline_scale_when_a_category_has_no_polygons(
        self, mock_sdata, plot_context
    ):
        """A category drawn only as points must not rescale the polygon outlines."""
        shapes = mock_sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        without_boundary = shapes["phenotype"] == "Macrophage"
        shapes.loc[without_boundary, "geometry"] = shapes.loc[
            without_boundary, "geometry"
        ].centroid
        style = ShapeStyle(column="phenotype", kwargs=dict(self.MATCHED_ALPHA))
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        fills, outlines = self._drawn_colors(plot_context.ax)
        assert np.allclose(fills, outlines)

    def test_leaves_geometries_with_a_missing_category_unoutlined(
        self, mock_sdata, plot_context
    ):
        """A geometry the fill skips for a missing value must not be outlined."""
        shapes = mock_sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        shapes.loc[shapes.index[:2], "phenotype"] = None
        style = ShapeStyle(column="phenotype", kwargs=dict(self.MATCHED_ALPHA))
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        fills, outlines = self._drawn_colors(plot_context.ax)
        assert len(outlines) == len(shapes.index) - 2
        assert np.allclose(fills, outlines)

    def test_normalizes_outlines_over_explicit_vmin_and_vmax(self, mock_sdata, plot_context):
        """Explicit colour limits reach the fill, so the outlines must share them."""
        shapes = mock_sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        style = ShapeStyle(
            column="score",
            categorical=False,
            kwargs={**self.MATCHED_ALPHA, "vmin": 0.0, "vmax": 100.0},
        )
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        fills, outlines = self._drawn_colors(plot_context.ax)
        assert np.allclose(fills, outlines)

    @pytest.mark.parametrize("edgealpha", [0.4, 1.0])
    def test_draws_column_boundaries_at_the_configured_edge_alpha(
        self, mock_sdata, plot_context, edgealpha
    ):
        """Column-coloured boundaries must use ``edgealpha`` unchanged."""
        style = ShapeStyle(column="phenotype", kwargs={"edgealpha": edgealpha})
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        outlines = [c for c in plot_context.ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert outlines[0].get_alpha() == pytest.approx(edgealpha)


class TestDatashaderRendererContinuous:
    """Validate continuous aggregation renderer behavior."""

    @pytest.fixture(autouse=True)
    def _wide_bbox(self, plot_context) -> None:
        """Pin the plot bbox to the shapes' 0..256 extent."""
        plot_context.context.bbox = (0, 256, 0, 256)

    @pytest.mark.parametrize("agg_func", [None, "mean", "sum", "count"])
    def test_renders_continuous_column_when_agg_varies(
        self, mock_sdata_spots, plot_context, agg_func
    ):
        """A continuous column renders one image for the default and named aggs."""
        rng = np.random.default_rng(seed=42)
        mock_sdata_spots["test_shapes"]["value"] = rng.random(
            len(mock_sdata_spots["test_shapes"])
        )
        style = DatashaderStyle(column="value", agg=agg_func)
        render = _datashader_factory(
            mock_sdata_spots, plot_context, style=style, categorical=False
        )
        render.render()
        assert len(plot_context.ax.images) == 1


class TestDatashaderRendererDiscrete:
    """Validate discrete aggregation renderer behavior."""

    @pytest.fixture(autouse=True)
    def _wide_bbox(self, plot_context) -> None:
        """Pin the plot bbox to the shapes' 0..256 extent."""
        plot_context.context.bbox = (0, 256, 0, 256)

    @pytest.mark.parametrize("agg_func", [None, "count"])
    def test_renders_discrete_column_when_agg_varies(
        self, mock_sdata_spots, plot_context, agg_func
    ):
        """A discrete column renders one image for the default and count aggs."""
        style = DiscreteDatashaderStyle(column="phenotype", agg=agg_func)
        render = _datashader_factory(
            mock_sdata_spots, plot_context, style=style, categorical=True
        )
        render.render()
        assert len(plot_context.ax.images) == 1


class TestDatashaderRendererEdgeCases:
    """Validate edge cases for datashader shapes rendering."""

    @pytest.fixture(autouse=True)
    def _wide_bbox(self, plot_context) -> None:
        """Pin the plot bbox to the shapes' 0..256 extent."""
        plot_context.context.bbox = (0, 256, 0, 256)

    def test_drops_na_rows_when_the_agg_column_has_missing_values(
        self, mock_sdata, plot_context
    ):
        """Renderer should remove NA rows from selected aggregation column."""
        mock_sdata["test_shapes"].loc[:, "data"] = np.arange(len(mock_sdata["test_shapes"]))
        mock_sdata["test_shapes"].loc["test_cell_1", "data"] = pd.NA
        style = DatashaderStyle(column="data")
        render = _datashader_factory(mock_sdata, plot_context, style=style)
        data = render.resolve_data_values()
        assert len(data) == 7

    def test_keeps_stored_polygons_when_resolving_data_values(self, mock_sdata, plot_context):
        """Centroid conversion happens on a per-render copy, not the stored frame."""
        render = _datashader_factory(mock_sdata, plot_context, style=DatashaderStyle())
        out = render.resolve_data_values()
        assert (out.geometry.geom_type == "Point").all()
        assert (render.data.geometry.geom_type == "Polygon").all()


class TestDatashaderCanvasDerivesFromElement:
    """ADR 0006: a canvas comes from its element's bounds and density, not the viewport.

    Each test gives the element a ``0..256`` extent while the plot viewport is a much
    smaller, differently shaped ``x 0..8`` by ``y 0..2`` box, so an element-derived
    canvas and a viewport-derived one cannot be confused for each other.
    """

    @staticmethod
    def _element_render(mock_sdata, plot_context, points_gdf) -> DatashaderRenderer:
        """Build a renderer whose element spans 0..256 inside a small viewport."""
        plot_context.context.bbox = (0, 2, 0, 8)
        mock_sdata["test_shapes"] = points_gdf
        _factory = _datashader_factory(
            mock_sdata,
            plot_context,
            style=DatashaderStyle(column="value"),
            categorical=False,
        )
        _factory.resolve_data_values()
        return _factory

    def test_aggregates_over_the_element_extent_not_the_viewport(
        self, mock_sdata, points_gdf, plot_context
    ):
        """The canvas ranges follow the element's own bounds, not the plot bbox."""
        render = self._element_render(mock_sdata, plot_context, points_gdf)
        canvas = render._get_canvas()
        assert canvas.x_range == pytest.approx((0.0, 256.0))
        assert canvas.y_range == pytest.approx((0.0, 256.0))

    def test_sizes_the_canvas_from_the_element_aspect_not_the_viewport_aspect(
        self, mock_sdata, points_gdf, plot_context
    ):
        """Pixel dimensions follow the element's square extent, not the 4:1 viewport."""
        render = self._element_render(mock_sdata, plot_context, points_gdf)
        canvas = render._get_canvas()
        assert canvas.plot_width == canvas.plot_height

    def test_places_the_element_raster_into_the_viewport_through_its_extent(
        self, mock_sdata, points_gdf, plot_context
    ):
        """The drawn image is positioned at the element's bounds, overflowing the bbox."""
        render = self._element_render(mock_sdata, plot_context, points_gdf)
        render.render()
        #
        image = plot_context.ax.images[0]
        assert image.get_extent() == pytest.approx((0.0, 256.0, 256.0, 0.0))

    @pytest.mark.parametrize(
        ("origin", "expected_extent"),
        [
            ("upper", (0.0, 256.0, 256.0, 0.0)),
            ("lower", (0.0, 256.0, 0.0, 256.0)),
        ],
    )
    def test_places_canvas_row_zero_at_ymin_for_origin(
        self, mock_sdata, points_gdf, plot_context, origin, expected_extent
    ):
        """Datashader row 0 is always ymin; the imshow extent honors the origin."""
        plot_context.update_styles(origin=origin)
        render = self._element_render(mock_sdata, plot_context, points_gdf)
        #
        canvas = render._get_canvas()
        extent = render.plot_context.axes_style.bounds_to_extent(render._data_extent)
        #
        assert canvas.y_range == pytest.approx((0.0, 256.0))
        assert extent == pytest.approx(expected_extent)
        #
        render.render()
        image = plot_context.ax.images[0]
        assert image.origin == origin
        assert image.get_extent() == pytest.approx(expected_extent)

    def test_keeps_the_viewport_bbox_when_the_element_extent_is_cached(
        self, mock_sdata, points_gdf, plot_context
    ):
        """The cached element extent stays internal and never becomes the plot bbox."""
        render = self._element_render(mock_sdata, plot_context, points_gdf)
        before = plot_context.context.bbox
        #
        render.render()
        #
        assert render._data_extent == BBox.from_input((0.0, 256.0, 0.0, 256.0))
        assert plot_context.context.bbox == before

    def test_repr_prints_string_before_resolution_and_the_resolved_resolution_after(
        self, mock_sdata, points_gdf, plot_context
    ):
        """The repr's canvas line says "Data Extent" before and the canvas size after."""
        plot_context.context.bbox = (0, 2, 0, 8)
        mock_sdata["test_shapes"] = points_gdf
        render = _datashader_factory(
            mock_sdata,
            plot_context,
            style=DatashaderStyle(column="value"),
            categorical=False,
        )
        assert "canvas_size: 'Data Extent'" in pretty(render)
        render.render()
        width, height = render._canvas_size
        assert f"canvas_size: ({width}, {height})" in pretty(render)
        canvas = render._get_canvas()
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
        self, mock_sdata, plot_context, extra_columns, expected_style
    ):
        """The factory classifies shapes by their standard id columns into typed styles."""
        factory = _factory(mock_sdata, plot_context)
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)], **extra_columns}, geometry="geometry"
        )
        renderer = factory.resolve_renderer("test_shapes", gdf)
        assert isinstance(renderer.style, expected_style)

    def test_defaults_annotation_column_to_lname_when_unset(self, mock_sdata, plot_context):
        """Annotation shapes default their plotting column to lname."""
        factory = _factory(mock_sdata, plot_context, style=ShapeStyle(column=None))
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(0.0, 0.0)], "lname": ["thing"]}, geometry="geometry"
        )
        renderer = factory.resolve_renderer("test_shapes", gdf)
        assert renderer.style.resolved_column == "lname"

    def test_chooses_datashader_backend_when_over_threshold(self, mock_sdata, plot_context):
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
        assert isinstance(renderer, DatashaderRenderer)


class TestShapesRendererFactoryScheme:
    """A ``scheme`` classifies the resolved numeric colour column once, at resolution."""

    @staticmethod
    def _scored_shapes(mock_sdata) -> gpd.GeoDataFrame:
        """Give ``test_shapes`` a numeric ``score`` column with 4 distinct values."""
        shapes = mock_sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        return shapes

    def test_renders_a_classified_numeric_column_with_a_discrete_legend(
        self, mock_sdata, plot_context
    ):
        """A scheme'd numeric column resolves and renders instead of crashing."""
        self._scored_shapes(mock_sdata)
        style = ShapeStyle(column="score", kwargs={"scheme": "quantiles", "k": 2})
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        categories = render.data[render.style.resolved_column].cat.categories
        assert len(categories) == 2
        assert render.style.legend_cls is DiscreteGeomLegend

    @pytest.mark.parametrize(
        "scheme",
        ["quantiles", "QUANTILES", "natural_breaks", "NaturalBreaks"],
    )
    def test_accepts_mapclassifys_normalized_scheme_names(
        self, mock_sdata, plot_context, scheme
    ):
        """Case and underscore variants of a classifier name behave identically."""
        self._scored_shapes(mock_sdata)
        style = ShapeStyle(column="score", kwargs={"scheme": scheme, "k": 2})
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        categories = render.data[render.style.resolved_column].cat.categories
        assert len(categories) == 2

    def test_forwards_classifier_keywords_to_mapclassify(self, mock_sdata, plot_context):
        """Classifier-specific keywords reach mapclassify and shape the classes."""
        shapes = self._scored_shapes(mock_sdata)
        expected = mapclassify.classify(
            shapes["score"].to_numpy(), "percentiles", pct=[50, 100]
        )
        style = ShapeStyle(
            column="score",
            kwargs={"scheme": "percentiles", "classification_kwds": {"pct": [50, 100]}},
        )
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        categories = list(render.data[render.style.resolved_column].cat.categories)
        assert categories == list(expected.bins)
        assert len(categories) == 2  # default percentiles pct would give 6

    def test_shows_class_ranges_in_the_legend_by_default(self, mock_sdata, plot_context):
        """The legend reads each class's numeric range, matching geopandas."""
        shapes = self._scored_shapes(mock_sdata)
        expected = mapclassify.classify(
            shapes["score"].to_numpy(), "quantiles", k=2
        ).get_legend_classes()
        style = ShapeStyle(
            column="score", kwargs={"scheme": "quantiles", "k": 2, "legend": True}
        )
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        labels = [t.get_text() for t in plot_context.ax.get_legend().get_texts()]
        assert labels == expected

    def test_colours_the_lowest_class_first(self, mock_sdata, plot_context):
        """Class 0 (the lowest scores) takes the first colour, class 1 the second."""
        shapes = self._scored_shapes(mock_sdata)
        style = ShapeStyle(
            column="score", cmap=["red", "blue"], kwargs={"scheme": "quantiles", "k": 2}
        )
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        for collection in plot_context.ax.collections:
            collection.update_scalarmappable()
        colors = plot_context.ax.collections[0].get_facecolors()
        #
        lowest = shapes["score"].to_numpy().argmin()
        highest = shapes["score"].to_numpy().argmax()
        assert np.allclose(colors[lowest][:3], to_rgba("red")[:3])
        assert np.allclose(colors[highest][:3], to_rgba("blue")[:3])

    def test_renders_when_class_ranges_format_identically(self, mock_sdata, plot_context):
        """Classes whose ranges round to the same legend text still classify distinctly.

        Categories are coded by the classifier's own bin edges, which
        mapclassify guarantees unique, never by the formatted range text,
        which two close bins can share.
        """
        shapes = mock_sdata["test_shapes"]
        shapes["score"] = [0.0010, 0.0011, 0.0012, 0.0013, 0.0090, 0.0091, 0.0092, 0.0093]
        style = ShapeStyle(column="score", kwargs={"scheme": "quantiles", "k": 4})
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        categories = render.data[render.style.resolved_column].cat.categories
        assert len(categories) == 4

    def test_raises_a_named_error_for_a_non_numeric_column(
        self, mock_sdata, plot_context, caplog
    ):
        """A scheme on a non-numeric column raises, naming the column and the scheme."""
        style = ShapeStyle(column="phenotype", kwargs={"scheme": "quantiles"})
        with (
            caplog.at_level("ERROR", logger="sidus"),
            pytest.raises(SchemeNonNumericColumnError, match="phenotype"),
        ):
            _geometry_renderer(mock_sdata, plot_context, style)
        assert "phenotype" in caplog.text
        assert "quantiles" in caplog.text

    def test_warns_and_still_classifies_when_categorical_is_explicitly_false(
        self, mock_sdata, plot_context, caplog
    ):
        """A contradictory categorical=False surfaces a warning but does not block."""
        self._scored_shapes(mock_sdata)
        style = ShapeStyle(
            column="score",
            categorical=False,
            kwargs={"scheme": "quantiles", "k": 2},
        )
        with (
            caplog.at_level("WARNING", logger="sidus"),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("always")
            render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        assert "scheme" in caplog.text.lower()
        assert render.style.legend_cls is DiscreteGeomLegend
        render.render()
        assert len(render.data[render.style.resolved_column].cat.categories) == 2

    def test_is_inert_when_an_explicit_colour_is_also_set(self, mock_sdata, plot_context):
        """An explicit colour supersedes the column; scheme has nothing to classify."""
        self._scored_shapes(mock_sdata)
        style = ShapeStyle(column="score", color="red", kwargs={"scheme": "quantiles", "k": 2})
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        assert render.style.resolved_column is None

    def test_is_inert_when_no_column_resolves(self, mock_sdata, plot_context):
        """No resolved colour column leaves scheme with nothing to classify."""
        style = ShapeStyle(kwargs={"scheme": "quantiles", "k": 2})
        render = _geometry_renderer(mock_sdata, plot_context, style)
        #
        render.render()
        #
        assert render.style.resolved_column is None

    def test_leaves_the_handlers_frame_and_element_unchanged(self, mock_sdata, plot_context):
        """Classification writes a derived column onto a per-render copy only."""
        shapes = self._scored_shapes(mock_sdata)
        source_columns = set(shapes.columns)
        style = ShapeStyle(column="score", kwargs={"scheme": "quantiles", "k": 2})
        #
        render = _geometry_renderer(mock_sdata, plot_context, style)
        render.render()
        #
        assert set(mock_sdata["test_shapes"].columns) == source_columns
        assert mock_sdata["test_shapes"]["score"].dtype == np.dtype("float64")


def _with_column(sdata, name, series):
    """Replace ``test_points`` with a copy carrying an extra column (dask drops attrs)."""
    points = sdata["test_points"]
    sdata["test_points"] = PointsModel.parse(
        points.assign(**{name: series}),
        transformations=get_transformation(points, get_all=True),
    )


def _points_factory(mock_sdata, plot_context, style=None, **handler_kwargs):
    """Build the points factory and the frame it resolves, computing nothing."""
    points_handler = PointsHandler.from_inputs(
        mock_sdata, points="test_points", **handler_kwargs
    )
    panno = points_handler.get_points_tables()["test_points"]
    factory = PointsRendererFactory(
        points=points_handler, plot_context=plot_context, style=style or PointsStyle()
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
        self, mock_sdata, plot_context, column, expected_style
    ):
        """The style is discrete for string or few-unique columns and continuous otherwise."""
        factory, panno = _points_factory(mock_sdata, plot_context, column=column)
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
    def test_returns_none_when_selected_column_is_all_null(
        self, mock_sdata, plot_context, dtype
    ):
        """No renderer is created when the coloring column has no values."""
        points = mock_sdata["test_points"]
        col = points["genes_anno"].where(points["x"].isnull()).astype(dtype)
        _with_column(mock_sdata, "empty", col)
        #
        factory, panno = _points_factory(mock_sdata, plot_context, column="empty")
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render is None

    def test_returns_none_when_selected_column_is_all_null_with_categories_false(
        self, mock_sdata, plot_context
    ):
        """No renderer is created when the coloring column has no values."""
        points = mock_sdata["test_points"]
        col = points["genes_anno"].where(points["x"].isnull()).astype("float64")
        _with_column(mock_sdata, "empty", col)
        #
        factory, panno = _points_factory(
            mock_sdata, plot_context, column="empty", style=PointsStyle(categorical=False)
        )
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render is None

    def test_returns_none_when_an_all_null_column_still_declares_categories(
        self, mock_sdata, plot_context
    ):
        """Declared categories are not values: the column has nothing to colour by."""
        points = mock_sdata["test_points"]
        col = (
            points["genes_anno"]
            .where(points["x"].isnull())
            .astype(CategoricalDtype(["absent"]))
        )
        _with_column(mock_sdata, "empty", col)
        #
        factory, panno = _points_factory(mock_sdata, plot_context, column="empty")
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render is None


class TestPointsRendererFactoryColourColumn:
    """A colour column costs one eager pass per fact its dtype cannot supply.

    Discrete columns reach datashader carrying known categories, which the
    style, the colormap validator, and the aggregation all read off the dtype.
    """

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            pytest.param(None, 0, id="no-column-computes-nothing"),
            pytest.param("genes", 1, id="known-categorical-checks-nulls"),
            pytest.param("genes_anno", 1, id="string-types-in-one-pass"),
            pytest.param("instance_id", 2, id="numeric-discrete-counts-then-types"),
            pytest.param("x", 2, id="continuous-counts-then-validates-the-cmap"),
        ],
    )
    def test_counts_passes_when_the_column_dtype_varies(
        self, mock_sdata, plot_context, mocker, column, expected
    ):
        """Build passes stay within the budget each dtype allows."""
        factory, panno = _points_factory(mock_sdata, plot_context, column=column)
        spies = (mocker.spy(dask.base, "compute"), mocker.spy(dd, "compute"))

        def compute_calls():
            return sum(spy.call_count for spy in spies)

        #
        factory.resolve_renderer("test_points", panno)
        #
        assert compute_calls() == expected

    def test_skips_the_cardinality_pass_when_discreteness_is_already_settled(
        self, mock_sdata, plot_context, mocker
    ):
        """A settled discreteness answer must not start paying for a cardinality read.

        ``scheme`` no longer settles discreteness for free: the scheme-to-discrete
        coupling was removed at its root by the scheme-classification effort, so a
        scheme'd continuous column now pays the same cardinality pass any other
        continuous column does (points classification itself is a later effort).
        """
        style = PointsStyle(categorical=True)
        factory, panno = _points_factory(mock_sdata, plot_context, style=style, column="x")
        spies = (mocker.spy(dask.base, "compute"), mocker.spy(dd, "compute"))

        def compute_calls():
            return sum(spy.call_count for spy in spies)

        #
        factory.resolve_renderer("test_points", panno)
        #
        assert compute_calls() == 1

    def test_types_an_unknown_categorical_column_in_one_pass(
        self, mock_sdata, plot_context, mocker
    ):
        """Unknown dask categories are read once and become the column's own dtype."""
        points = mock_sdata["test_points"]
        _with_column(mock_sdata, "unknown_cat", points["genes_anno"].astype("category"))
        factory, panno = _points_factory(mock_sdata, plot_context, column="unknown_cat")
        spies = (mocker.spy(dask.base, "compute"), mocker.spy(dd, "compute"))

        def compute_calls():
            return sum(spy.call_count for spy in spies)

        #
        render = factory.resolve_renderer("test_points", panno)
        #
        assert compute_calls() == 1
        assert render.data["unknown_cat"].cat.known

    def test_orders_unknown_categories_by_value_across_partitions(
        self, mock_sdata, plot_context
    ):
        """Categories follow their own values, whatever order the partitions hold.

        Each partition below carries one label, laid out unsorted, so an order
        read from the partitions would come back as ``c, a, b``.
        """
        points = mock_sdata["test_points"].compute()
        parts = [points.loc[index] for index in np.array_split(points.index, 3)]
        split = dd.concat(
            [
                dd.from_pandas(part.assign(label=label), npartitions=1)
                for part, label in zip(parts, "cab", strict=True)
            ]
        )
        mock_sdata["test_points"] = PointsModel.parse(
            split.astype({"label": "category"}),
            feature_key="genes",
            instance_key="instance_id",
        )
        #
        factory, panno = _points_factory(mock_sdata, plot_context, column="label")
        render = factory.resolve_renderer("test_points", panno)
        #
        assert list(render.data["label"].cat.categories) == ["a", "b", "c"]

    @pytest.mark.parametrize("column", ["genes_anno", "instance_id"])
    def test_types_the_rendered_frame_without_retyping_the_handlers_frame(
        self, mock_sdata, plot_context, column
    ):
        """The renderer gets known categories; the handler's frame keeps its dtype."""
        factory, panno = _points_factory(mock_sdata, plot_context, column=column)
        source_dtype = panno[column].dtype
        #
        render = factory.resolve_renderer("test_points", panno)
        #
        assert render.data[column].cat.known
        assert panno[column].dtype == source_dtype


class TestDatashaderRendererPoints:
    """Validate rendering of dask points elements."""

    @pytest.mark.parametrize("column", [None, "genes", "instance_id"])
    def test_renders_image_when_column_varies(self, mock_sdata, plot_context, column):
        """Rendering draws one image spanning the context bbox for any column type."""
        factory, panno = _points_factory(mock_sdata, plot_context, column=column)
        render = factory.resolve_renderer("test_points", panno)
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
        factory, panno = _points_factory(mock_sdata, plot_context, coordinate_system="scaled")
        render = factory.resolve_renderer("test_points", panno)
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
        factory, panno = _points_factory(mock_sdata, plot_context, column="score")
        render = factory.resolve_renderer("test_points", panno)
        #
        data = render.resolve_data_values()
        #
        assert 0 < n_valid < 100
        assert len(data.index) == n_valid
        assert not data["score"].isnull().any().compute()

    def test_renders_when_only_a_later_partition_matches_the_selection(
        self, mock_sdata, plot_context
    ):
        """A multi-partition selection draws the same pixels as a single-partition one."""
        factory, panno = _points_factory(mock_sdata, plot_context, where={"genes": "CD8"})
        render_single = factory.resolve_renderer("test_points", panno)
        render_single.render()
        single_pixels = plot_context.ax.images[0].get_array()
        assert (single_pixels[..., 3] > 0).any()
        #
        points = mock_sdata["test_points"].compute()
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
        mock_sdata["test_points"] = PointsModel.parse(
            split, feature_key="genes", instance_key="instance_id"
        )
        #
        factory, panno = _points_factory(mock_sdata, plot_context, where={"genes": "CD8"})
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
        self, mock_sdata, plot_context, mocker
    ):
        """First render pays a single fused execution and caches both facts."""
        factory, panno = _points_factory(mock_sdata, plot_context)
        render = factory.resolve_renderer("test_points", panno)
        spy = mocker.spy(sp.dd, "compute")
        #
        render.render()
        #
        assert spy.call_count == 1
        assert render.n_points == 100
        assert render._data_extent != BBox()

    def test_reuses_cached_facts_when_render_repeats_and_when_printed(
        self, mock_sdata, plot_context, mocker
    ):
        """A re-render and a post-render repr add no pass and redraw the same pixels."""
        factory, panno = _points_factory(mock_sdata, plot_context)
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
        self, mock_sdata, plot_context
    ):
        """The cached count is the null-dropped frame's, so the repr describes what is drawn."""
        points = mock_sdata["test_points"]
        score = points["x"].where(points["instance_id"] > 0)
        n_valid = int(score.notnull().sum().compute())
        _with_column(mock_sdata, "score", score)
        factory, panno = _points_factory(mock_sdata, plot_context, column="score")
        render = factory.resolve_renderer("test_points", panno)
        #
        render.render()
        #
        assert 0 < n_valid < 100
        assert render.n_points == n_valid
        canvas = render._get_canvas()
        assert f"canvas_size: ({canvas.plot_width}, {canvas.plot_height})" in pretty(render)

    def test_draws_nothing_and_still_prints_when_the_selection_is_empty(
        self, mock_sdata, plot_context
    ):
        """An empty selection caches a zero count, draws nothing, and prints its placeholder."""
        factory, panno = _points_factory(mock_sdata, plot_context, where={"genes": "missing"})
        render = factory.resolve_renderer("test_points", panno)
        #
        render.render()
        #
        assert render.n_points == 0
        assert not plot_context.ax.images
        assert "canvas_size: 'Data Extent'" in pretty(render)

    @staticmethod
    def _collapsed_renderer(mock_sdata, plot_context, collapse):
        """Build a points renderer whose named axes are pinned to one value."""
        points = mock_sdata["test_points"]
        for axis, value in collapse.items():
            _with_column(mock_sdata, axis, points[axis] * 0 + value)
        factory, panno = _points_factory(mock_sdata, plot_context)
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
        self, mock_sdata, plot_context, collapse
    ):
        """A zero-width extent reaches datashader padded, never as a zero-width range."""
        render = self._collapsed_renderer(mock_sdata, plot_context, collapse)
        render.resolve_data_values()
        #
        canvas = render._get_canvas()
        #
        assert canvas.x_range[1] > canvas.x_range[0]
        assert canvas.y_range[1] > canvas.y_range[0]
        # the cached facts still record the element's own, degenerate bounds
        for axis in collapse:
            extent = render._data_extent
            assert getattr(extent, f"{axis}min") == getattr(extent, f"{axis}max")

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_renders_a_selection_collapsed_onto_one_axis(self, mock_sdata, plot_context, axis):
        """A line of points draws instead of raising from a zero-width canvas range."""
        render = self._collapsed_renderer(mock_sdata, plot_context, {axis: 4.0})
        #
        render.render()
        #
        assert len(plot_context.ax.images) == 1
        assert (plot_context.ax.images[0].get_array()[..., 3] > 0).any()
