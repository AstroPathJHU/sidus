"""Unit tests for shapes style classes used in spatial plotting.

Each style class is covered at its own construction/normalization seam;
how the renderer factory picks between the classes is covered in
``test__shapes_render.py``. Test classes follow the source order of
``_shapes_styles.py``.
"""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from sidus.logging.exceptions import AlphaRangeError
from sidus.plotting._spatial._shapes_styles import (
    AnnoGeomsStyle,
    CellsPointsGeomStyle,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    PointsGeomStyle,
    PointsStyle,
    ShapeStyle,
    SpatialObjectStyle,
    SpotsGeomStyle,
)
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.query.dsl import alias, col, query
from sidus.tools.query.dsl import where as dsl_where


class TestSpatialObjectStyle:
    """Coverage for plot title generation."""

    def test_build_plot_title_with_column_and_groups(self):
        """Plot titles should include element label, color key, and filters."""
        style = SpatialObjectStyle()
        element = ShapesElement(
            element_id="sampleid_test_shapes",
            query=query(
                column={"phenotype": "T-cell"},
                where={"region": ["tumor", "stroma"]},
            ),
        )
        title = style.plot_title([element])
        assert "Sampleid Test Shapes" in str(title)
        assert "color by" in str(title)
        assert "filtered on" in str(title)

    def test_use_sample_fallback_when_no_elements(self):
        """When no elements are present, sample IDs should define the title."""
        style = SpatialObjectStyle()
        title = style.plot_title([], samples=["pt15"])
        assert "Sample ID" in str(title)

    def test_aliased_filter_column_renders_its_label_once(self):
        """An aliased where-column names the filter once, not doubled with its field."""
        style = SpatialObjectStyle()
        element = ShapesElement(
            element_id="sampleid_test_shapes",
            query=query(where=dsl_where(field=alias(col("region"), "Region"), value="tumor")),
        )
        title = style.plot_title([element])
        assert title.count("Region") == 1


class TestSpatialObjectStyleScheme:
    """``scheme`` and its classification options live on the shared style base."""

    def test_defaults_scheme_options_to_unset(self):
        """No default class count or classifier keywords; mapclassify picks its own."""
        style = SpatialObjectStyle()
        assert style.scheme is None
        assert style.k is None
        assert not style.classification_kwds

    @pytest.mark.parametrize("style_cls", [ShapeStyle, PointsStyle])
    def test_shapes_and_points_styles_both_declare_scheme_options(self, style_cls):
        """Both shapes and points styles inherit the promoted scheme options."""
        style = style_cls(scheme="quantiles", k=4, classification_kwds={"pct": [50, 100]})
        assert style.scheme == "quantiles"
        assert style.k == 4
        assert style.classification_kwds == {"pct": [50, 100]}


class TestShapeStyle:
    """Coverage for deprecated shape backend options."""

    def test_sets_backend_and_logs_when_deprecated_backend_flag_is_used(self, caplog):
        """Deprecated as_datashader/as_geopandas flags should set backend."""
        with caplog.at_level("WARNING", logger="sidus"):
            style = ShapeStyle(as_datashader=True)
        assert style.backend == "datashader"
        assert "deprecated" in caplog.text.lower()


class TestGeomStyle:
    """Coverage for base geometry plotting style behavior."""

    def test_merges_legend_kwargs_and_fills_edge_defaults(self):
        """Legend kwargs and edge defaults should be normalized on init."""
        style = GeomStyle(lw=2.0, edgealpha=None, legend_kwargs={"loc": "best"})
        assert style.lw == pytest.approx(2.0)
        assert style.edgealpha == pytest.approx(style.alpha)
        assert style.legend_kwds["loc"] == "best"

    def test_includes_geometry_kwargs_in_to_kwargs(self):
        """Geometry style kwargs should include geopandas plotting keys."""
        style = GeomStyle(alpha=0.5, lw=1.2)
        kwargs = style.to_kwargs()
        assert kwargs["alpha"] == pytest.approx(0.5)
        assert kwargs["lw"] == pytest.approx(1.2)

    def test_excludes_scheme_from_the_geopandas_kwargs(self):
        """Sidus classifies scheme'd columns itself; geopandas must not reclassify them."""
        style = GeomStyle(scheme="quantiles", k=4)
        assert "scheme" not in style.to_kwargs()

    def test_forwards_legend_flag_and_filters_legend_kwds(self):
        """to_kwargs forwards the legend flag; unknown legend_kwargs keys flow through."""
        style = GeomStyle(legend=True, legend_kwargs={"title": "x"})
        assert style.to_kwargs()["legend"] is True
        assert style.legend_kwds["title"] == "x"
        assert not {"data", "kwargs", "legend"} & style.legend_kwds.keys()

    def test_lets_explicit_legend_kwds_override_legend_cls_defaults(self):
        """Explicit legend_kwds should win over legend_cls-derived defaults."""
        style = GeomStyle(legend=True, legend_kwargs={}, legend_kwds={"fraction": 0.9})
        assert style.legend_kwds["fraction"] == pytest.approx(0.9)


class TestAnnoGeomsStyle:
    """Coverage for annotation-specific geometry style defaults."""

    def test_is_geom_style_with_annotation_defaults(self):
        """Annotation style should be a GeomStyle with annotation-tuned defaults."""
        style = AnnoGeomsStyle()
        assert isinstance(style, GeomStyle)
        assert style.alpha == pytest.approx(0.15)
        assert style.lw == pytest.approx(1.25)


class TestPointsGeomStyle:
    """Coverage for shared point-like geometry style behavior."""

    def test_keeps_explicit_markersize_when_provided(self):
        """Explicit marker size should return the frame unchanged."""
        gdf = gpd.GeoDataFrame(
            {"radius": [2.0], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        style = PointsGeomStyle(markersize=3.0)
        out = style.resolve_geometries(gdf)
        assert out is gdf
        assert style.markersize == pytest.approx(3.0)
        assert gdf.geometry.iloc[0].geom_type == "Point"

    def test_buffers_a_copy_when_radius_column_present(self):
        """Radius column should buffer the returned copy, leaving the input intact."""
        gdf = gpd.GeoDataFrame(
            {"radius": [2.0], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        style = PointsGeomStyle(markerscaling=1.5)
        out = style.resolve_geometries(gdf)
        assert style.markersize is None
        assert out.geometry.iloc[0].geom_type == "Polygon"
        assert out.geometry.iloc[0].area > 0
        assert gdf.geometry.iloc[0].geom_type == "Point"

    def test_leaves_markersize_unset_when_radius_column_missing(self):
        """Point style should not invent fallback sizes without radius data."""
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, geometry="geometry")
        style = PointsGeomStyle()
        out = style.resolve_geometries(gdf)
        assert out is gdf
        assert style.markersize is None
        assert gdf.geometry.iloc[0].geom_type == "Point"

    def test_skips_buffering_when_data_is_empty(self):
        """An empty frame (e.g. all-NaN id column dropped upstream) must not raise."""
        gdf = gpd.GeoDataFrame({"radius": [], "geometry": []}, geometry="geometry")
        style = PointsGeomStyle()
        out = style.resolve_geometries(gdf)
        assert style.markersize is None
        assert out.empty


class TestCellsPointsGeomStyle:
    """Coverage for marker-size resolution behavior."""

    @pytest.fixture
    def points_6000(self) -> gpd.GeoDataFrame:
        """6000 point geometries, well above the cells-as-points threshold."""
        return gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(6000)]},
            geometry="geometry",
        )

    def test_keeps_explicit_markersize_when_provided(self):
        """Explicit markersize should be preserved by marker-size resolver."""
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, geometry="geometry")
        style = CellsPointsGeomStyle(markersize=3.0)
        out = style.resolve_geometries(gdf)
        assert out is gdf
        assert style.markersize == pytest.approx(3.0)

    def test_leaves_small_non_point_geometries_unchanged(self, cell_shapes):
        """Small cell collections should stay as original geometries."""
        style = CellsPointsGeomStyle()
        out = style.resolve_geometries(cell_shapes)
        assert out is cell_shapes
        assert style.markersize is None
        assert list(cell_shapes.geometry.geom_type) == ["Polygon"] * len(cell_shapes.index)

    def test_converts_large_non_point_geometries_to_points(self, cell_shapes_10000):
        """Large cell collections should plot centroid points from a returned copy."""
        style = CellsPointsGeomStyle()
        out = style.resolve_geometries(cell_shapes_10000)
        assert all(out.geometry.geom_type == "Point")
        assert all(cell_shapes_10000.geometry.geom_type == "Polygon")
        assert 0.5 <= style.markersize <= 10.0

    def test_converts_large_geometries_even_with_explicit_markersize(self, cell_shapes_10000):
        """Large cell collections should convert even with explicit size."""
        style = CellsPointsGeomStyle(markersize=3.0)
        out = style.resolve_geometries(cell_shapes_10000)
        assert all(out.geometry.geom_type == "Point")
        assert all(cell_shapes_10000.geometry.geom_type == "Polygon")
        assert style.markersize == pytest.approx(3.0)

    def test_computes_markersize_from_radius_column(self, points_6000):
        """Radius column should drive marker-size scaling when present."""
        points_6000["radius"] = 2.0
        style = CellsPointsGeomStyle(markerscaling=1.5)
        out = style.resolve_geometries(points_6000)
        assert out is points_6000
        assert list(style.markersize) == [3.0] * len(points_6000.index)

    def test_computes_bounded_markersize_without_radius_column(self, points_6000):
        """Fallback marker size should cover bounded cases."""
        style = CellsPointsGeomStyle(markerscaling=1.0)
        out = style.resolve_geometries(points_6000)
        assert out is points_6000
        assert 0.5 <= style.markersize <= 10.0


class TestSpotsGeomStyle:
    """Coverage for spot-specific geometry behavior."""

    def test_inherits_point_geom_style_with_spot_defaults(self):
        """Spot style should inherit shared point geometry behavior."""
        style = SpotsGeomStyle()
        assert isinstance(style, PointsGeomStyle)
        assert style.edgecolor == "none"
        assert style.markerscaling == pytest.approx(1.25)

    def test_buffers_by_scaled_radius_when_radius_column_present(self):
        """Spot marker-size resolver should buffer the returned copy by scaled radius."""
        gdf = gpd.GeoDataFrame(
            {"radius": [1.0], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        original_area = gdf.geometry.iloc[0].area
        style = SpotsGeomStyle(markerscaling=2.0)
        out = style.resolve_geometries(gdf)
        assert out.geometry.iloc[0].area > original_area
        assert gdf.geometry.iloc[0].area == pytest.approx(original_area)


class TestDatashaderStyleAgg:
    """Continuous aggregation behavior."""

    @pytest.mark.parametrize(
        ("agg", "column", "expected"),
        [
            pytest.param(None, None, "count", id="default-without-column-counts"),
            pytest.param(None, "value", "mean", id="default-with-column-averages"),
            pytest.param("count", None, "count", id="explicit-count-without-column"),
            pytest.param("count", "value", "count", id="explicit-count-with-column"),
        ],
    )
    def test_agg_func_follows_agg_and_column_presence(self, agg, column, expected):
        """No agg counts without a column and averages with one; count allows either."""
        style = DatashaderStyle(agg=agg, column=column)
        data = pd.DataFrame({"value": [1.0, 2.0]})
        assert expected in repr(style.get_agg_func(data)).lower()

    @pytest.mark.parametrize("agg_name", ["mean", "sum"])
    def test_raises_when_numeric_agg_has_no_column(self, agg_name):
        """Raise when numeric agg is requested without an input column."""
        style = DatashaderStyle(agg=agg_name, column=None)
        with pytest.raises(ValueError, match="requires a column"):
            style.get_agg_func(pd.DataFrame({"value": [1.0, 2.0]}))

    def test_rejects_invalid_agg_method_at_construction(self):
        """Validate agg method names against supported continuous options."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DatashaderStyle(agg="median")

    def test_rejects_non_string_non_callable_agg(self):
        """Non-string/non-callable agg values should raise a type error."""
        with pytest.raises(TypeError, match="must be a string or a callable"):
            DatashaderStyle(agg=123)

    def test_coerce_spread_and_dynspread_from_numeric_or_mapping(self):
        """Spread/dynspread inputs should normalize to style objects."""
        style = DatashaderStyle(spread=2, dynspread={"threshold": 0.2, "max_px": 4})
        assert style.spread.px == 2
        assert style.dynspread.threshold == pytest.approx(0.2)
        assert style.dynspread.max_px == 4

    def test_rejects_invalid_spread_input_type(self):
        """Invalid spread input types should raise a validation error."""
        with pytest.raises(ValueError, match=r"'spread' must be an.*"):
            DatashaderStyle(spread="bad")


@pytest.mark.parametrize("style_cls", [DatashaderStyle, DiscreteDatashaderStyle])
class TestDatashaderStyleOpacity:
    """Both opacity knobs read their unit from the value, never the Python type."""

    @pytest.mark.parametrize("name", ["alpha", "min_alpha"])
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(1, 255, id="int-one-is-opaque"),
            pytest.param(1.0, 255, id="float-one-is-opaque"),
            pytest.param(0.5, 127, id="fraction-scales-onto-255"),
            pytest.param(0, 0, id="zero-is-transparent"),
            pytest.param(200, 200, id="datashader-value-passes-through"),
            pytest.param(200.6, 200, id="datashader-float-casts-to-int"),
        ],
    )
    def test_resolves_opacity_into_datashader_units(self, style_cls, name, value, expected):
        """Values up to 1 are opacity fractions; higher values are datashader units."""
        style = style_cls(**{name: value})
        assert getattr(style, name) == expected

    @pytest.mark.parametrize("name", ["alpha", "min_alpha"])
    @pytest.mark.parametrize("value", [-5, -0.5, 256, 300.0])
    def test_rejects_opacity_outside_the_supported_range(self, style_cls, name, value, caplog):
        """Out-of-domain opacity raises at construction instead of being clamped."""
        with (
            caplog.at_level("ERROR", logger="sidus"),
            pytest.raises(AlphaRangeError, match=name),
        ):
            style_cls(**{name: value})
        assert name in caplog.text

    def test_keeps_default_opacity_in_datashader_units(self, style_cls):
        """Style defaults are datashader units already and resolve to themselves."""
        style = style_cls()
        assert style.alpha == 255
        assert style.min_alpha == (125 if style_cls is DiscreteDatashaderStyle else 40)


class TestDiscreteDatashaderStyleAgg:
    """Discrete aggregation behavior."""

    def test_rejects_non_count_string_agg(self):
        """Reject unsupported string agg names for discrete aggregation."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DiscreteDatashaderStyle(agg="mean")

    def test_converts_column_to_category_and_aggregates_by_count(self):
        """Coerce non-categorical columns then aggregate with by/count."""
        style = DiscreteDatashaderStyle(column="label")
        data = pd.DataFrame({"label": ["a", "b", "a"]})
        agg = style.get_agg_func(data)
        assert str(data["label"].dtype) == "category"
        assert "by" in repr(agg).lower()
        assert "count" in repr(agg).lower()

    def test_uses_callable_agg_with_the_resolved_column(self):
        """Allow a callable to supply a custom discrete reduction."""
        calls = []

        def _callable(column):
            calls.append(column)
            return "custom-agg"

        style = DiscreteDatashaderStyle(agg=_callable, column="label")
        data = pd.DataFrame({"label": ["a", "b", "a"]})
        out = style.get_agg_func(data)
        assert calls == ["label"]
        assert out == "custom-agg"

    def test_raises_when_callable_agg_returns_none(self):
        """Discrete callable agg must return a valid datashader reduction."""

        def _callable(_):
            return None

        style = DiscreteDatashaderStyle(agg=_callable, column="label")
        data = pd.DataFrame({"label": ["a", "b"]})
        with pytest.raises(ValueError, match="must return a datashader reduction"):
            style.get_agg_func(data)
