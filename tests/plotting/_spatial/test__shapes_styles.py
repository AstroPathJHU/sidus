"""Unit tests for shapes style classes used in spatial plotting."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

from sidus.plotting._spatial._shapes_styles import (
    AnnoGeomsStyle,
    CellsPointsGeomStyle,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    PointsGeomStyle,
    ShapeStyle,
    SpatialObjectStyle,
    SpotsGeomStyle,
)
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.query.dsl import alias, col, query
from sidus.tools.query.dsl import where as dsl_where


class TestSpatialObjectShapesBaseStyle:
    """Coverage for plot title generation and deprecated shape options."""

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

    def test_set_backend_and_log_when_using_deprecated_backend_flags(self, caplog):
        """Deprecated as_datashader/as_geopandas flags should set backend."""
        with caplog.at_level("WARNING", logger="sidus"):
            style = ShapeStyle(as_datashader=True)
        assert style.backend == "datashader"
        assert "deprecated" in caplog.text.lower()


class TestGeomStyle:
    """Coverage for base geometry plotting style behavior."""

    def test_should_merge_legend_kwargs_and_fill_edge_defaults(self):
        """Legend kwargs and edge defaults should be normalized on init."""
        style = GeomStyle(lw=2.0, edgealpha=None, legend_kwargs={"loc": "best"})
        assert style.lw == pytest.approx(2.0)
        assert style.edgealpha == pytest.approx(style.alpha)
        assert style.legend_kwds["loc"] == "best"

    def test_should_include_expected_geometry_kwargs_in_to_kwargs(self):
        """Geometry style kwargs should include geopandas plotting keys."""
        style = GeomStyle(alpha=0.5, lw=1.2, scheme="quantiles")
        kwargs = style.to_kwargs()
        assert kwargs["alpha"] == pytest.approx(0.5)
        assert kwargs["lw"] == pytest.approx(1.2)
        assert kwargs["scheme"] == "quantiles"

    def test_forwards_legend_flag_in_to_kwargs(self):
        """to_kwargs should forward the legend flag so geopandas can draw it."""
        style = GeomStyle(legend=True)
        assert style.to_kwargs()["legend"] is True

    def test_passes_unknown_legend_kwargs_through_without_raising(self):
        """Unknown legend_kwargs keys should flow through legend_kwds."""
        style = GeomStyle(legend=True, legend_kwargs={"title": "x"})
        assert style.legend_kwds["title"] == "x"
        assert "data" not in style.legend_kwds
        assert "kwargs" not in style.legend_kwds
        assert "legend" not in style.legend_kwds

    def test_lets_explicit_legend_kwds_override_legend_cls_defaults(self):
        """Explicit legend_kwds should win over legend_cls-derived defaults."""
        style = GeomStyle(legend=True, legend_kwargs={}, legend_kwds={"fraction": 0.9})
        assert style.legend_kwds["fraction"] == pytest.approx(0.9)


class TestPointsGeomStyle:
    """Coverage for shared point-like geometry style behavior."""

    def test_should_keep_explicit_markersize_when_provided(self):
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

    def test_should_buffer_geometry_when_radius_column_present(self):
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

    def test_should_leave_marker_size_unset_when_radius_column_missing(self):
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

    def test_should_keep_explicit_markersize_when_provided(self):
        """Explicit markersize should be preserved by marker-size resolver."""
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, geometry="geometry")
        style = CellsPointsGeomStyle(markersize=3.0)
        out = style.resolve_geometries(gdf)
        assert out is gdf
        assert style.markersize == pytest.approx(3.0)

    def test_should_leave_small_non_point_geometries_unchanged(self, polygon_small):
        """Small cell collections should stay as original geometries."""
        style = CellsPointsGeomStyle()
        out = style.resolve_geometries(polygon_small)
        assert out is polygon_small
        assert style.markersize is None
        assert list(polygon_small.geometry.geom_type) == ["Polygon"] * len(polygon_small.index)

    def test_should_convert_large_non_point_geometries_to_points(self, polygon_xlarge):
        """Large cell collections should plot centroid points from a returned copy."""
        style = CellsPointsGeomStyle()
        out = style.resolve_geometries(polygon_xlarge)
        assert all(out.geometry.geom_type == "Point")
        assert all(polygon_xlarge.geometry.geom_type == "Polygon")
        assert 0.5 <= style.markersize <= 10.0

    def test_should_convert_large_non_point_geometries_with_explicit_size(
        self, polygon_xlarge
    ):
        """Large cell collections should convert even with explicit size."""
        style = CellsPointsGeomStyle(markersize=3.0)
        out = style.resolve_geometries(polygon_xlarge)
        assert all(out.geometry.geom_type == "Point")
        assert all(polygon_xlarge.geometry.geom_type == "Polygon")
        assert style.markersize == pytest.approx(3.0)

    def test_should_compute_markersize_from_radius_column(self):
        """Radius column should drive marker-size scaling when present."""
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(6000)]},
            geometry="geometry",
        )
        gdf["radius"] = 2.0
        style = CellsPointsGeomStyle(markerscaling=1.5)
        out = style.resolve_geometries(gdf)
        assert out is gdf
        assert list(style.markersize) == [3.0] * len(gdf.index)

    def test_should_compute_markersize_without_radius_column(self):
        """Fallback marker size should cover bounded cases."""
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(6000)]},
            geometry="geometry",
        )
        style = CellsPointsGeomStyle(markerscaling=1.0)
        out = style.resolve_geometries(gdf)
        assert out is gdf
        assert 0.5 <= style.markersize <= 10.0


class TestSpotsGeomStyle:
    """Coverage for spot-specific geometry behavior."""

    def test_should_use_point_geom_style_defaults(self):
        """Spot style should inherit shared point geometry behavior."""
        style = SpotsGeomStyle()
        assert isinstance(style, PointsGeomStyle)
        assert style.edgecolor == "none"
        assert style.markerscaling == pytest.approx(1.25)

    def test_should_buffer_geometry_when_radius_column_present(self):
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


class TestAnnoGeomsStyle:
    """Coverage for annotation-specific geometry style defaults."""

    def test_is_geom_style_with_annotation_defaults(self):
        """Annotation style should be a GeomStyle with annotation-tuned defaults."""
        style = AnnoGeomsStyle()
        assert isinstance(style, GeomStyle)
        assert style.alpha == pytest.approx(0.15)
        assert style.lw == pytest.approx(1.25)


def _unit_square(offset: float = 0.0) -> Polygon:
    """Create a simple polygon cell translated by an offset."""
    return Polygon(
        [
            (offset, offset),
            (offset + 1.0, offset),
            (offset + 1.0, offset + 1.0),
            (offset, offset + 1.0),
        ]
    )


class TestDatashaderStyleAgg:
    """Continuous aggregation behavior."""

    def test_use_count_when_agg_none_and_no_column(self, polygon_xlarge):
        """Default to count aggregation when no column is provided."""
        style = DatashaderStyle(agg=None, column=None)
        agg = style.get_agg_func(polygon_xlarge)
        assert "count" in repr(agg).lower()

    def test_use_mean_when_agg_none_and_column(self, polygon_xlarge):
        """Default to mean aggregation when a column is provided."""
        style = DatashaderStyle(agg=None, column="value")
        agg = style.get_agg_func(polygon_xlarge)
        assert "mean" in repr(agg).lower()

    @pytest.mark.parametrize("agg_name", ["mean", "sum"])
    def test_require_column_for_numeric_agg(self, agg_name, polygon_xlarge):
        """Raise when numeric agg is requested without an input column."""
        style = DatashaderStyle(agg=agg_name, column=None)
        with pytest.raises(ValueError, match="requires a column"):
            style.get_agg_func(polygon_xlarge)

    def test_support_count_with_or_without_column(self, polygon_xlarge):
        """Allow explicit count agg regardless of column presence."""
        style = DatashaderStyle(agg="count", column=None)
        assert "count" in repr(style.get_agg_func(polygon_xlarge)).lower()
        style = DatashaderStyle(agg="count", column="value")
        assert "count" in repr(style.get_agg_func(polygon_xlarge)).lower()

    def test_reject_invalid_agg_method(self):
        """Validate agg method names against supported continuous options."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DatashaderStyle(agg="median")

    @pytest.mark.parametrize(
        ("alpha", "expected"),
        [
            pytest.param(1.0, 255, id="fractional-max-converts-to-255"),
            pytest.param(0.5, 127, id="fractional-half-converts-to-127"),
            pytest.param(200, 200, id="int-value-passes-through-unconverted"),
        ],
    )
    def test_convert_fractional_alpha_to_255_space(self, alpha, expected):
        """Fractional alpha values should convert to 0-255 opacity; ints pass through."""
        style = DatashaderStyle(alpha=alpha)
        assert style.alpha == expected

    def test_reject_non_string_non_callable_agg_type(self):
        """Non-string/non-callable agg values should raise a type error."""
        with pytest.raises(TypeError, match="must be a string or a callable"):
            DatashaderStyle(agg=123)

    def test_coerce_spread_and_dynspread_from_numeric_or_mapping(self):
        """Spread/dynspread inputs should normalize to style objects."""
        style = DatashaderStyle(spread=2, dynspread={"threshold": 0.2, "max_px": 4})
        assert style.spread.px == 2
        assert style.dynspread.threshold == pytest.approx(0.2)
        assert style.dynspread.max_px == 4

    def test_reject_invalid_spread_input_type(self):
        """Invalid spread input types should raise a validation error."""
        with pytest.raises(ValueError, match=r"'spread' must be an.*"):
            DatashaderStyle(spread="bad")


class TestDiscreteDatashaderStyleAgg:
    """Discrete aggregation behavior."""

    def test_only_allow_count_string(self):
        """Reject unsupported string agg names for discrete aggregation."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DiscreteDatashaderStyle(agg="mean")

    def test_convert_column_to_category_and_return_by_count(self):
        """Coerce non-categorical columns then aggregate with by/count."""
        style = DiscreteDatashaderStyle(column="label")
        data = pd.DataFrame({"label": ["a", "b", "a"]})
        agg = style.get_agg_func(data)
        assert "by" in repr(agg).lower()
        assert "count" in repr(agg).lower()

    def test_support_callable_agg(self):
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

    def test_raise_when_callable_returns_none(self):
        """Discrete callable agg must return a valid datashader reduction."""

        def _callable(_):
            return None

        style = DiscreteDatashaderStyle(agg=_callable, column="label")
        data = pd.DataFrame({"label": ["a", "b"]})
        with pytest.raises(ValueError, match="must return a datashader reduction"):
            style.get_agg_func(data)
