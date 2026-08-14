"""Unit tests for shapes style classes used in spatial plotting."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

from sidus.plotting._spatial._shapes_styles import (
    CellsPointsGeomStyle,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    PointsGeomStyle,
    ShapeStyle,
    SpatialObjectStyle,
    SpotsGeomStyle,
)
from sidus.shared._constants import plotconst
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.query.dsl import alias, col, query
from sidus.tools.query.dsl import where as dsl_where


class TestSpatialObjectStyle:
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


class TestShapeStyle:
    """Coverage for base shape style behavior."""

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


class TestPointsGeomStyle:
    """Coverage for shared point-like geometry style behavior."""

    def test_should_keep_explicit_markersize_when_provided(self):
        """Explicit marker size should skip radius-based geometry buffering."""
        gdf = gpd.GeoDataFrame(
            {"radius": [2.0], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        style = PointsGeomStyle(data=gdf, markersize=3.0)
        style.set_markersize()
        assert style.markersize == pytest.approx(3.0)
        assert gdf.geometry.iloc[0].geom_type == "Point"

    def test_should_buffer_geometry_when_radius_column_present(self):
        """Radius column should buffer geometry by the scaled radius."""
        gdf = gpd.GeoDataFrame(
            {"radius": [2.0], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        style = PointsGeomStyle(data=gdf, markerscaling=1.5)
        style.set_markersize()
        assert style.markersize is None
        assert gdf.geometry.iloc[0].geom_type == "Polygon"
        assert gdf.geometry.iloc[0].area > 0

    def test_should_leave_marker_size_unset_when_radius_column_missing(self):
        """Point style should not invent fallback sizes without radius data."""
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, geometry="geometry")
        style = PointsGeomStyle(data=gdf)
        style.set_markersize()
        assert style.markersize is None
        assert gdf.geometry.iloc[0].geom_type == "Point"


class TestCellsPointsGeomStyle:
    """Coverage for marker-size resolution behavior."""

    def test_should_keep_explicit_markersize_when_provided(self):
        """Explicit markersize should be preserved by marker-size resolver."""
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, geometry="geometry")
        style = CellsPointsGeomStyle(data=gdf, markersize=3.0)
        style.set_markersize()
        assert style.markersize == pytest.approx(3.0)

    def test_should_leave_small_non_point_geometries_unchanged(self):
        """Small cell collections should stay as original geometries."""
        gdf = gpd.GeoDataFrame(
            {"geometry": [_unit_square(float(i)) for i in range(2)]},
            geometry="geometry",
        )
        style = CellsPointsGeomStyle(data=gdf)
        style.set_markersize()
        assert style.markersize is None
        assert list(style.data.geometry.geom_type) == ["Polygon", "Polygon"]

    def test_should_convert_large_non_point_geometries_to_points(self):
        """Large cell collections should plot centroid points."""
        gdf = _large_cell_polygons()
        style = CellsPointsGeomStyle(data=gdf)
        style.set_markersize()
        assert all(style.data.geometry.geom_type == "Point")
        assert 0.5 <= style.markersize <= 10.0

    def test_should_convert_large_non_point_geometries_with_explicit_size(self):
        """Large cell collections should convert even with explicit size."""
        gdf = _large_cell_polygons()
        style = CellsPointsGeomStyle(data=gdf, markersize=3.0)
        style.set_markersize()
        assert all(style.data.geometry.geom_type == "Point")
        assert style.markersize == pytest.approx(3.0)

    def test_should_compute_markersize_from_radius_column(self):
        """Radius column should drive marker-size scaling when present."""
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(6000)]},
            geometry="geometry",
        )
        gdf["radius"] = 2.0
        style = CellsPointsGeomStyle(data=gdf, markerscaling=1.5)
        style.set_markersize()
        assert list(style.markersize) == [3.0] * len(gdf.index)

    def test_should_compute_markersize_without_radius_column(self):
        """Fallback marker size should cover bounded cases."""
        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(6000)]},
            geometry="geometry",
        )
        style = CellsPointsGeomStyle(data=gdf, markerscaling=1.0)
        style.set_markersize()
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
        """Spot marker-size resolver should buffer geometry by scaled radius."""
        gdf = gpd.GeoDataFrame(
            {"radius": [1.0], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        original_area = gdf.geometry.iloc[0].area
        style = SpotsGeomStyle(data=gdf, markerscaling=2.0)
        style.set_markersize()
        assert gdf.geometry.iloc[0].area > original_area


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


def _large_cell_polygons() -> gpd.GeoDataFrame:
    """Create enough polygon cells to exceed the cell-as-points threshold."""
    n_cells = plotconst.SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD + 1
    return gpd.GeoDataFrame(
        {"geometry": [_unit_square(float(i)) for i in range(n_cells)]},
        geometry="geometry",
    )


class _DummyData:
    """Minimal table-like object used for agg selection tests."""

    def __init__(self, columns: set[str] | None = None):
        self._columns = columns or set()

    def __contains__(self, key: str) -> bool:
        return key in self._columns

    def get(self, key: str):
        """Simulate retrieval of precomputed agg metadata."""
        if key != "agg":
            raise KeyError(key)
        return "precomputed-agg"


class TestDatashaderStyleAgg:
    """Continuous aggregation behavior."""

    def test_use_count_when_agg_none_and_no_column(self):
        """Default to count aggregation when no column is provided."""
        style = DatashaderStyle(agg=None, column=None)
        agg = style.get_agg_func(_DummyData())
        assert "count" in repr(agg).lower()

    def test_use_mean_when_agg_none_and_column(self):
        """Default to mean aggregation when a column is provided."""
        style = DatashaderStyle(agg=None, column="value")
        agg = style.get_agg_func(_DummyData())
        assert "mean" in repr(agg).lower()

    @pytest.mark.parametrize("agg_name", ["mean", "sum"])
    def test_require_column_for_numeric_agg(self, agg_name):
        """Raise when numeric agg is requested without an input column."""
        style = DatashaderStyle(agg=agg_name, column=None)
        with pytest.raises(ValueError, match="requires a column"):
            style.get_agg_func(_DummyData())

    def test_support_count_with_or_without_column(self):
        """Allow explicit count agg regardless of column presence."""
        style = DatashaderStyle(agg="count", column=None)
        assert "count" in repr(style.get_agg_func(_DummyData())).lower()
        style = DatashaderStyle(agg="count", column="value")
        assert "count" in repr(style.get_agg_func(_DummyData())).lower()

    def test_reject_invalid_agg_method(self):
        """Validate agg method names against supported continuous options."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DatashaderStyle(agg="median")

    def test_convert_fractional_alpha_to_255_space(self):
        """Fractional alpha values should convert to 0-255 opacity."""
        style = DatashaderStyle(alpha=0.5)
        assert style.alpha == 127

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
