"""Unit tests for shapes style classes used in spatial plotting."""

from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from sidus.plotting._spatial._shapes_styles import (
    CellsPointsGeomStyle,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    ShapeStyle,
    SpatialObjectStyle,
    SpotsGeomStyle,
)
from sidus.tools.elements._elements import TargetConfig

# pylint: disable=protected-access


class TestSpatialObjectStyle:
    """Coverage for plot title generation and deprecated shape options."""

    def test_build_plot_title_with_column_and_groups(self):
        """Plot titles should include element label, color key, and filters."""
        style = SpatialObjectStyle()
        element = SimpleNamespace(
            element_id="sampleid_test_shapes",
            column={
                "phenotype": TargetConfig.from_inputs("phenotype", "T-cell")
            },
            groups={
                "region": TargetConfig.from_inputs(
                    "region", ["tumor", "stroma"]
                )
            },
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


class TestShapeStyle:
    """Coverage for base shape style behavior."""

    def test_set_backend_and_log_when_using_deprecated_backend_flags(
        self, caplog
    ):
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
        assert style.edgelw == pytest.approx(2.0)
        assert style.edgealpha == pytest.approx(style.alpha)
        assert style.legend_kwds["loc"] == "best"

    def test_should_include_expected_geometry_kwargs_in_to_kwargs(self):
        """Geometry style kwargs should include geopandas plotting keys."""
        style = GeomStyle(alpha=0.5, lw=1.2, scheme="quantiles")
        kwargs = style.to_kwargs()
        assert kwargs["alpha"] == pytest.approx(0.5)
        assert kwargs["lw"] == pytest.approx(1.2)
        assert kwargs["scheme"] == "quantiles"


class TestCellsPointsGeomStyle:
    """Coverage for marker-size resolution behavior."""

    def test_should_keep_explicit_markersize_when_provided(self):
        """Explicit markersize should be preserved by marker-size resolver."""
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, geometry="geometry")
        style = CellsPointsGeomStyle(markersize=3.0)
        style.set_markersize(gdf)
        assert style.markersize == pytest.approx(3.0)

    def test_should_compute_markersize_from_radius_column(self):
        """Radius column should drive marker-size scaling when present."""
        gdf = gpd.GeoDataFrame(
            {
                "radius": [2.0, 4.0],
                "geometry": [Point(0, 0), Point(1, 1)],
            },
            geometry="geometry",
        )
        style = CellsPointsGeomStyle(markerscaling=1.5)
        style.set_markersize(gdf)
        assert list(style.markersize) == [3.0, 6.0]

    def test_should_handle_empty_and_non_empty_without_radius(self):
        """Fallback marker size should cover empty and bounded cases."""
        empty = gpd.GeoDataFrame({"geometry": []}, geometry="geometry")
        style_empty = CellsPointsGeomStyle()
        style_empty.set_markersize(empty)
        assert style_empty.markersize == pytest.approx(1.0)

        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(1000)]},
            geometry="geometry",
        )
        style = CellsPointsGeomStyle(markerscaling=1.0)
        style.set_markersize(gdf)
        assert 0.5 <= style.markersize <= 10.0


class TestSpotsGeomStyle:
    """Coverage for spot-specific geometry behavior."""

    def test_should_buffer_geometry_when_radius_column_present(self):
        """Spot marker-size resolver should buffer geometry by scaled radius."""
        gdf = gpd.GeoDataFrame(
            {"radius": [1.0], "geometry": [Point(0.0, 0.0)]},
            geometry="geometry",
        )
        original_area = gdf.geometry.iloc[0].area
        style = SpotsGeomStyle(markerscaling=2.0)
        style.set_markersize(gdf)
        assert gdf.geometry.iloc[0].area > original_area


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
        style = DatashaderStyle(
            spread=2, dynspread={"threshold": 0.2, "max_px": 4}
        )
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
        with pytest.raises(
            ValueError, match="must return a datashader reduction"
        ):
            style.get_agg_func(data)
