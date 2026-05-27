"""Unit tests for geometry style classes used in spatial plotting."""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from sidus.plotting._spatial._geoms import (
    CellsPointsGeomStyle,
    GeomStyle,
    SpotsGeomStyle,
)

# pylint: disable=protected-access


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
        style._set_markersize(gdf)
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
        style._set_markersize(gdf)
        assert list(style.markersize) == [3.0, 6.0]

    def test_should_handle_empty_and_non_empty_without_radius(self):
        """Fallback marker size should cover empty and bounded cases."""
        empty = gpd.GeoDataFrame({"geometry": []}, geometry="geometry")
        style_empty = CellsPointsGeomStyle()
        style_empty._set_markersize(empty)
        assert style_empty.markersize == pytest.approx(1.0)

        gdf = gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(1000)]},
            geometry="geometry",
        )
        style = CellsPointsGeomStyle(markerscaling=1.0)
        style._set_markersize(gdf)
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
        style._set_markersize(gdf)
        assert gdf.geometry.iloc[0].area > original_area
