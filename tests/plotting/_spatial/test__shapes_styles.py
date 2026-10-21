"""Unit tests for the shapes style classes used in spatial plotting.

Each style class is covered at its own construction or method seam; how the renderer
factories pick between the classes is covered in ``test__shapes_render.py``. Test
classes follow the source order of ``_shapes_styles.py``.
"""

import dask.dataframe as dd
import datashader as ds
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import Colormap, ListedColormap
from shapely.geometry import Point

from sidus.logging.exceptions import AlphaOrderError, AlphaRangeError, SidusTypeError
from sidus.plotting._spatial._shapes_styles import (
    CellsPointsGeomStyle,
    DatashaderDynSpreadStyle,
    DatashaderSpread,
    DatashaderStyle,
    DiscreteDatashaderStyle,
    GeomStyle,
    PointsGeomStyle,
    PointsStyle,
    ShapeStyle,
    SpatialObjectStyle,
    SpotsGeomStyle,
)
from sidus.tools._query._query import Query
from sidus.tools.elements._elements import ShapesElement
from sidus.tools.query_dsl import alias, col
from sidus.tools.query_dsl import where as dsl_where


class TestSpatialObjectStyle:
    """``plot_title`` names the elements, their colour column, and their filters."""

    def test_names_the_element_colour_column_and_filters_when_all_are_set(self):
        """The title lists the element label, the colour column, and each filter."""
        element = ShapesElement(
            element_id="sampleid_test_shapes",
            query=Query(column={"phenotype": "T-cell"}, where={"region": ["tumor", "stroma"]}),
        )
        #
        title = SpatialObjectStyle().plot_title([element])
        #
        assert title == (
            "Sampleid Test Shapes -\n color by: Phenotype; "
            "filtered on: Region: Tumor, Stroma; Phenotype: T-cell"
        )

    def test_falls_back_to_the_sample_ids_when_no_elements_are_given(self):
        """Without elements the sample ids name the plot."""
        assert SpatialObjectStyle().plot_title([], samples=["pt15"]) == "Sample ID: ['pt15']"

    @pytest.mark.xfail(
        strict=True, reason="a where-only element emits an empty 'color by' segment"
    )
    def test_omits_the_colour_segment_when_only_a_filter_is_set(self):
        """A where-only element names its aliased filter once and no colour column."""
        element = ShapesElement(
            element_id="sampleid_test_shapes",
            query=Query(where=dsl_where(field=alias(col("region"), "Region"), value="tumor")),
        )
        #
        title = SpatialObjectStyle().plot_title([element])
        #
        assert title == "Sampleid Test Shapes; filtered on: Region: Tumor"


class TestSpatialObjectStyleResolveValues:
    """``resolve_values`` retypes or classifies the per-render frame's colour column."""

    @pytest.fixture(
        params=[
            {"values": ["b", "a", "b"], "expected": ["b", "a"]},
            {"values": ["b", "a", "b"], "categorical": True, "expected": ["a", "b"]},
            {
                "values": ["b", "a", "b"],
                "categorical": True,
                "ordered": True,
                "expected": ["b", "a"],
            },
            {"values": [2, 1, 2], "expected": [2, 1]},
            {"values": ["b", "a", "b"], "dask": True, "expected": ["b", "a"]},
            {"values": ["b", "a", "b"], "dask": True, "unknown": True, "expected": ["b", "a"]},
        ],
        ids=[
            "string",
            "unordered-categorical",
            "ordered-categorical",
            "int",
            "dask-string",
            "dask-unknown-categorical",
        ],
    )
    def category_frame(self, request) -> tuple[pd.DataFrame | dd.DataFrame, list, list]:
        """A three-row ``group`` frame, its present categories, and the resolved order."""
        case = request.param
        values = case["values"]
        if case.get("categorical"):
            values = pd.Categorical(
                values, categories=["b", "a"], ordered=case.get("ordered", False)
            )
        frame = pd.DataFrame({"group": values})
        if case.get("dask"):
            frame = dd.from_pandas(frame, npartitions=1)
        if case.get("unknown"):
            frame["group"] = frame["group"].astype("category")
        return frame, list(dict.fromkeys(case["values"])), case["expected"]

    def test_categorises_the_column_in_the_dtype_order_when_frame_kind_varies(
        self, category_frame
    ):
        """A declared-categorical column becomes a known categorical, in dtype order."""
        frame, present, expected = category_frame
        style = SpatialObjectStyle(column="group", categorical=True)
        style.categories = present
        #
        out = style.resolve_values(frame)
        #
        assert list(out["group"].cat.categories) == expected

    def test_leaves_a_continuous_column_untouched(self):
        """A declared-continuous column keeps its dtype."""
        frame = pd.DataFrame({"score": [0.5, 1.5]})
        style = SpatialObjectStyle(column="score", categorical=False)
        #
        out = style.resolve_values(frame)
        #
        assert str(out["score"].dtype) == "float64"

    def test_is_a_no_op_without_a_resolved_column(self):
        """With no colour column there is nothing to retype or classify."""
        frame = pd.DataFrame({"score": [0.5, 1.5]})
        style = SpatialObjectStyle()
        #
        out = style.resolve_values(frame)
        #
        assert out is frame

    def test_classifies_a_geodataframe_column_with_a_scheme(self):
        """A `scheme`'d `GeoDataFrame` column becomes an ordered categorical of bin edges."""
        frame = gpd.GeoDataFrame(
            {"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
            geometry=[Point(i, i) for i in range(6)],
        )
        style = SpatialObjectStyle(column="score", scheme="quantiles", k=3)
        #
        out = style.resolve_values(frame)
        #
        assert list(out["score"].cat.categories) == style.bin_edges
        assert out["score"].cat.ordered is True
        assert style.bin_edges is not None
        assert style.range_labels is not None

    @pytest.mark.parametrize("npartitions", [1, 3], ids=["one-partition", "three-partitions"])
    def test_classifies_a_lazy_column_into_known_categories_when_partitions_vary(
        self, npartitions
    ):
        """A dask column classifies partition-wise into the same known, ordered categories."""
        frame = dd.from_pandas(
            pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}),
            npartitions=npartitions,
        )
        style = SpatialObjectStyle(column="score", scheme="quantiles", k=4)
        #
        out = style.resolve_values(frame)
        #
        np.testing.assert_allclose(style.bin_edges, [2.75, 4.5, 6.25, 8.0])
        assert out["score"].cat.known
        assert list(out["score"].cat.categories) == style.bin_edges
        np.testing.assert_array_equal(
            out["score"].cat.codes.compute().to_numpy(), [0, 0, 1, 1, 2, 2, 3, 3]
        )

    def test_collapses_a_repeated_bin_edge_into_one_class(self):
        """A classifier repeating an edge opens an always-empty class, which is dropped."""
        frame = pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        style = SpatialObjectStyle(
            column="score", scheme="userdefined", classification_kwds={"bins": [2, 2, 4, 6]}
        )
        #
        out = style.resolve_values(frame)
        #
        assert style.bin_edges == [2, 4, 6]
        assert style.categories == [2, 4, 6]
        assert style.range_labels == ["1.00, 2.00", "2.00, 4.00", "4.00, 6.00"]
        np.testing.assert_array_equal(out["score"].cat.codes.to_numpy(), [0, 0, 1, 1, 2, 2])

    def test_keeps_the_first_fit_when_a_later_frame_carries_other_values(self):
        """The classes fit once; a later frame is looked up against the same edges."""
        style = SpatialObjectStyle(column="score", scheme="quantiles", k=3)
        style.resolve_values(pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}))
        #
        out = style.resolve_values(pd.DataFrame({"score": [100.0, 200.0, 300.0]}))
        #
        np.testing.assert_allclose(style.bin_edges, [2.666667, 4.333333, 6.0], rtol=1e-6)
        np.testing.assert_array_equal(out["score"].cat.codes.to_numpy(), [2, 2, 2])


class TestSpatialObjectStyleResolveCmap:
    """``resolve_cmap`` exports the backend colormap for an already-typed column."""

    def test_exports_a_listed_colormap_sized_to_the_dtype_categories(self):
        """An already-categorical column exports one colour per dtype category."""
        style = SpatialObjectStyle(column="group", categorical=True)
        style.categories = ["a", "b"]
        frame = style.resolve_values(
            pd.DataFrame({"group": pd.Categorical(["b", "a", "b"], categories=["b", "a"])})
        )
        #
        cmap = style.resolve_cmap(frame, backend="geopandas")
        #
        assert isinstance(cmap, ListedColormap)
        assert cmap.N == 2

    def test_leaves_a_continuous_column_untouched_and_returns_a_colormap(self):
        """A continuous column keeps its dtype and gets a matplotlib colormap."""
        frame = pd.DataFrame({"score": [0.5, 1.5]})
        style = SpatialObjectStyle(column="score", categorical=False)
        #
        cmap = style.resolve_cmap(frame, backend="geopandas")
        #
        assert str(frame["score"].dtype) == "float64"
        assert isinstance(cmap, Colormap)

    def test_dispatches_the_export_on_the_backend_when_categories_are_ints(self):
        """Geopandas gets a listed colormap; datashader gets a key per int category."""
        geopandas = SpatialObjectStyle(column="group", categorical=True)
        datashader = SpatialObjectStyle(column="group", categorical=True)
        geopandas.categories = [2, 1]
        datashader.categories = [2, 1]
        #
        listed = geopandas.resolve_cmap(
            pd.DataFrame({"group": [2, 1, 2]}), backend="geopandas"
        )
        keyed = datashader.resolve_cmap(
            pd.DataFrame({"group": [2, 1, 2]}), backend="datashader"
        )
        #
        assert isinstance(listed, ListedColormap)
        assert list(keyed) == [2, 1]


class TestSpatialObjectStyleScheme:
    """``scheme`` and its classification options live on the shared style base."""

    def test_defaults_scheme_options_to_unset(self):
        """No default class count or classifier keywords; mapclassify picks its own."""
        style = SpatialObjectStyle()
        assert style.scheme is None
        assert style.k is None
        assert not style.classification_kwds
        assert style.scheme_labels == "ranges"

    @pytest.mark.parametrize(
        "style_cls",
        [pytest.param(ShapeStyle, id="shapes"), pytest.param(PointsStyle, id="points")],
    )
    def test_shapes_and_points_styles_both_declare_scheme_options(self, style_cls):
        """Both shapes and points styles inherit the promoted scheme options."""
        style = style_cls(
            scheme="quantiles",
            k=4,
            classification_kwds={"pct": [50, 100]},
            scheme_labels="classes",
        )
        assert style.scheme == "quantiles"
        assert style.k == 4
        assert style.classification_kwds == {"pct": [50, 100]}
        assert style.scheme_labels == "classes"


class TestShapeStyle:
    """Deprecated backend flags map onto ``backend`` with a deprecation warning."""

    @pytest.mark.parametrize(
        ("flag", "backend"),
        [
            pytest.param("as_datashader", "datashader", id="datashader"),
            pytest.param("as_geopandas", "geopandas", id="geopandas"),
        ],
    )
    def test_sets_backend_and_warns_when_a_deprecated_flag_is_used(
        self, caplog, flag, backend
    ):
        """Each deprecated flag selects its backend and logs the deprecation."""
        with caplog.at_level("WARNING", logger="sidus"):
            style = ShapeStyle(**{flag: True})
        #
        assert style.backend == backend
        assert f"'{flag}' is deprecated use 'backend' instead." in caplog.text


class TestGeomStyle:
    """Geometry styles normalise legend kwds and edge defaults and export plotting kwargs."""

    @pytest.mark.parametrize(
        ("legend_kwargs", "legend_kwds", "key", "expected"),
        [
            pytest.param({"loc": "best"}, {}, "loc", "best", id="legend-kwargs-key"),
            pytest.param({"title": "x"}, {}, "title", "x", id="unknown-key-flows-through"),
            pytest.param({}, {"fraction": 0.9}, "fraction", 0.9, id="explicit-kwds-win"),
        ],
    )
    def test_merges_legend_inputs_into_legend_kwds_when_sources_vary(
        self, legend_kwargs, legend_kwds, key, expected
    ):
        """Legend kwargs and explicit kwds land in ``legend_kwds`` without reserved keys."""
        style = GeomStyle(legend=True, legend_kwargs=legend_kwargs, legend_kwds=legend_kwds)
        #
        assert style.legend_kwds[key] == expected
        assert style.legend is True
        assert not {"data", "kwargs", "legend"} & style.legend_kwds.keys()

    def test_exports_geopandas_kwargs_without_scheme_when_edge_alpha_defaults(self):
        """``to_kwargs`` carries the geopandas keys, defaults edge alpha, and drops scheme."""
        style = GeomStyle(alpha=0.5, lw=1.2, edgealpha=None, scheme="quantiles", k=4)
        #
        assert style.edgealpha == pytest.approx(0.5)
        assert style.to_kwargs() == {
            "categorical": None,
            "column": None,
            "color": None,
            "alpha": 0.5,
            "lw": 1.2,
            "legend": False,
            "legend_kwds": {"fraction": 0.1, "shrink": 0.6},
            "vmin": None,
            "vmax": None,
        }

    @pytest.mark.parametrize(
        ("color", "expected"),
        [
            pytest.param(
                None, {"alpha": 0.7, "lw": 1.0, "cmap": None}, id="cmap-without-colour"
            ),
            pytest.param("red", {"alpha": 0.7, "lw": 1.0, "color": "red"}, id="colour-wins"),
        ],
    )
    def test_exports_edge_kwargs_keyed_by_colour_presence(self, color, expected):
        """Edges take the style colour when set and the cmap otherwise, at the edge alpha."""
        assert GeomStyle(color=color).to_edge_kwargs(None) == expected

    def test_injects_fitted_range_labels_into_legend_kwds_without_scheme(self):
        """A fitted `scheme` keeps its range labels out of the stored ``legend_kwds``."""
        style = GeomStyle(column="score", scheme="quantiles", k=3)
        frame = gpd.GeoDataFrame(
            {"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
            geometry=[Point(i, i) for i in range(6)],
        )
        style.resolve_values(frame)
        #
        kwargs = style.to_kwargs()
        #
        assert "scheme" not in kwargs
        assert kwargs["legend_kwds"]["labels"] == style.range_labels
        assert "labels" not in style.legend_kwds

    @pytest.mark.parametrize(
        ("scheme_labels", "expected"),
        [
            pytest.param("ranges", None, id="ranges-use-range-labels"),
            pytest.param("classes", ["0", "1", "2"], id="classes-use-bare-ids"),
        ],
    )
    def test_dumps_the_labels_scheme_labels_selects_into_legend_kwds(
        self, scheme_labels, expected
    ):
        """`scheme_labels` chooses range text or bare class ids in the kwargs dump."""
        style = GeomStyle(column="score", scheme="quantiles", k=3, scheme_labels=scheme_labels)
        frame = gpd.GeoDataFrame(
            {"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
            geometry=[Point(i, i) for i in range(6)],
        )
        style.resolve_values(frame)
        #
        assert style.to_kwargs()["legend_kwds"]["labels"] == (expected or style.range_labels)


class TestPointsGeomStyle:
    """Point-like styles resolve marker sizes or buffered geometries from a radius column."""

    @pytest.mark.parametrize(
        "style_cls",
        [
            pytest.param(PointsGeomStyle, id="points"),
            pytest.param(CellsPointsGeomStyle, id="cells"),
        ],
    )
    def test_keeps_explicit_markersize_when_a_radius_column_is_present(self, style_cls):
        """An explicit marker size wins over the radius column and returns the frame as is."""
        gdf = gpd.GeoDataFrame(
            {"radius": [2.0], "geometry": [Point(0.0, 0.0)]}, geometry="geometry"
        )
        style = style_cls(markersize=3.0)
        #
        out = style.resolve_geometries(gdf)
        #
        assert out is gdf
        assert style.markersize == pytest.approx(3.0)
        assert gdf.geometry.iloc[0].geom_type == "Point"

    def test_buffers_a_copy_by_the_scaled_radius_when_no_markersize_is_set(self):
        """The returned copy carries polygons buffered by radius times scaling."""
        gdf = gpd.GeoDataFrame(
            {"radius": [2.0], "geometry": [Point(0.0, 0.0)]}, geometry="geometry"
        )
        style = PointsGeomStyle(markerscaling=1.5)
        #
        out = style.resolve_geometries(gdf)
        #
        assert style.markersize is None
        assert out.geometry.iloc[0].geom_type == "Polygon"
        assert out.geometry.iloc[0].bounds == pytest.approx((-3.0, -3.0, 3.0, 3.0))
        assert gdf.geometry.iloc[0].geom_type == "Point"

    def test_leaves_markersize_unset_when_the_radius_column_is_missing(self):
        """Point styles do not invent fallback sizes without radius data."""
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, geometry="geometry")
        style = PointsGeomStyle()
        #
        out = style.resolve_geometries(gdf)
        #
        assert out is gdf
        assert style.markersize is None
        assert gdf.geometry.iloc[0].geom_type == "Point"

    def test_skips_buffering_when_the_frame_is_empty(self):
        """An empty frame, such as an all-null id column dropped upstream, does not raise."""
        style = PointsGeomStyle()
        out = style.resolve_geometries(
            gpd.GeoDataFrame({"radius": [], "geometry": []}, geometry="geometry")
        )
        #
        assert style.markersize is None
        assert out.empty


class TestCellsPointsGeomStyle:
    """Cell point styles plot large cell sets as centroids with a bounded marker size."""

    def test_leaves_small_polygons_unchanged_when_under_the_threshold(self, cell_shapes):
        """Small cell collections stay as their original polygons."""
        style = CellsPointsGeomStyle()
        out = style.resolve_geometries(cell_shapes)
        #
        assert out is cell_shapes
        assert style.markersize is None
        assert list(cell_shapes.geometry.geom_type) == ["Polygon"] * 6

    @pytest.mark.parametrize(
        ("markersize", "expected"),
        [
            pytest.param(None, 0.5, id="bounded-default"),
            pytest.param(3.0, 3.0, id="explicit-kept"),
        ],
    )
    def test_converts_large_polygons_to_centroids_when_over_the_threshold(
        self, cell_shapes_10000, markersize, expected
    ):
        """Large cell sets plot as centroids on a copy with a bounded or explicit size."""
        style = CellsPointsGeomStyle(markersize=markersize)
        out = style.resolve_geometries(cell_shapes_10000)
        #
        assert (out.geometry.geom_type == "Point").all()
        assert (cell_shapes_10000.geometry.geom_type == "Polygon").all()
        assert style.markersize == pytest.approx(expected)

    def test_scales_markersize_from_the_radius_column_when_points_are_large(self):
        """A radius column drives the marker size, scaled, without buffering."""
        points = gpd.GeoDataFrame(
            {"radius": 2.0, "geometry": [Point(float(i), float(i)) for i in range(6000)]},
            geometry="geometry",
        )
        style = CellsPointsGeomStyle(markerscaling=1.5)
        #
        out = style.resolve_geometries(points)
        #
        assert out is points
        np.testing.assert_array_equal(style.markersize, np.full(6000, 3.0))

    @pytest.mark.parametrize(
        ("n_points", "expected"),
        [
            pytest.param(5, 10.0, id="upper-clamp"),
            pytest.param(50, 2.0, id="scaled-by-count"),
            pytest.param(6000, 0.5, id="lower-clamp"),
        ],
    )
    def test_bounds_the_markersize_by_point_count_when_no_radius_column(
        self, n_points, expected
    ):
        """Without a radius the size is 100 over the count, clamped to 0.5 through 10."""
        points = gpd.GeoDataFrame(
            {"geometry": [Point(float(i), float(i)) for i in range(n_points)]},
            geometry="geometry",
        )
        style = CellsPointsGeomStyle()
        #
        out = style.resolve_geometries(points)
        #
        assert out is points
        assert style.markersize == pytest.approx(expected)


class TestSpotsGeomStyle:
    """Spot styles are point-like styles with spot defaults."""

    def test_carries_spot_defaults_when_constructed(self):
        """Spots draw without edges and with a larger marker scaling."""
        style = SpotsGeomStyle()
        assert isinstance(style, PointsGeomStyle)
        assert style.edgecolor == "none"
        assert style.markerscaling == pytest.approx(1.25)


class TestDatashaderStyle:
    """Continuous shading validates its agg and spread inputs and resolves the reduction."""

    @pytest.mark.parametrize(
        ("agg", "column", "expected_cls", "expected_column"),
        [
            pytest.param(None, None, ds.count, None, id="default-without-column-counts"),
            pytest.param(None, "value", ds.mean, "value", id="default-with-column-averages"),
            pytest.param("count", None, ds.count, None, id="count-without-column"),
            pytest.param("count", "value", ds.count, None, id="count-ignores-column"),
            pytest.param("mean", "value", ds.mean, "value", id="mean"),
            pytest.param("sum", "value", ds.sum, "value", id="sum"),
            pytest.param(ds.max, "value", ds.max, "value", id="callable-with-column"),
            pytest.param(ds.count, None, ds.count, None, id="callable-without-column"),
        ],
    )
    def test_resolves_the_reduction_when_agg_and_column_vary(
        self, agg, column, expected_cls, expected_column
    ):
        """The reduction class and column follow the agg name or callable and the column."""
        out = DatashaderStyle(agg=agg, column=column).get_agg_func(
            pd.DataFrame({"value": [1.0, 2.0]})
        )
        #
        assert isinstance(out, expected_cls)
        assert out.column == expected_column

    @pytest.mark.parametrize(
        "agg", [pytest.param("mean", id="mean"), pytest.param("sum", id="sum")]
    )
    def test_raises_when_a_numeric_agg_has_no_column(self, agg):
        """A numeric agg needs a column to reduce."""
        with pytest.raises(ValueError, match="requires a column"):
            DatashaderStyle(agg=agg, column=None).get_agg_func(
                pd.DataFrame({"value": [1.0, 2.0]})
            )

    @pytest.mark.parametrize(
        ("agg", "error", "match"),
        [
            pytest.param("median", ValueError, "Invalid agg method", id="unknown-name"),
            pytest.param(123, TypeError, "must be a string or a callable", id="not-a-string"),
        ],
    )
    def test_rejects_an_invalid_agg_at_construction(self, agg, error, match):
        """Agg names are checked against the supported continuous options at construction."""
        with pytest.raises(error, match=match):
            DatashaderStyle(agg=agg)

    def test_coerces_spread_inputs_into_spread_styles(self):
        """Numbers and mappings become spread styles; an instance passes through."""
        spread = DatashaderSpread(px=3)
        style = DatashaderStyle(spread=2, dynspread={"threshold": 0.2, "max_px": 4})
        #
        assert style.spread == DatashaderSpread(px=2)
        assert style.dynspread == DatashaderDynSpreadStyle(threshold=0.2, max_px=4)
        assert DatashaderStyle(spread=spread).spread is spread

    def test_rejects_an_invalid_spread_input_type(self):
        """A spread must be a number, a mapping, or a spread style."""
        with pytest.raises(ValueError, match="'spread' must be an"):
            DatashaderStyle(spread="bad")


class TestDatashaderStyleOpacity:
    """Opacity units follow the value, and the floor never exceeds the ceiling."""

    @pytest.mark.parametrize(
        ("name", "other"),
        [
            pytest.param("alpha", {"min_alpha": 0}, id="alpha"),
            pytest.param("min_alpha", {}, id="min-alpha"),
        ],
    )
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
    def test_resolves_opacity_into_datashader_units_when_value_varies(
        self, name, other, value, expected
    ):
        """Values up to 1 are opacity fractions; higher values are datashader units."""
        assert getattr(DatashaderStyle(**{name: value}, **other), name) == expected

    @pytest.mark.parametrize(
        "name", [pytest.param("alpha", id="alpha"), pytest.param("min_alpha", id="min-alpha")]
    )
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(-5, id="negative-int"),
            pytest.param(-0.5, id="negative-fraction"),
            pytest.param(256, id="over-max-int"),
            pytest.param(300.0, id="over-max-float"),
        ],
    )
    def test_rejects_opacity_outside_the_supported_range(self, name, value):
        """Out-of-domain opacity raises at construction instead of being clamped."""
        with pytest.raises(AlphaRangeError, match=name):
            DatashaderStyle(**{name: value})

    @pytest.mark.parametrize(
        "name", [pytest.param("alpha", id="alpha"), pytest.param("min_alpha", id="min-alpha")]
    )
    @pytest.mark.parametrize(
        "value", [pytest.param("1", id="string"), pytest.param(None, id="none")]
    )
    def test_rejects_a_non_numeric_opacity(self, name, value):
        """A non-numeric opacity raises a sidus type error, not a bare comparison error."""
        with pytest.raises(SidusTypeError, match=f"Invalid input type for '{name}'"):
            DatashaderStyle(**{name: value})

    @pytest.mark.parametrize(
        ("style_cls", "opacity"),
        [
            pytest.param(DiscreteDatashaderStyle, {"alpha": 0.4}, id="discrete-default-floor"),
            pytest.param(DatashaderStyle, {"alpha": 100, "min_alpha": 200}, id="datashader"),
            pytest.param(DatashaderStyle, {"alpha": 0.5, "min_alpha": 0.6}, id="fractions"),
            pytest.param(DatashaderStyle, {"alpha": 0.5, "min_alpha": 200}, id="mixed-units"),
        ],
    )
    def test_rejects_min_alpha_above_alpha_when_units_vary(self, style_cls, opacity):
        """A floor above the ceiling inverts the density ramp, so construction rejects it."""
        with pytest.raises(AlphaOrderError, match="must not exceed"):
            style_cls(**opacity)

    def test_accepts_min_alpha_equal_to_alpha(self):
        """A flat opacity ramp is a valid pair."""
        style = DatashaderStyle(alpha=0.5, min_alpha=0.5)
        assert (style.alpha, style.min_alpha) == (127, 127)

    @pytest.mark.parametrize(
        ("style_cls", "expected_min_alpha"),
        [
            pytest.param(DatashaderStyle, 40, id="continuous"),
            pytest.param(DiscreteDatashaderStyle, 125, id="discrete"),
        ],
    )
    def test_keeps_default_opacity_in_datashader_units(self, style_cls, expected_min_alpha):
        """Style defaults are datashader units already and resolve to themselves."""
        style = style_cls()
        assert style.alpha == 255
        assert style.min_alpha == expected_min_alpha


class TestDiscreteDatashaderStyle:
    """Discrete shading counts by category and accepts only count or a callable agg."""

    def test_rejects_a_non_count_string_agg_at_construction(self):
        """Only ``count`` is a valid discrete agg name."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DiscreteDatashaderStyle(agg="mean")

    def test_groups_by_the_column_and_counts_when_agg_is_unset(self):
        """A categorical column is grouped by its categories and counted."""
        agg = DiscreteDatashaderStyle(column="label").get_agg_func(
            pd.DataFrame({"label": pd.Categorical(["a", "b", "a"])})
        )
        #
        assert isinstance(agg, ds.by)
        assert agg.cat_column == "label"
        assert isinstance(agg.reduction, ds.count)

    def test_calls_a_callable_agg_with_the_resolved_column(self):
        """A callable supplies the discrete reduction over the resolved column."""
        out = DiscreteDatashaderStyle(agg=ds.max, column="label").get_agg_func(
            pd.DataFrame({"label": ["a", "b", "a"]})
        )
        assert isinstance(out, ds.max)
        assert out.column == "label"

    def test_raises_when_a_callable_agg_returns_none(self):
        """A discrete callable agg must return a datashader reduction."""
        with pytest.raises(ValueError, match="must return a datashader reduction"):
            DiscreteDatashaderStyle(agg=lambda _column: None, column="label").get_agg_func(
                pd.DataFrame({"label": ["a", "b"]})
            )
