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
from matplotlib.colors import ListedColormap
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
from sidus.tools import alias, col
from sidus.tools import where as dsl_where
from sidus.tools._query._query import Query
from sidus.tools.elements._elements import ShapesElement


class TestSpatialObjectStyle:
    """``plot_title`` names the elements and their filters; ``to_kwargs`` the extra keys."""

    def test_titles_each_element_or_falls_back_to_samples_when_none(self):
        """Each element's line names its colour column and filters; with none, samples do."""
        where = {"region": ["tumor", "stroma"]}
        coloured = ShapesElement(
            element_id="sampleid_test_shapes",
            query=Query(column={"phenotype": "T-cell"}, where=where),
        )
        aliased = dsl_where(field=alias(col("region"), "Region"), value="tumor")
        filtered = ShapesElement(element_id="sampleid_test_shapes", query=Query(where=aliased))
        #
        title = SpatialObjectStyle().plot_title([coloured, filtered])
        #
        assert title == (
            "Sampleid Test Shapes -\n color by: Phenotype; "
            "filtered on: Region: Tumor, Stroma; Phenotype: T-cell\n"
            "Sampleid Test Shapes; filtered on: Region: Tumor"
        )
        assert SpatialObjectStyle().plot_title([], samples=["pt15"]) == "Sample ID: ['pt15']"

    def test_exports_only_undeclared_keys_when_declared_keys_set(self):
        """The base style forwards its undeclared keys and none of its declared ones."""
        style = SpatialObjectStyle(column="score", color="red", kwargs={"hatch": "//"})
        assert style.to_kwargs() == {"hatch": "//"}

    @pytest.mark.parametrize(
        ("style_cls", "zorder"),
        [(ShapeStyle, 0.5), (GeomStyle, 0.5), (DatashaderStyle, 0.5), (PointsStyle, 0.75)],
        ids=["shapes", "geopandas", "datashader", "points"],
    )
    def test_paints_points_over_shapes_when_zorder_defaults(self, style_cls, zorder):
        """Shapes paint at zorder 0.5 on either backend, and points over them at 0.75."""
        assert style_cls().zorder == zorder


class TestSpatialObjectStyleResolveCmap:
    """``resolve_cmap`` exports the backend colormap for an already-typed column."""

    def test_dispatches_the_export_on_the_backend_when_categories_are_ints(self):
        """Geopandas gets a listed colormap; datashader gets a key per int category."""
        style = SpatialObjectStyle(column="group", categorical=True)
        style.categories = [2, 1]
        frame = pd.DataFrame({"group": [2, 1, 2]})
        #
        listed = style.resolve_cmap(frame, backend="geopandas")
        keyed = style.resolve_cmap(frame, backend="datashader")
        #
        assert isinstance(listed, ListedColormap)
        assert list(keyed) == [2, 1]


class TestSpatialObjectStyleResolveValues:
    """``resolve_values`` retypes or classifies the per-render frame's colour column."""

    @pytest.mark.parametrize(
        ("values", "expected"),
        [(["b", "a", "b"], ["b", "a"]), ([2, 1, 2], [2, 1])],
        ids=["string", "int"],
    )
    def test_categorises_in_present_order_when_declared_categorical(self, values, expected):
        """A declared-categorical column becomes categorical in its present order."""
        style = SpatialObjectStyle(column="group", categorical=True)
        style.categories = expected
        #
        out = style.resolve_values(pd.DataFrame({"group": values}))
        #
        assert list(out["group"].cat.categories) == expected

    def test_categorises_a_lazy_column_when_its_categories_are_unknown(self):
        """A dask column of unknown categories becomes known categories in present order."""
        frame = dd.from_pandas(pd.DataFrame({"group": ["b", "a", "b"]}), npartitions=1)
        frame["group"] = frame["group"].astype("category")
        style = SpatialObjectStyle(column="group", categorical=True)
        style.categories = ["b", "a"]
        #
        out = style.resolve_values(frame)
        #
        assert list(out["group"].cat.categories) == ["b", "a"]

    @pytest.mark.parametrize(
        "inputs", [{}, {"column": "score", "categorical": False}], ids=["unset", "continuous"]
    )
    def test_returns_the_frame_as_is_when_column_is_unset_or_continuous(self, inputs):
        """With no colour column, or a declared-continuous one, nothing is retyped."""
        frame = pd.DataFrame({"score": [0.5, 1.5]})
        #
        out = SpatialObjectStyle(**inputs).resolve_values(frame)
        #
        assert out is frame
        assert str(out["score"].dtype) == "float64"

    def test_classifies_a_lazy_column_into_known_categories_when_partitioned(self):
        """A dask column classifies partition-wise into the same known, ordered categories."""
        scores = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        frame = dd.from_pandas(pd.DataFrame({"score": scores}), npartitions=3)
        style = SpatialObjectStyle(column="score", scheme="quantiles", k=4)
        #
        out = style.resolve_values(frame)
        #
        edges = [2.75, 4.5, 6.25, 8.0]
        codes = out["score"].cat.codes.compute().to_numpy()
        np.testing.assert_allclose(style.bin_edges, edges)
        np.testing.assert_allclose(out["score"].cat.categories, edges)
        assert out["score"].cat.known
        np.testing.assert_array_equal(codes, [0, 0, 1, 1, 2, 2, 3, 3])

    def test_collapses_a_bin_edge_into_one_class_when_repeated(self):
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
        """Classes fit once into ordered categories; a later frame reuses the same edges."""
        style = SpatialObjectStyle(column="score", scheme="quantiles", k=3)
        style.resolve_values(pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}))
        #
        out = style.resolve_values(pd.DataFrame({"score": [100.0, 200.0, 300.0]}))
        #
        np.testing.assert_allclose(style.bin_edges, [2.666667, 4.333333, 6.0], rtol=1e-6)
        np.testing.assert_array_equal(out["score"].cat.codes.to_numpy(), [2, 2, 2])
        assert out["score"].cat.ordered is True


class TestSpatialObjectStyleScheme:
    """``scheme`` and its classification options live on the shared style base."""

    def test_defaults_scheme_options_to_unset_when_constructed(self):
        """No default class count or classifier keywords; mapclassify picks its own."""
        style = SpatialObjectStyle()
        assert style.scheme is None
        assert style.k is None
        assert not style.classification_kwds
        assert style.scheme_labels == "ranges"


class TestShapeStyle:
    """Deprecated backend flags map onto ``backend`` with a deprecation warning."""

    @pytest.mark.parametrize(
        ("flag", "backend"),
        [("as_datashader", "datashader"), ("as_geopandas", "geopandas")],
        ids=["datashader", "geopandas"],
    )
    def test_sets_backend_and_warns_when_deprecated_flag_is_used(self, caplog, flag, backend):
        """Each deprecated flag selects its backend and logs the deprecation."""
        with caplog.at_level("WARNING", logger="sidus"):
            style = ShapeStyle(**{flag: True})
        #
        assert style.backend == backend
        assert f"'{flag}' is deprecated use 'backend' instead." in caplog.text


class TestGeomStyle:
    """Geometry styles normalise legend kwds and edge defaults and export plotting kwargs."""

    def test_merges_legend_inputs_into_legend_kwds_when_both_sources_are_set(self):
        """Legend kwargs land in ``legend_kwds``, explicit kwds win, and no key is reserved."""
        kwargs, kwds = {"loc": "best", "fraction": 0.5}, {"fraction": 0.9}
        #
        style = GeomStyle(legend=True, legend_kwargs=kwargs, legend_kwds=kwds)
        #
        assert style.legend_kwds["loc"] == "best"
        assert style.legend_kwds["fraction"] == 0.9
        assert style.legend is True
        assert not {"data", "kwargs", "legend"} & style.legend_kwds.keys()

    def test_exports_geopandas_and_undeclared_keys_when_edge_alpha_defaults(self):
        """``to_kwargs`` carries the geopandas and undeclared keys, defaults edge alpha."""
        inputs = {"column": "score", "scheme": "quantiles", "k": 4, "kwargs": {"hatch": "//"}}
        style = GeomStyle(alpha=0.5, lw=1.2, edgealpha=None, zorder=2, **inputs)
        expected = {
            "hatch": "//",
            "categorical": None,
            "column": "score",
            "color": None,
            "alpha": 0.5,
            "lw": 1.2,
            "legend": False,
            "legend_kwds": {"fraction": 0.1, "shrink": 0.6},
            "vmin": None,
            "vmax": None,
            "zorder": 2,
        }
        #
        assert style.edgealpha == pytest.approx(0.5)
        assert style.to_kwargs() == expected

    @pytest.mark.parametrize(
        ("color", "expected"),
        [(None, {"cmap": None}), ("red", {"color": "red"})],
        ids=["cmap-without-colour", "colour-wins"],
    )
    def test_exports_edge_kwargs_when_colour_is_set_and_cmap_otherwise(self, color, expected):
        """Edges take the style colour when set, else the cmap, at the fill's zorder."""
        kwargs = GeomStyle(color=color, zorder=2).to_edge_kwargs(None)
        #
        assert kwargs == {"alpha": 0.7, "lw": 1.0, "zorder": 2, **expected}

    @pytest.mark.parametrize(
        ("style_cls", "inputs", "expected"),
        [
            (GeomStyle, {}, {}),
            (GeomStyle, {"edgecolor": "black"}, {"edgecolor": "black"}),
            (SpotsGeomStyle, {}, {"edgecolor": "none"}),
        ],
        ids=["polygon-unset", "polygon-set", "spots-default"],
    )
    def test_exports_edgecolor_when_set_or_defaulted(self, style_cls, inputs, expected):
        """``edgecolor`` is exported when set or defaulted, and absent otherwise."""
        kwargs = style_cls(**inputs).to_kwargs()
        #
        assert {k: v for k, v in kwargs.items() if k == "edgecolor"} == expected

    @pytest.mark.parametrize(
        ("scheme_labels", "expected"),
        [("ranges", ["1.00, 2.67", "2.67, 4.33", "4.33, 6.00"]), ("classes", ["0", "1", "2"])],
        ids=["ranges", "classes"],
    )
    def test_exports_the_selected_labels_when_scheme_is_fitted(self, scheme_labels, expected):
        """`scheme_labels` picks the exported legend labels; the stored kwds stay clean."""
        style = GeomStyle(column="score", scheme="quantiles", k=3, scheme_labels=scheme_labels)
        style.resolve_values(pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}))
        #
        kwargs = style.to_kwargs()
        #
        assert kwargs["legend_kwds"]["labels"] == expected
        assert "labels" not in style.legend_kwds


class TestPointsGeomStyle:
    """Point-like styles resolve marker sizes or buffered geometries from a radius column."""

    @pytest.mark.parametrize(
        "style_cls", [PointsGeomStyle, CellsPointsGeomStyle], ids=["points", "cells"]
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

    def test_returns_an_empty_frame_when_the_frame_is_empty(self):
        """An empty frame, such as an all-null id column dropped upstream, does not raise."""
        empty = gpd.GeoDataFrame({"radius": [], "geometry": []}, geometry="geometry")
        #
        out = PointsGeomStyle().resolve_geometries(empty)
        #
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

    def test_converts_large_polygons_to_centroids_when_over_threshold(self, cell_shapes_10000):
        """Large cell sets plot as centroids on a copy with a bounded marker size."""
        style = CellsPointsGeomStyle()
        out = style.resolve_geometries(cell_shapes_10000)
        #
        assert (out.geometry.geom_type == "Point").all()
        assert (cell_shapes_10000.geometry.geom_type == "Polygon").all()
        assert style.markersize == pytest.approx(0.5)

    def test_scales_markersize_by_radius_when_points_carry_one(self):
        """A radius column drives the marker size, scaled, without buffering."""
        geometry = [Point(float(i), float(i)) for i in range(6)]
        points = gpd.GeoDataFrame({"radius": 2.0, "geometry": geometry}, geometry="geometry")
        style = CellsPointsGeomStyle(markerscaling=1.5)
        #
        out = style.resolve_geometries(points)
        #
        assert out is points
        np.testing.assert_array_equal(style.markersize, np.full(6, 3.0))

    @pytest.mark.parametrize(
        ("n_points", "expected"), [(5, 10.0), (50, 2.0)], ids=["upper-clamp", "scaled"]
    )
    def test_bounds_markersize_by_point_count_when_no_radius_column(self, n_points, expected):
        """Without a radius the size is 100 over the count, clamped to 0.5 through 10."""
        geometry = [Point(float(i), float(i)) for i in range(n_points)]
        points = gpd.GeoDataFrame({"geometry": geometry}, geometry="geometry")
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
        frame = pd.DataFrame({"value": [1.0, 2.0]})
        #
        out = DatashaderStyle(agg=agg, column=column).get_agg_func(frame)
        #
        assert isinstance(out, expected_cls)
        assert out.column == expected_column

    def test_raises_when_a_numeric_agg_has_no_column(self):
        """A numeric agg needs a column to reduce."""
        frame = pd.DataFrame({"value": [1.0, 2.0]})
        #
        with pytest.raises(ValueError, match="requires a column"):
            DatashaderStyle(agg="mean", column=None).get_agg_func(frame)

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

    def test_coerces_spread_inputs_when_given_numbers_or_mappings(self):
        """Numbers and mappings become spread styles; an instance passes through."""
        spread = DatashaderSpread(px=3)
        style = DatashaderStyle(spread=2, dynspread={"threshold": 0.2, "max_px": 4})
        #
        assert style.spread == DatashaderSpread(px=2)
        assert style.dynspread == DatashaderDynSpreadStyle(threshold=0.2, max_px=4)
        assert DatashaderStyle(spread=spread).spread is spread

    def test_rejects_spread_when_input_type_is_invalid(self):
        """A spread must be a number, a mapping, or a spread style."""
        with pytest.raises(ValueError, match="'spread' must be an"):
            DatashaderStyle(spread="bad")

    def test_exports_shade_and_undeclared_keys_but_no_legend_when_set(self):
        """Undeclared keys join the ``shade`` keys; legend, colour column, zorder do not."""
        extra = {"hatch": "//", "legend": True, "legend_kwargs": {"loc": "best"}}
        style = DatashaderStyle(column="score", categorical=False, zorder=2, kwargs=extra)
        expected = {
            "hatch": "//",
            "how": "eq_hist",
            "alpha": 255,
            "min_alpha": 40,
            "span": None,
            "name": None,
            "color_baseline": None,
            "rescale_discrete_levels": False,
        }
        #
        assert style.to_kwargs() == expected
        assert style.kwargs == extra


class TestDatashaderStyleOpacity:
    """Opacity units follow the value, and the floor never exceeds the ceiling."""

    @pytest.mark.parametrize(
        ("name", "value", "expected"),
        [
            ("alpha", 1, 255),
            ("alpha", 0.5, 127),
            ("alpha", 0, 0),
            ("alpha", 200.6, 200),
            ("min_alpha", 0.5, 127),
        ],
        ids=["int-one", "fraction", "zero", "datashader-float", "min-alpha-fraction"],
    )
    def test_resolves_opacity_units_when_value_varies(self, name, value, expected):
        """Values up to 1 are opacity fractions; higher values are datashader units."""
        assert getattr(DatashaderStyle(**{"min_alpha": 0, name: value}), name) == expected

    @pytest.mark.parametrize("value", [-0.5, 256], ids=["negative-fraction", "over-max-int"])
    def test_rejects_opacity_when_outside_supported_range(self, value):
        """Out-of-domain opacity raises at construction instead of being clamped."""
        with pytest.raises(AlphaRangeError, match="must be an opacity fraction"):
            DatashaderStyle(alpha=value)

    def test_rejects_opacity_when_non_numeric(self):
        """A non-numeric opacity raises a sidus type error, not a bare comparison error."""
        with pytest.raises(SidusTypeError, match="Invalid input type for"):
            DatashaderStyle(alpha="1")

    @pytest.mark.parametrize(
        ("alpha", "min_alpha"), [(0.5, 0.6), (0.1, 40)], ids=["fractions", "faint-alpha"]
    )
    def test_rejects_min_alpha_when_set_above_alpha(self, alpha, min_alpha):
        """A set floor above the ceiling inverts the density ramp and is never rescaled."""
        with pytest.raises(AlphaOrderError, match="must not exceed"):
            DatashaderStyle(alpha=alpha, min_alpha=min_alpha)

    def test_accepts_min_alpha_when_equal_to_alpha(self):
        """A flat opacity ramp is a valid pair."""
        style = DatashaderStyle(alpha=0.5, min_alpha=0.5)
        assert (style.alpha, style.min_alpha) == (127, 127)

    @pytest.mark.parametrize(
        ("style_cls", "alpha", "expected"),
        [
            (DatashaderStyle, 255, 40),
            (DatashaderStyle, 0.1, 4),
            (DiscreteDatashaderStyle, 255, 125),
            (DiscreteDatashaderStyle, 0.1, 12),
        ],
        ids=["continuous-opaque", "continuous-faint", "discrete-opaque", "discrete-faint"],
    )
    def test_resolves_min_alpha_from_alpha_when_unset(self, style_cls, alpha, expected):
        """An unset floor is 40/255 (continuous) or 125/255 (discrete) of alpha, rounded."""
        assert style_cls(alpha=alpha).min_alpha == expected


class TestDiscreteDatashaderStyle:
    """Discrete shading counts by category and accepts only count or a callable agg."""

    def test_rejects_agg_name_when_not_count(self):
        """Only ``count`` is a valid discrete agg name."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DiscreteDatashaderStyle(agg="mean")

    def test_groups_by_the_column_and_counts_when_agg_is_unset(self):
        """A categorical column is grouped by its categories and counted."""
        frame = pd.DataFrame({"label": pd.Categorical(["a", "b", "a"])})
        #
        agg = DiscreteDatashaderStyle(column="label").get_agg_func(frame)
        #
        assert isinstance(agg, ds.by)
        assert agg.cat_column == "label"
        assert isinstance(agg.reduction, ds.count)

    def test_calls_a_callable_agg_when_column_is_resolved(self):
        """A callable supplies the discrete reduction over the resolved column."""
        frame = pd.DataFrame({"label": ["a", "b", "a"]})
        #
        out = DiscreteDatashaderStyle(agg=ds.max, column="label").get_agg_func(frame)
        #
        assert isinstance(out, ds.max)
        assert out.column == "label"

    def test_raises_when_a_callable_agg_returns_none(self):
        """A discrete callable agg must return a datashader reduction."""
        style = DiscreteDatashaderStyle(agg=lambda _column: None, column="label")
        #
        with pytest.raises(ValueError, match="must return a datashader reduction"):
            style.get_agg_func(pd.DataFrame({"label": ["a", "b"]}))
