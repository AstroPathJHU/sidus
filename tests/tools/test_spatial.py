"""Tests for `sidus.tools.spatial`."""

import dask
import dask.array as da
import geopandas as gpd
import numpy as np
import pytest
import shapely
from spatialdata.models import Image2DModel, Labels2DModel, ShapesModel
from spatialdata.transformations import Identity, Scale, Translation, get_transformation

from sidus.logging.exceptions import (
    LabelDtypeRangeError,
    RasterShapeUndefinedError,
    SidusValueError,
)
from sidus.shared._constants import SpatialCONST
from sidus.testing import refuse_compute
from sidus.tools.spatial import label_matrix_from_geometries, mask_to_geom


class TestMaskToGeom:
    """A labels element becomes one exact pixel-footprint geometry per label in its frame."""

    def test_footprints_are_exact_when_chunked_or_in_memory(self, labels):
        """Labels split across chunks stay whole in geometry and pixel count, as in memory."""
        out = mask_to_geom(labels)
        in_memory = mask_to_geom(labels.compute())
        geometry = out.set_index("label").geometry

        assert out["label"].tolist() == in_memory["label"].tolist() == [1, 2, 3, 4]
        assert out.geometry.geom_equals(in_memory.geometry).all()
        assert shapely.is_valid(out.geometry).all()
        assert (out.geom_type == "Polygon").all()
        assert geometry[1].equals(shapely.box(0, 1, 3, 4).difference(shapely.box(1, 2, 2, 3)))
        assert geometry[2].equals(shapely.box(3, 3, 5, 5))
        assert not geometry[2].interiors
        assert geometry[3].equals(shapely.box(2, 5, 3, 6))
        assert geometry[4].equals(shapely.box(7, 5, 8, 6))
        assert mask_to_geom(labels, min_pixels=2)["label"].tolist() == [1, 2]

    @pytest.mark.parametrize("chunks", [(3, 7), (2, 2)], ids=["one-chunk", "ragged-chunks"])
    def test_footprints_are_valid_when_holes_touch_shell_at_corners(self, chunks):
        """A hole open at one corner stays a hole; pixels meeting at corners split parts."""
        rows = ["1110220", "1010202", "1100022"]
        raster = np.array([list(map(int, row)) for row in rows])
        ring = shapely.box(0, 0, 3, 3).difference(shapely.box(1, 1, 2, 2))
        boxes = [(4, 0, 6, 1), (4, 1, 5, 2), (6, 1, 7, 3), (5, 2, 6, 3)]

        out = mask_to_geom(Labels2DModel.parse(da.from_array(raster, chunks=chunks)))
        geometry = out.set_index("label").geometry

        assert shapely.is_valid(out.geometry).all()
        assert geometry[1].geom_type == "Polygon"
        assert geometry[1].equals(ring.difference(shapely.box(2, 2, 3, 3)))
        assert geometry[2].geom_type == "MultiPolygon"
        assert geometry[2].equals(shapely.union_all([shapely.box(*b) for b in boxes]))

    @pytest.mark.parametrize("labels", [(2, 3)], ids=["ragged-chunks"], indirect=True)
    @pytest.mark.parametrize(
        ("batch_size", "calls"),
        [(1, 9), (2, 5), (20, 1)],
        ids=["one-chunk-per-batch", "partial-last-batch", "all-chunks"],
    )
    def test_one_dask_call_per_batch_when_batched(self, labels, mocker, batch_size, calls):
        """Nine chunks take one dask call per batch, the last batch partial or whole."""
        spy = mocker.spy(dask, "compute")

        out = mask_to_geom(labels, batch_size=batch_size)

        assert out["label"].tolist() == [1, 2, 3, 4]
        assert spy.call_count == calls

    def test_zero_is_a_label_when_background_is_non_zero(self):
        """The chosen background gets no geometry and zero converts like any other label."""
        out = mask_to_geom(Labels2DModel.parse(np.array([[9, 0], [9, 9]])), background=9)

        assert out["label"].tolist() == [0]
        assert out.geometry.iloc[0].equals(shapely.box(1, 0, 2, 1))

    def test_every_pixel_is_a_label_when_background_is_outside_dtype(self):
        """A background no ``uint16`` pixel can hold excludes nothing; the boxes stay exact."""
        raster = np.array([[0, 65535], [0, 0]], dtype=np.uint16)

        out = mask_to_geom(Labels2DModel.parse(raster), background=-1)
        geometry = out.set_index("label").geometry

        assert out["label"].tolist() == [0, 65535]
        assert geometry[0].equals(shapely.box(0, 0, 2, 2).difference(shapely.box(1, 0, 2, 1)))
        assert geometry[65535].equals(shapely.box(1, 0, 2, 1))

    def test_empty_frame_keeps_columns_when_raster_is_all_background(self):
        """A background-only raster gives an empty frame that keeps its columns and crs."""
        labels = Labels2DModel.parse(da.zeros((4, 4), dtype=np.int32, chunks=2))

        out = mask_to_geom(labels, crs="EPSG:3857")

        assert list(out.columns) == ["label", "geometry"]
        assert out.empty
        assert out["label"].dtype == np.int32
        assert out.crs == "EPSG:3857"


class TestLabelMatrixFromGeometries:
    """A pixel takes a geometry's label exactly when its center lies inside the geometry."""

    def test_box_fills_exactly_its_pixels_when_edges_are_integer(self):
        """A three-by-three box fills nine pixels; the inferred shape ends at its edge."""
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(1, 1, 4, 4)])
        expected = np.zeros((5, 5), dtype=np.int32)
        expected[1:4, 1:4] = 1

        out = label_matrix_from_geometries(gdf, shape=(5, 5))

        np.testing.assert_array_equal(out.values, expected)
        assert label_matrix_from_geometries(gdf).shape == (4, 4)

    def test_hole_stays_background_when_center_lies_in_it(self):
        """The pixel whose center lies in the hole keeps the background value."""
        ring = shapely.box(0, 0, 3, 3).difference(shapely.box(1, 1, 2, 2))
        expected = np.ones((3, 3), dtype=np.int32)
        expected[1, 1] = 0

        out = label_matrix_from_geometries(gpd.GeoDataFrame(geometry=[ring]), shape=(3, 3))

        np.testing.assert_array_equal(out.values, expected)

    def test_only_strictly_inside_centers_fill_when_edges_are_half_integer(self):
        """Centers on the edges of a half-integer box stay background; four pixels fill."""
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(10.5, 10.5, 13.5, 13.5)])
        expected = np.zeros((15, 15), dtype=np.int32)
        expected[11:13, 11:13] = 1

        out = label_matrix_from_geometries(gdf, shape=(15, 15))

        np.testing.assert_array_equal(out.values, expected)

    @pytest.mark.parametrize(
        ("shell", "grid"),
        [
            (
                [(2.5, 0.5), (4.5, 2.5), (2.5, 4.5), (0.5, 2.5)],
                "00000 00100 01110 00100 00000",
            ),
            (
                [(0, 0), (2, 0), (2.5, 2.5), (3, 0), (5, 0), (5, 4), (0, 4)],
                "11011 11011 11011 11111",
            ),
        ],
        ids=["diamond-turning-and-pass-through", "reflex-notch-tip"],
    )
    def test_vertex_stays_background_when_it_lies_on_a_center(self, shell, grid):
        """Turning, pass-through, and reflex vertices on a pixel center leave it background."""
        expected = np.array([list(map(int, row)) for row in grid.split()])
        gdf = gpd.GeoDataFrame(geometry=[shapely.Polygon(shell)])

        out = label_matrix_from_geometries(gdf, shape=expected.shape)

        np.testing.assert_array_equal(out.values, expected)

    def test_fill_matches_geos_when_vertices_lie_on_centers(self, mocker):
        """Random half-integer polygons fill exactly the centers GEOS puts inside a part."""
        mocker.patch.object(SpatialCONST, "LABEL_TILE_SIZE", 6)
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[0:14, 0:14]
        hole = shapely.box(5.5, 5.5, 6.5, 6.5)
        for _ in range(60):
            geoms = []
            for _ in range(3):
                angles = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 12)))
                unit = np.c_[np.cos(angles), np.sin(angles)]
                rays = rng.uniform(1, 7, angles.size)[:, None] * unit
                geom = shapely.Polygon(np.round(2 * (6 + rays)) / 2)
                if not geom.is_valid:
                    continue
                if geom.contains(hole):
                    geom = geom.difference(hole)
                if rng.random() < 0.3:
                    corner = np.round(2 * rng.uniform(1, 9, 2)) / 2
                    box = shapely.box(*corner, *corner + 2)
                    geom = shapely.GeometryCollection([geom, box])
                geoms.append(geom)
            expected = np.zeros((14, 14), dtype=np.int32)
            for label, geom in enumerate(geoms, start=1):
                for part in shapely.get_parts(shapely.get_parts(geom)):
                    expected[shapely.contains_xy(part, xx + 0.5, yy + 0.5)] = label

            gdf = gpd.GeoDataFrame(geometry=geoms)
            out = label_matrix_from_geometries(gdf, shape=(14, 14))

            np.testing.assert_array_equal(out.values, expected)

    def test_only_polygon_parts_fill_when_geometries_are_mixed(self):
        """Lines and a point through centers fill nothing; a collection fills its polygon."""
        line = shapely.LineString([(0.5, 4.5), (4.5, 4.5)])
        gdf = gpd.GeoDataFrame(
            geometry=[
                shapely.LineString([(0.5, 0.5), (4.5, 4.5)]),
                shapely.LineString([(0.5, 3.5), (4.5, 3.5)]),
                shapely.Point(2.5, 2.5),
                shapely.GeometryCollection([shapely.box(1, 1, 3, 3), line]),
            ]
        )
        expected = np.zeros((5, 5), dtype=np.int32)
        expected[1:3, 1:3] = 4

        out = label_matrix_from_geometries(gdf, shape=(5, 5))

        np.testing.assert_array_equal(out.values, expected)

    @pytest.mark.parametrize("nested", [False, True], ids=["multipolygon", "in-collection"])
    def test_both_parts_fill_when_multipolygon_is_nested_or_not(self, nested):
        """Both parts fill, whether the multipolygon stands alone or sits in a collection."""
        geom = shapely.MultiPolygon([shapely.box(0, 0, 2, 1), shapely.box(3, 2, 4, 4)])
        if nested:
            geom = shapely.GeometryCollection([geom])
        expected = np.zeros((4, 5), dtype=np.int32)
        expected[0, :2] = expected[2:4, 3] = 1

        out = label_matrix_from_geometries(gpd.GeoDataFrame(geometry=[geom]), shape=(4, 5))

        np.testing.assert_array_equal(out.values, expected)

    @pytest.mark.parametrize(
        ("second", "row_4"),
        [
            ([(2, 2), (5, 2), (5, 5), (2, 5)], "0011100"),
            ([(2, 2), (5, 2), (5, 3.5), (6, 3.5), (6, 5), (2, 5)], "0011110"),
        ],
        ids=["boxes", "horizontal-edge-through-overlap"],
    )
    def test_collection_fills_union_when_its_polygons_overlap(self, second, row_4):
        """Overlapping polygons of one collection fill their union, center-line edge too."""
        grid = f"0000000 0111000 0111100 0111100 {row_4} 0000000"
        expected = np.array([list(map(int, row)) for row in grid.split()])
        geom = shapely.GeometryCollection([shapely.box(1, 1, 4, 4), shapely.Polygon(second)])

        out = label_matrix_from_geometries(gpd.GeoDataFrame(geometry=[geom]), shape=(6, 7))

        np.testing.assert_array_equal(out.values, expected)

    def test_later_row_wins_when_several_rows_overlap(self):
        """Each pixel of a raster row covered by several rows takes the label of the latest."""
        boxes = [(2, 0, 6, 1), (0, 0, 4, 1), (3, 0, 5, 1)]
        gdf = gpd.GeoDataFrame({"cell": [7, 8, 9]}, geometry=[shapely.box(*b) for b in boxes])

        out = label_matrix_from_geometries(gdf, label_col="cell", shape=(1, 7))

        np.testing.assert_array_equal(out.values, [[8, 8, 8, 9, 9, 7, 0]])

    def test_later_row_wins_when_edge_runs_through_centers(self):
        """Centers on a horizontal edge stay free, and the later row wins beside them."""
        notched = shapely.Polygon([(0, 1.5), (3, 1.5), (3, 0), (6, 0), (6, 3), (0, 3)])
        geometry = [shapely.box(0, 1, 2, 2), notched, shapely.box(2, 1, 5, 2)]
        gdf = gpd.GeoDataFrame({"cell": [5, 7, 9]}, geometry=geometry)
        expected = [[0, 0, 0, 7, 7, 7], [5, 5, 9, 9, 9, 7], [7, 7, 7, 7, 7, 7]]

        out = label_matrix_from_geometries(gdf, label_col="cell", shape=(3, 6))

        np.testing.assert_array_equal(out.values, expected)

    def test_touching_rows_fill_as_alone_when_none_overlap(self):
        """Touching, non-overlapping rows leave a shared edge's centers to neither row."""
        geometry = [
            shapely.Polygon([(0, 0), (4, 0), (0, 4)]),
            shapely.Polygon([(4, 0), (4, 4), (0, 4)]),
            shapely.box(4, 0, 8, 4).difference(shapely.box(5, 1, 7, 3)),
            shapely.Polygon([(6, 1.2), (6.8, 2), (6, 2.8), (5.2, 2)]),
        ]
        gdf = gpd.GeoDataFrame({"cell": [3, 5, 6, 8]}, geometry=geometry)
        grid = "333066660 330560060 305560060 055566660 000000000"
        expected = np.array([list(map(int, row)) for row in grid.split()])

        out = label_matrix_from_geometries(gdf, label_col="cell", shape=(5, 9))

        np.testing.assert_array_equal(out.values, expected)

    def test_fill_is_clipped_when_geometry_leaves_shape(self):
        """Geometry past every grid edge fills only the pixels inside the requested shape."""
        boxes = [(-2, -2, 2, 10), (20, 20, 21, 21)]
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(*b) for b in boxes])
        expected = np.zeros((3, 4), dtype=np.int32)
        expected[:, :2] = 1

        out = label_matrix_from_geometries(gdf, shape=(3, 4))

        np.testing.assert_array_equal(out.values, expected)

    @pytest.mark.parametrize(
        ("buffer_size", "radius"),
        [(1.2, 0.4), (None, 1.2)],
        ids=["buffer-size-over-radius", "radius-column"],
    )
    def test_point_fills_its_buffer_when_size_or_radius_given(self, buffer_size, radius):
        """A point grows by ``buffer_size``, or by its ``radius`` column when none is given."""
        gdf = gpd.GeoDataFrame({"radius": [radius]}, geometry=[shapely.Point(2.5, 2.5)])
        expected = np.zeros((5, 5), dtype=np.int32)
        expected[2, 1:4] = expected[1:4, 2] = 1

        out = label_matrix_from_geometries(gdf, buffer_size=buffer_size, shape=(5, 5))

        np.testing.assert_array_equal(out.values, expected)

    def test_output_carries_frame_or_identity_when_coordinate_system_given(self):
        """The labels image keeps the frame's transformations, or maps into a given system."""
        scale = Scale([2.0, 2.0], axes=("x", "y"))
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1)])
        shapes = ShapesModel.parse(gdf, transformations={"global": scale})
        expected = np.zeros((3, 3), dtype=np.int32)
        expected[:2, :2] = 1

        out = label_matrix_from_geometries(shapes, shape=(2, 3), dtype=np.uint16)
        mapped = label_matrix_from_geometries(shapes, coordinate_system="global", shape=(3, 3))

        Labels2DModel.validate(out)
        assert out.dtype == np.uint16
        np.testing.assert_array_equal(out.y, [0.5, 1.5])
        np.testing.assert_array_equal(out.x, [0.5, 1.5, 2.5])
        assert get_transformation(out, get_all=True) == {"global": scale}
        np.testing.assert_array_equal(mapped.values, expected)
        assert get_transformation(mapped, get_all=True) == {"global": Identity()}

    @pytest.mark.parametrize(
        ("origin", "spacing", "scale", "bounds", "rows", "cols"),
        [
            ((0.5, 0.5), 1, 1, (1, 1, 4, 3), (1, 3), (1, 4)),
            ((2.25, 3.75), 1, 1, (5, 4, 8, 6), (2, 4), (2, 5)),
            ((1, 1), 2, 1, (2, 2, 7, 6), (1, 3), (1, 3)),
            ((0.5, 0.5), 1, 2, (1, 1, 3, 2), (2, 4), (2, 6)),
        ],
        ids=["plain-grid", "translated", "spacing-two", "scaled-shapes"],
    )
    def test_box_fills_image_pixels_when_image_given(
        self, origin, spacing, scale, bounds, rows, cols
    ):
        """A box fills the image pixels whose centers it covers; the labels map onto them."""
        y, x = (o + spacing * np.arange(n) for o, n in zip(origin, (4, 6), strict=True))
        image = Image2DModel.parse(np.zeros((1, 4, 6)), dims=("c", "y", "x"))
        image = image.assign_coords(y=y, x=x)
        to_global = {"global": Scale([scale, scale], axes=("x", "y"))}
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(*bounds)])
        shapes = ShapesModel.parse(gdf, transformations=to_global)
        expected = np.zeros((4, 6), dtype=np.int32)
        expected[slice(*rows), slice(*cols)] = 1

        out = label_matrix_from_geometries(shapes, coordinate_system="global", image=image)
        affine = get_transformation(out, "global").to_affine_matrix(("x", "y"), ("x", "y"))
        ix, iy = [0, -1, 0], [0, 0, -1]
        mapped = affine @ [out.x.values[ix], out.y.values[iy], np.ones(3)]

        Labels2DModel.validate(out)
        np.testing.assert_array_equal(out.values, expected)
        np.testing.assert_allclose(mapped[:2], [image.x.values[ix], image.y.values[iy]])

    def test_labels_follow_shapes_frame_when_image_given_without_coordinate_system(self):
        """An image in the shapes' frame sets the grid; the labels keep their transform."""
        image = Image2DModel.parse(np.zeros((1, 3, 4)), dims=("c", "y", "x"))
        to_global = {"global": Scale([2, 2], axes=("x", "y"))}
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(1, 1, 3, 2)])
        shapes = ShapesModel.parse(gdf, transformations=to_global)
        expected = np.zeros((3, 4), dtype=np.int32)
        expected[1, 1:3] = 1

        out = label_matrix_from_geometries(shapes, image=image)
        affine = get_transformation(out, "global").to_affine_matrix(("x", "y"), ("x", "y"))
        ix, iy = [0, -1, 0], [0, 0, -1]
        mapped = affine @ [out.x.values[ix], out.y.values[iy], np.ones(3)]

        np.testing.assert_array_equal(out.values, expected)
        np.testing.assert_allclose(mapped[:2], [[1, 7, 1], [1, 1, 5]])

    def test_raises_when_label_does_not_fit_dtype(self):
        """A label past the ``dtype`` range raises rather than wrapping."""
        gdf = gpd.GeoDataFrame({"cell": [300]}, geometry=[shapely.box(0, 0, 1, 1)])

        with pytest.raises(LabelDtypeRangeError, match="does not fit"):
            label_matrix_from_geometries(gdf, label_col="cell", dtype=np.uint8)

    def test_raises_when_frame_is_empty_without_shape(self):
        """An empty frame has no extent, so the output shape must be given."""
        with pytest.raises(RasterShapeUndefinedError, match="give `shape`"):
            label_matrix_from_geometries(gpd.GeoDataFrame(geometry=[]))

    def test_raises_when_shape_and_image_both_given(self):
        """``image`` sets the raster shape, so a ``shape`` beside it is refused."""
        image = Image2DModel.parse(np.zeros((1, 2, 2)), dims=("c", "y", "x"))
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1)])

        with pytest.raises(SidusValueError, match="not both"):
            label_matrix_from_geometries(gdf, shape=(2, 2), image=image)

    def test_raises_when_image_is_placed_by_its_transformation(self):
        """A stored image placed by a translation, not by its coordinates, is refused."""
        translation = {"global": Translation([3, 2], axes=("x", "y"))}
        image = Image2DModel.parse(np.zeros((1, 2, 2)), transformations=translation)
        shapes = ShapesModel.parse(gpd.GeoDataFrame(geometry=[shapely.box(3, 2, 4, 3)]))

        with pytest.raises(SidusValueError, match="must carry an Identity"):
            label_matrix_from_geometries(shapes, coordinate_system="global", image=image)

    def test_source_raster_returns_when_round_tripped_through_mask_to_geom(self, labels):
        """Vectorizing a labels element and rasterizing it at its shape gives it back."""
        gdf = mask_to_geom(labels)

        out = label_matrix_from_geometries(gdf, label_col="label", shape=labels.shape)

        np.testing.assert_array_equal(out.values, labels.values)

    def test_later_row_wins_lazily_when_rows_span_tile_edges(self, mocker):
        """Overlapping rows across ragged tiles resolve to the later row, without computing."""
        mocker.patch.object(SpatialCONST, "LABEL_TILE_SIZE", 4)
        boxes = [(0, 0, 6, 6), (2, 2, 8, 8)]
        gdf = gpd.GeoDataFrame({"cell": [7, 9]}, geometry=[shapely.box(*b) for b in boxes])
        expected = np.zeros((10, 9), dtype=np.int32)
        expected[:6, :6] = 7
        expected[2:8, 2:8] = 9

        with dask.config.set(scheduler=refuse_compute):
            out = label_matrix_from_geometries(gdf, label_col="cell", shape=(10, 9))

        assert isinstance(out.data, da.Array)
        assert out.data.chunks == ((4, 4, 2), (4, 4, 1))
        np.testing.assert_array_equal(out.values, expected)
