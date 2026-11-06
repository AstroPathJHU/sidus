"""Tests for `sidus.tools.spatial`."""

import dask
import dask.array as da
import geopandas as gpd
import numpy as np
import pytest
import shapely
from spatialdata.models import Labels2DModel, ShapesModel
from spatialdata.transformations import Identity, Scale, get_transformation

from sidus.logging.exceptions import LabelDtypeRangeError, RasterShapeUndefinedError
from sidus.shared._constants import SpatialCONST
from sidus.testing import refuse_compute
from sidus.tools.spatial import label_matrix_from_geometries, mask_to_geom


class TestMaskToGeom:
    """A labels element becomes one exact pixel-footprint geometry per label in its frame."""

    @pytest.mark.parametrize("in_memory", [False, True], ids=["dask", "in-memory"])
    def test_footprints_are_exact_whichever_way_raster_is_held(self, labels, in_memory):
        """Every chunking and the in-memory raster give the same sorted, integer-edged frame."""
        out = mask_to_geom(labels.compute() if in_memory else labels)
        geometry = out.set_index("label").geometry

        assert out["label"].tolist() == [1, 2, 3, 4]
        assert (out.geom_type == "Polygon").all()
        assert len(geometry[1].interiors) == 1
        assert geometry[1].area == 8.0
        assert geometry[1].equals(shapely.box(0, 1, 3, 4).difference(shapely.box(1, 2, 2, 3)))
        assert geometry[2].equals(shapely.box(3, 3, 5, 5))
        assert geometry[3].equals(shapely.box(2, 5, 3, 6))
        assert geometry[4].equals(shapely.box(7, 5, 8, 6))

    def test_label_is_multipart_when_pixels_touch_only_at_corners(self):
        """Diagonal pixels share a vertex, never an edge, so they stay separate parts."""
        out = mask_to_geom(Labels2DModel.parse(np.array([[1, 0, 2], [0, 1, 2]])))
        geometry = out.set_index("label").geometry

        assert geometry[1].geom_type == "MultiPolygon"
        assert len(geometry[1].geoms) == 2
        assert geometry[2].equals(shapely.box(2, 0, 3, 2))

    @pytest.mark.parametrize("chunks", [(3, 7), (2, 2)], ids=["one-chunk", "ragged-chunks"])
    def test_footprints_are_valid_when_holes_touch_the_shell_at_corners(self, chunks):
        """A hole open at one corner stays a hole and a hole closed by corners splits parts."""
        raster = np.array(
            [[1, 1, 1, 0, 2, 2, 0], [1, 0, 1, 0, 2, 0, 2], [1, 1, 0, 0, 0, 2, 2]]
        )
        out = mask_to_geom(Labels2DModel.parse(da.from_array(raster, chunks=chunks)))
        geometry = out.set_index("label").geometry

        assert shapely.is_valid(out.geometry).all()
        assert geometry[1].geom_type == "Polygon"
        assert geometry[1].equals(
            shapely.box(0, 0, 3, 3)
            .difference(shapely.box(1, 1, 2, 2))
            .difference(shapely.box(2, 2, 3, 3))
        )
        assert geometry[2].geom_type == "MultiPolygon"
        assert len(geometry[2].geoms) == 2
        assert geometry[2].area == 6.0
        assert geometry[2].equals(
            shapely.union_all(
                [
                    shapely.box(4, 0, 6, 1),
                    shapely.box(4, 1, 5, 2),
                    shapely.box(6, 1, 7, 3),
                    shapely.box(5, 2, 6, 3),
                ]
            )
        )

    def test_label_crossing_chunk_edges_is_one_valid_polygon_without_seam(self, labels):
        """Pieces from every chunk dissolve into one valid polygon with only its outer edge."""
        out = mask_to_geom(labels)
        square = out.set_index("label").geometry[2]

        assert shapely.is_valid(out.geometry).all()
        assert square.geom_type == "Polygon"
        assert not square.interiors
        assert square.boundary.length == 8.0

    @pytest.mark.parametrize("labels", [(2, 3)], ids=["ragged-chunks"], indirect=True)
    @pytest.mark.parametrize(
        ("batch_size", "n_computes"), [(1, 9), (2, 5), (4, 3), (9, 1), (20, 1)]
    )
    def test_chunk_results_are_gathered_batch_size_at_a_time(
        self, labels, mocker, batch_size, n_computes
    ):
        """Nine chunks take one dask call per batch."""
        spy = mocker.spy(dask, "compute")

        out = mask_to_geom(labels, batch_size=batch_size)

        assert out["label"].tolist() == [1, 2, 3, 4]
        assert spy.call_count == n_computes

    def test_small_labels_are_dropped_when_below_min_pixels(self, labels):
        """Labels holding fewer pixels than ``min_pixels`` are left out."""
        assert mask_to_geom(labels, min_pixels=2)["label"].tolist() == [1, 2]

    def test_zero_is_a_label_when_background_is_non_zero(self):
        """The chosen background gets no geometry and zero converts like any other label."""
        out = mask_to_geom(Labels2DModel.parse(np.array([[9, 0], [9, 9]])), background=9)

        assert out["label"].tolist() == [0]
        assert out.geometry.iloc[0].equals(shapely.box(1, 0, 2, 1))

    def test_background_outside_raster_dtype_leaves_every_pixel_a_label(self):
        """A background no ``uint16`` pixel can hold excludes nothing and the boxes stay exact."""
        raster = np.array([[0, 65535], [0, 0]], dtype=np.uint16)

        out = mask_to_geom(Labels2DModel.parse(raster), background=-1)
        geometry = out.set_index("label").geometry

        assert out["label"].tolist() == [0, 65535]
        assert geometry[0].equals(shapely.box(0, 0, 2, 2).difference(shapely.box(1, 0, 2, 1)))
        assert geometry[65535].equals(shapely.box(1, 0, 2, 1))

    def test_returns_an_empty_frame_when_raster_is_all_background(self):
        """A background-only raster gives an empty frame that still carries its columns and crs."""
        labels = Labels2DModel.parse(da.zeros((4, 4), dtype=np.int32, chunks=2))

        out = mask_to_geom(labels, crs="EPSG:3857")

        assert list(out.columns) == ["label", "geometry"]
        assert out.empty
        assert out["label"].dtype == np.int32
        assert out.crs == "EPSG:3857"


class TestLabelMatrixFromGeometries:
    """A pixel takes a geometry's label exactly when its center lies inside the geometry."""

    def test_integer_edged_box_fills_exactly_its_pixels(self):
        """A three-by-three footprint fills nine pixels, and the inferred shape ends at its edge."""
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(1, 1, 4, 4)])
        expected = np.zeros((5, 5), dtype=np.int32)
        expected[1:4, 1:4] = 1

        out = label_matrix_from_geometries(gdf, shape=(5, 5))

        np.testing.assert_array_equal(out.values, expected)
        assert label_matrix_from_geometries(gdf).shape == (4, 4)

    def test_hole_pixels_stay_background(self):
        """The pixel whose center lies in the hole keeps the background value."""
        ring = shapely.box(0, 0, 3, 3).difference(shapely.box(1, 1, 2, 2))
        expected = np.ones((3, 3), dtype=np.int32)
        expected[1, 1] = 0

        out = label_matrix_from_geometries(gpd.GeoDataFrame(geometry=[ring]), shape=(3, 3))

        np.testing.assert_array_equal(out.values, expected)

    def test_later_row_wins_where_geometries_overlap(self):
        """Overlapping pixels take the label of the later row."""
        gdf = gpd.GeoDataFrame(
            {"cell": [7, 9]}, geometry=[shapely.box(0, 0, 2, 1), shapely.box(1, 0, 3, 1)]
        )

        out = label_matrix_from_geometries(gdf, label_col="cell", shape=(1, 3))

        np.testing.assert_array_equal(out.values, [[7, 9, 9]])

    def test_geometry_outside_shape_is_clipped(self):
        """Geometry past every grid edge fills only the pixels inside the requested shape."""
        gdf = gpd.GeoDataFrame(
            geometry=[shapely.box(-2, -2, 2, 10), shapely.box(20, 20, 21, 21)]
        )
        expected = np.zeros((3, 4), dtype=np.int32)
        expected[:, :2] = 1

        out = label_matrix_from_geometries(gdf, shape=(3, 4))

        np.testing.assert_array_equal(out.values, expected)

    @pytest.mark.parametrize(
        ("buffer_size", "radius"),
        [(1.2, 0.4), (None, 1.2)],
        ids=["buffer-size-over-radius", "radius-column"],
    )
    def test_points_are_buffered_before_filling(self, buffer_size, radius):
        """A point grows by ``buffer_size``, or by its ``radius`` column when none is given."""
        gdf = gpd.GeoDataFrame({"radius": [radius]}, geometry=[shapely.Point(2.5, 2.5)])
        expected = np.zeros((5, 5), dtype=np.int32)
        expected[2, 1:4] = expected[1:4, 2] = 1

        out = label_matrix_from_geometries(gdf, buffer_size=buffer_size, shape=(5, 5))

        np.testing.assert_array_equal(out.values, expected)

    def test_output_is_a_labels_image_carrying_the_frame_transformations(self):
        """The output has pixel-center coordinates and the shapes element's transformations."""
        scale = Scale([2.0, 2.0], axes=("x", "y"))
        shapes = ShapesModel.parse(
            gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1)]),
            transformations={"global": scale},
        )

        out = label_matrix_from_geometries(shapes, shape=(2, 3), dtype=np.uint16)

        Labels2DModel.validate(out)
        assert out.dtype == np.uint16
        np.testing.assert_array_equal(out.y, [0.5, 1.5])
        np.testing.assert_array_equal(out.x, [0.5, 1.5, 2.5])
        assert get_transformation(out, get_all=True) == {"global": scale}

    def test_output_in_a_coordinate_system_carries_an_identity_to_it(self):
        """Geometries mapped into ``global`` fill the scaled pixels; the output is an identity."""
        shapes = ShapesModel.parse(
            gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1)]),
            transformations={"global": Scale([2.0, 2.0], axes=("x", "y"))},
        )
        expected = np.zeros((3, 3), dtype=np.int32)
        expected[:2, :2] = 1

        out = label_matrix_from_geometries(shapes, coordinate_system="global", shape=(3, 3))

        np.testing.assert_array_equal(out.values, expected)
        assert get_transformation(out, get_all=True) == {"global": Identity()}

    def test_rejects_labels_that_do_not_fit_dtype(self):
        """A label past the ``dtype`` range raises rather than wrapping."""
        gdf = gpd.GeoDataFrame({"cell": [300]}, geometry=[shapely.box(0, 0, 1, 1)])

        with pytest.raises(LabelDtypeRangeError, match="does not fit"):
            label_matrix_from_geometries(gdf, label_col="cell", dtype=np.uint8)

    def test_rejects_an_empty_frame_without_shape(self):
        """An empty frame has no extent, so the output shape must be given."""
        with pytest.raises(RasterShapeUndefinedError, match="give `shape`"):
            label_matrix_from_geometries(gpd.GeoDataFrame(geometry=[]))

    def test_round_trip_through_mask_to_geom_returns_the_source_raster(self, labels):
        """Vectorizing a labels element and rasterizing it at its shape gives it back exactly."""
        out = label_matrix_from_geometries(
            mask_to_geom(labels), label_col="label", shape=labels.shape
        )

        np.testing.assert_array_equal(out.values, labels.values)

    def test_geometry_spanning_tile_edges_fills_one_lazy_block_per_tile(self, monkeypatch):
        """A box across tile edges fills its pixels, and nothing computes before ``.values``."""
        monkeypatch.setattr(SpatialCONST, "LABEL_TILE_SIZE", 4)
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(1, 1, 7, 9)])
        expected = np.zeros((10, 5), dtype=np.int32)
        expected[1:9, 1:5] = 1

        with dask.config.set(scheduler=refuse_compute):
            out = label_matrix_from_geometries(gdf, shape=(10, 5))

        assert isinstance(out.data, da.Array)
        assert out.data.chunks == ((4, 4, 2), (4, 1))
        np.testing.assert_array_equal(out.values, expected)

    def test_later_row_wins_on_both_sides_of_a_tile_edge(self, monkeypatch):
        """Two overlapping rows spanning both tile edges resolve to the later row in every tile."""
        monkeypatch.setattr(SpatialCONST, "LABEL_TILE_SIZE", 4)
        gdf = gpd.GeoDataFrame(
            {"cell": [7, 9]}, geometry=[shapely.box(0, 0, 6, 6), shapely.box(2, 2, 8, 8)]
        )
        expected = np.zeros((8, 8), dtype=np.int32)
        expected[:6, :6] = 7
        expected[2:, 2:] = 9

        out = label_matrix_from_geometries(gdf, label_col="cell", shape=(8, 8))

        np.testing.assert_array_equal(out.values, expected)

    def test_point_tests_cover_only_bounding_box_pixels_in_reached_tiles(
        self, monkeypatch, mocker
    ):
        """A box in two of four tiles tests its two pixels per tile; empty tiles test none.

        Pins the work bound of ticket 05: only bounding-box pixels in reached tiles are tested.
        """
        monkeypatch.setattr(SpatialCONST, "LABEL_TILE_SIZE", 4)
        spy = mocker.spy(shapely, "contains_xy")
        gdf = gpd.GeoDataFrame(geometry=[shapely.box(2, 2, 6, 3)])
        expected = np.zeros((8, 8), dtype=np.int32)
        expected[2, 2:6] = 1

        out = label_matrix_from_geometries(gdf, shape=(8, 8))

        np.testing.assert_array_equal(out.values, expected)
        assert [call.args[1].size for call in spy.call_args_list] == [2, 2]
