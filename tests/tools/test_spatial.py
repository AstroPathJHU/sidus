"""Tests for `sidus.tools.spatial`."""

import dask.array as da
import numpy as np
import pytest
import shapely
from spatialdata.models import Labels2DModel
from xarray import DataArray

from sidus.logging.exceptions import ChunkBatchSizeError
from sidus.tools.spatial import _mask_to_geometry, label_bounds, labels_to_gdf


@pytest.fixture(
    params=[(6, 8), (4, 4), (2, 3)], ids=["one-chunk", "four-chunks", "ragged-chunks"]
)
def labels(request: pytest.FixtureRequest) -> DataArray:
    """A 6x8 labels raster: a ring (1), a square across chunk edges (2), two pixels (3, 4)."""
    raster = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 2, 2, 0, 0, 0],
            [0, 0, 0, 2, 2, 0, 0, 0],
            [0, 0, 3, 0, 0, 0, 0, 4],
        ],
        dtype=np.int32,
    )
    return Labels2DModel.parse(da.from_array(raster, chunks=request.param))


class TestMaskToGeometry:
    """A boolean mask becomes the exact footprint of its pixels."""

    @pytest.mark.parametrize(
        ("mask", "offset", "expected"),
        [
            ([[0, 1, 1, 0]], (0, 0), (0.5, -0.5, 2.5, 0.5)),
            ([[1]], (10, 20), (9.5, 19.5, 10.5, 20.5)),
        ],
        ids=["one-run", "offset"],
    )
    def test_footprint_extends_half_a_pixel_around_centers(self, mask, offset, expected):
        """A run spans half a pixel beyond its first and last centers, moved by the offset."""
        geometry = _mask_to_geometry(
            np.array(mask, dtype=bool), xoff=offset[0], yoff=offset[1]
        )

        assert geometry.equals(shapely.box(*expected))

    def test_footprint_keeps_a_hole_when_mask_is_a_ring(self):
        """A ring of pixels is one polygon with one interior and the area of its eight pixels."""
        ring = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)

        geometry = _mask_to_geometry(ring)

        assert geometry.geom_type == "Polygon"
        assert len(geometry.interiors) == 1
        assert geometry.area == 8.0

    def test_footprint_splits_when_pixels_touch_only_at_corners(self):
        """Diagonal neighbours share a vertex, never an edge, so they stay separate parts."""
        geometry = _mask_to_geometry(np.eye(2, dtype=bool))

        assert geometry.geom_type == "MultiPolygon"
        assert len(geometry.geoms) == 2

    def test_returns_none_when_mask_is_empty(self):
        """A mask with no foreground has no footprint."""
        assert _mask_to_geometry(np.zeros((2, 2), dtype=bool)) is None


class TestLabelBounds:
    """Per-label pixel counts and bounding boxes are global across chunks."""

    @pytest.mark.parametrize("batch_size", [1, 8], ids=["one-chunk-per-batch", "all-chunks"])
    def test_bounds_are_global_when_labels_span_chunks(self, labels, batch_size):
        """Counts and (y0, x0, y1, x1) boxes match the whole raster for every batch size."""
        expected = {
            1: (8, 1, 0, 4, 3),
            2: (4, 3, 3, 5, 5),
            3: (1, 5, 2, 6, 3),
            4: (1, 5, 7, 6, 8),
        }

        assert label_bounds(labels, batch_size=batch_size) == expected

    def test_background_is_excluded_when_given(self, labels):
        """The background label is skipped and zero is counted like any other label."""
        bounds = label_bounds(labels, background=2)

        assert 2 not in bounds
        assert bounds[0] == (34, 0, 0, 6, 8)

    def test_returns_empty_when_raster_is_all_background(self):
        """A raster holding only the background label has no bounds."""
        assert not label_bounds(da.zeros((4, 4), dtype=np.int32, chunks=2))

    def test_raises_when_batch_size_is_not_positive(self, labels):
        """A batch of zero chunks would silently visit nothing, so it is refused."""
        with pytest.raises(ChunkBatchSizeError, match="must be positive"):
            label_bounds(labels, batch_size=0)


class TestLabelsToGdf:
    """A labels raster becomes one exact pixel-footprint geometry per label."""

    def test_footprints_are_exact_when_labels_span_chunks(self, labels):
        """Each label is one geometry covering exactly its pixels, whichever chunks hold them."""
        out = labels_to_gdf(labels).set_index("label").geometry
        ring = shapely.box(-0.5, 0.5, 2.5, 3.5).difference(shapely.box(0.5, 1.5, 1.5, 2.5))

        assert sorted(out.index) == [1, 2, 3, 4]
        assert out[1].equals(ring)
        assert out[2].equals(shapely.box(2.5, 2.5, 4.5, 4.5))
        assert out[3].equals(shapely.box(1.5, 4.5, 2.5, 5.5))
        assert out[4].equals(shapely.box(6.5, 4.5, 7.5, 5.5))

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [({"min_pixels": 2}, [1, 2]), ({"min_area": 5}, [1])],
        ids=["min-pixels", "min-area"],
    )
    def test_small_labels_are_dropped_when_below_the_minimum(self, labels, kwargs, expected):
        """Labels with fewer pixels than the minimum, by count or by area, are left out."""
        assert sorted(labels_to_gdf(labels, **kwargs)["label"]) == expected

    def test_converts_the_same_when_raster_is_in_memory(self, labels):
        """A numpy-backed raster converts like a chunked one, as one chunk."""
        out = labels_to_gdf(labels.compute())

        assert sorted(out["label"]) == [1, 2, 3, 4]
        assert out.geometry.area.sum() == 14.0

    def test_returns_an_empty_frame_when_raster_is_all_background(self):
        """A background-only raster gives an empty frame that still carries its columns and crs."""
        out = labels_to_gdf(da.zeros((4, 4), dtype=np.int32, chunks=2), crs="EPSG:3857")

        assert list(out.columns) == ["label", "geometry"]
        assert out.empty
        assert out.crs == "EPSG:3857"
