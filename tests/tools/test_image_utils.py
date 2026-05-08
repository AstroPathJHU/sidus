"""
tests for image utilities
"""

import numpy as np
import pytest

from sidus.tools import image_utils as iu


class TestMaskBbox:
    """Tests for `iu.mask_bbox`."""

    def test_mask_bbox(self):
        """Test mask_bbox with various mask scenarios."""
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:8, 3:9] = True
        bbox = iu.mask_bbox(mask)
        assert bbox == (2, 3, 8, 9)

    def test_mask_bbox_empty(self):
        """Test mask_bbox with an empty mask."""
        mask = np.zeros((5, 5), dtype=bool)
        bbox = iu.mask_bbox(mask)
        assert bbox is None

    def test_mask_bbox_single_pixel(self):
        """Test mask_bbox with one pixel mask."""
        mask = np.zeros((5, 5), dtype=bool)
        mask[3, 4] = True
        bbox = iu.mask_bbox(mask)
        assert bbox == (3, 4, 4, 5)

    def test_mask_bbox_full(self):
        """Test mask_bbox with a full mask."""
        mask = np.ones((4, 6), dtype=bool)
        bbox = iu.mask_bbox(mask)
        assert bbox == (0, 0, 4, 6)


class TestGetImageMask:
    """Tests for `iu.get_image_mask`."""

    def test_get_image_mask(self):
        """Test get_image_mask with thresholding and kernel size."""
        img = np.zeros((10, 10), dtype=np.float32)
        img[2:8, 3:9] = 1.0
        mask = iu.get_image_mask(img, threshold=0.5)
        assert mask.shape == img.shape
        assert mask.dtype == np.uint8
        assert mask[2:8, 3:9].max() == 1

    def test_get_image_mask_all_below_threshold(self):
        """Test get_image_mask when all pixels are below threshold."""

        img = np.full((5, 5), 0.2, dtype=np.float32)
        mask = iu.get_image_mask(img, threshold=0.5)
        assert np.all(mask == 0)

    def test_get_image_mask_all_above_threshold(self):
        """Test get_image_mask when all pixels are above threshold."""

        img = np.full((6, 6), 1.0, dtype=np.float32)
        mask = iu.get_image_mask(
            img,
            threshold=0.5,
            image_polarity="dark",
            size_filter=None,
        )
        assert np.all(mask == 1)

        img = np.zeros((10, 10), dtype=np.float32)
        img[4:6, 4:6] = 1.0
        mask = iu.get_image_mask(
            img,
            threshold=0.5,
            kernel_size=3,
            image_polarity="dark",
            size_filter=None,
        )
        assert mask.shape == img.shape
        assert mask[4:6, 4:6].max() == 1


class TestRescaleImage:
    """Tests for `iu.rescale_image`."""

    def _get_test_image(self):
        """Helper to create a test image."""
        img = np.zeros((12, 24), dtype=np.uint8)
        img[3:9, 6:18] = 1
        return img

    def test_rescale_image_preserves_foreground_shape(self):
        """Test that rescale_image preserves the shape after scaling."""
        img = self._get_test_image()
        # Downscale by 0.5
        out = iu.rescale_image(img, input_scale=1.0, output_scale=2.0)
        # The foreground region should shrink proportionally
        rows = np.any(out, axis=1)
        cols = np.any(out, axis=0)
        #
        ymin = rows.argmax()
        ymax = len(rows) - rows[::-1].argmax()
        xmin = cols.argmax()
        xmax = len(cols) - cols[::-1].argmax()
        # Expect roughly half the size
        assert (ymax - ymin) == 3
        assert (xmax - xmin) == 6

    def test_rescale_image_upscale(self):
        """Test that rescale_image correctly upscales the image."""
        img = self._get_test_image()
        # upscale by 0.5
        out = iu.rescale_image(img, input_scale=1.0, output_scale=0.5)
        # The foreground region should shrink proportionally
        rows = np.any(out, axis=1)
        cols = np.any(out, axis=0)
        #
        ymin = rows.argmax()
        ymax = len(rows) - rows[::-1].argmax()
        xmin = cols.argmax()
        xmax = len(cols) - cols[::-1].argmax()
        # Expect roughly half the size
        assert (ymax - ymin) == 12
        assert (xmax - xmin) == 24


class TestWeights:
    """Tests for windowing/weighting utilities."""

    def test_cosine_weights(self):
        """Test `iu.raised_cosine_weights`."""
        # uniform shape and no border input
        s = (2048, 2048)
        wt = iu.raised_cosine_weights(s)
        assert wt.shape == s
        assert wt.max() <= 1.0

    def test_cosine_weights_non_uniform(self):
        """Test with non-uniform shape"""
        s = (16, 1024)
        wt = iu.raised_cosine_weights(s)
        assert wt.shape == s

    def test_cosine_weights_non_uniform_with_border(self):
        """Test with non-uniform shape and border"""
        s = (16, 1024)
        wt = iu.raised_cosine_weights(s, (8, 128))
        assert wt.shape == s

    def test_cosine_weights_non_uniform_with_scalar_border(self):
        """Test with non-uniform shape and scalar border"""
        s = (16, 1024)
        with pytest.raises(ValueError):
            _ = iu.raised_cosine_weights(s, 10)

    def test_cosine_weights_non_uniform_with_float_border(self):
        """Test with non-uniform shape and float border"""
        s = (16, 1024)
        # test with float border
        wt = iu.raised_cosine_weights(s, 0.1)
        assert wt.shape == s

    def test_distance_weights(self):
        """Test `iu.distance_weights`."""
        # uniform shape and no border input
        s = (2048, 2048)
        wt = iu.distance_weights(s)
        assert wt.shape == s
        assert wt.max() <= 1.0

    def test_distance_weights_non_uniform(self):
        """Test with non-uniform shape"""
        s = (16, 1024)
        wt = iu.distance_weights(s)
        assert wt.shape == s

    def test_distance_weights_non_uniform_with_border(self):
        """Test with non-uniform shape and border"""
        s = (16, 1024)
        wt = iu.distance_weights(s, (8, 128))
        assert wt.shape == s

    def test_distance_weights_non_uniform_with_scalar_border(self):
        """Test with non-uniform shape and scalar border"""
        s = (16, 1024)
        with pytest.raises(ValueError):
            _ = iu.distance_weights(s, 10)

    def test_distance_weights_non_uniform_with_float_border(self):
        """Test with non-uniform shape and float border"""
        s = (16, 1024)
        wt = iu.distance_weights(s, 0.1)
        assert wt.shape == s


class TestCoverage:
    """Tests for integral-image based coverage utilities."""

    def test_rect_sum_and_compute_coverage_basic(self):
        """Test rect_sum and compute_coverage with simple ranges."""
        # Create a simple mask and its integral image
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:4, 2:5] = 1
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        # Test rect_sum for a known rectangle
        y0, x0, y1, x1 = 1, 2, 4, 5
        expected_sum = mask[y0:y1, x0:x1].sum()
        actual_sum = iu.rect_sum(s, y0, x0, y1, x1)
        assert actual_sum == expected_sum

        # Test compute_coverage for a single region
        sy = np.array([1])
        sx = np.array([2])
        ty = np.array([4])
        tx = np.array([5])
        coverage = iu.compute_coverage(s, sy, sx, ty, tx)
        assert coverage.shape == (1,)
        assert np.isclose(coverage[0], 1.0)

    def test_rect_sum_and_compute_coverage_vectorized(self):
        """Test rect_sum and compute_coverage for multiple regions."""
        mask = np.ones((6, 6), dtype=np.uint8)
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        starts = np.array([[0, 0], [2, 2]])
        stops = np.array([[3, 3], [6, 6]])
        expected_sums = [mask[0:3, 0:3].sum(), mask[2:6, 2:6].sum()]
        actual_sums = iu.rect_sum(
            s,
            starts[:, 0],
            starts[:, 1],
            stops[:, 0],
            stops[:, 1],
        )
        assert np.all(actual_sums == expected_sums)

        coverage = iu.compute_coverage(
            s,
            starts[:, 0],
            starts[:, 1],
            stops[:, 0],
            stops[:, 1],
        )
        expected_areas = [(3 * 3), (4 * 4)]
        assert np.allclose(coverage, [1.0, 1.0])
        assert np.all(expected_sums == expected_areas)

    def test_compute_coverage_zero_area(self):
        """Test compute_coverage with zero-area regions."""
        mask = np.ones((4, 4), dtype=np.uint8)
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        starts = np.array([[2, 2]])
        stops = np.array([[2, 2]])  # zero area
        coverage = iu.compute_coverage(
            s, starts[:, 0], starts[:, 1], stops[:, 0], stops[:, 1]
        )
        assert coverage[0] == 0.0

    def test_rect_sum_and_compute_coverage_partial_coverage(self):
        """Test compute_coverage for partial coverage."""
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:3, 1:4] = 1
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        starts = np.array([[1, 1]])
        stops = np.array([[4, 4]])
        area = (4 - 1) * (4 - 1)
        covered = mask[1:4, 1:4].sum()
        coverage = iu.compute_coverage(
            s, starts[:, 0], starts[:, 1], stops[:, 0], stops[:, 1]
        )
        assert np.isclose(coverage[0], covered / area)
