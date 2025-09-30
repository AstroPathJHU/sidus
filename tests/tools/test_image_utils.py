"""
tests for image utilities
"""

import pytest
import numpy as np

from sidus.tools import image_utils as iu
from sidus.tools.image_utils import _parse_region


def test_mask_bbox():
    """Test mask_bbox with various mask scenarios."""
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 3:9] = True
    bbox = iu.mask_bbox(mask)
    assert bbox == (2, 3, 8, 9)

    mask = np.zeros((5, 5), dtype=bool)
    bbox = iu.mask_bbox(mask)
    assert bbox is None

    mask = np.zeros((5, 5), dtype=bool)
    mask[3, 4] = True
    bbox = iu.mask_bbox(mask)
    assert bbox == (3, 4, 4, 5)

    mask = np.ones((4, 6), dtype=bool)
    bbox = iu.mask_bbox(mask)
    assert bbox == (0, 0, 4, 6)


def test_get_image_mask():
    """Test get_image_mask with thresholding and kernel size."""
    img = np.zeros((10, 10), dtype=np.float32)
    img[2:8, 3:9] = 1.0
    mask = iu.get_image_mask(img, threshold=0.5)
    assert mask.shape == img.shape
    assert mask.dtype == np.uint8
    assert mask[2:8, 3:9].max() == 1

    img = np.full((5, 5), 0.2, dtype=np.float32)
    mask = iu.get_image_mask(img, threshold=0.5)
    assert np.all(mask == 0)

    img = np.full((6, 6), 1.0, dtype=np.float32)
    mask = iu.get_image_mask(img, threshold=0.5)
    assert np.all(mask == 1)

    img = np.zeros((10, 10), dtype=np.float32)
    img[4:6, 4:6] = 1.0
    mask = iu.get_image_mask(img, threshold=0.5, kernel_size=3)
    assert mask.shape == img.shape
    assert mask[4:6, 4:6].max() == 1


def test_rescale_image_preserves_foreground_shape():
    """Test that rescale_image preserves the shape after scaling."""
    img = np.zeros((12, 24), dtype=np.uint8)
    img[3:9, 6:18] = 1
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


def test_cosine_weights():
    """
    Test cosineweights
    """
    # uniform shape and no border input
    s = (2048, 2048)
    #
    wt = iu.raised_cosine_weights(s)
    assert wt.shape == s
    assert wt.max() == 1.0
    # Test with non-uniform shape
    s = (16, 1024)
    wt = iu.raised_cosine_weights(s)
    assert wt.shape == s
    # Test with non-uniform shape and border
    wt = iu.raised_cosine_weights(s, (8, 128))
    assert wt.shape == s
    # Test with non-uniform shape and scalar border
    with pytest.raises(ValueError):
        wt = iu.raised_cosine_weights(s, 10)
    # test with float border
    wt = iu.raised_cosine_weights(s, 0.1)
    assert wt.shape == s


def test_distance_weights():
    """
    Test distance weights
    """
    # uniform shape and no border input
    s = (2048, 2048)
    #
    wt = iu.distance_weights(s)
    assert wt.shape == s
    assert wt.max() <= 1.0
    # Test with non-uniform shape
    s = (16, 1024)
    wt = iu.distance_weights(s)
    assert wt.shape == s
    # Test with non-uniform shape and border
    wt = iu.distance_weights(s, (8, 128))
    assert wt.shape == s
    # Test with non-uniform shape and scalar border
    with pytest.raises(ValueError):
        wt = iu.distance_weights(s, 10)
    # test with float border
    wt = iu.distance_weights(s, 0.1)
    assert wt.shape == s


def test_parse_region_int():
    """int input"""
    origin, shape = _parse_region(10)
    assert (origin == [0, 0]).all()
    assert (shape == [10, 10]).all()


def test_parse_region_length1():
    """length-1 input"""
    origin, shape = _parse_region([20])
    assert (origin == [0, 0]).all()
    assert (shape == [20, 20]).all()


def test_parse_region_length2():
    """length-2 input"""
    origin, shape = _parse_region([15, 25])
    assert (origin == [0, 0]).all()
    assert (shape == [15, 25]).all()


def test_parse_region_length4():
    """length-4 input"""
    origin, shape = _parse_region([5, 7, 15, 17])
    assert (origin == [5, 7]).all()
    assert (shape == [10, 10]).all()


def test_parse_region_mask():
    """2D mask input"""
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 3:9] = True
    origin, shape = _parse_region(mask)
    assert (origin == [2, 3]).all()
    assert (shape == [6, 6]).all()


def test_parse_region_negative_shape():
    """negative shape should raise"""
    with pytest.raises(ValueError):
        _parse_region(-5)
    with pytest.raises(ValueError):
        _parse_region([10, -2])


def test_parse_region_invalid_bbox():
    """invalid bbox should raise"""
    with pytest.raises(ValueError):
        _parse_region([10, 10, 5, 5])


def test_parse_region_mask_no_foreground():
    """mask with no foreground should raise"""
    mask = np.zeros((5, 5), dtype=bool)
    with pytest.raises(ValueError):
        _parse_region(mask)


def test_parse_region_invalid_input():
    """invalid input should raise"""
    with pytest.raises(ValueError):
        _parse_region([1, 2, 3])


def test_rect_sum_and_compute_coverage_basic():
    """
    Test rect_sum and compute_coverage with simple integral image and ranges.
    """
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
    starts = np.array([[1, 2]])
    stops = np.array([[4, 5]])
    coverage = iu.compute_coverage(s, starts, stops)
    assert coverage.shape == (1,)
    assert np.isclose(coverage[0], 1.0)


def test_rect_sum_and_compute_coverage_vectorized():
    """
    Test rect_sum and compute_coverage with multiple regions (vectorized).
    """
    mask = np.ones((6, 6), dtype=np.uint8)
    s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
    s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

    starts = np.array([[0, 0], [2, 2]])
    stops = np.array([[3, 3], [6, 6]])
    expected_sums = [mask[0:3, 0:3].sum(), mask[2:6, 2:6].sum()]
    actual_sums = iu.rect_sum(
        s, starts[:, 0], starts[:, 1], stops[:, 0], stops[:, 1]
    )
    assert np.all(actual_sums == expected_sums)

    coverage = iu.compute_coverage(s, starts, stops)
    expected_areas = [(3 * 3), (4 * 4)]
    assert np.allclose(coverage, [1.0, 1.0])
    assert np.all(expected_sums == expected_areas)


def test_compute_coverage_zero_area():
    """
    Test compute_coverage with zero-area regions.
    """
    mask = np.ones((4, 4), dtype=np.uint8)
    s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
    s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

    starts = np.array([[2, 2]])
    stops = np.array([[2, 2]])  # zero area
    coverage = iu.compute_coverage(s, starts, stops)
    assert coverage[0] == 0.0


def test_rect_sum_and_compute_coverage_partial_coverage():
    """
    Test compute_coverage for partial coverage.
    """
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:3, 1:4] = 1
    s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
    s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

    starts = np.array([[1, 1]])
    stops = np.array([[4, 4]])
    area = (4 - 1) * (4 - 1)
    covered = mask[1:4, 1:4].sum()
    coverage = iu.compute_coverage(s, starts, stops)
    assert np.isclose(coverage[0], covered / area)


def test_overlap2dmesh():
    """
    Test Overlap2DMesh
    """
    s = (2048, 2048)
    mesh = iu.Overlap2DMesh(s, blocksize=(1024, 1024), overlap=0.1)
    #
    assert mesh.ny == 2
    assert mesh.nx == 2
    assert mesh.tiles.shape == (2, 2)
    #
    assert mesh.tiles[0, 0].win == (0, 1126, 0, 1126)
    assert mesh.tiles[0, 0].core == (0, 1024, 0, 1024)
    #
    assert mesh.tiles[1, 1].win == (922, 2048, 922, 2048)
    assert mesh.tiles[1, 1].core == (102, 1126, 102, 1126)
