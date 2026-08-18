"""Tests for image operations in the package."""

import numpy as np
import pytest
from xarray import DataArray

from sidus.tools import images as iu
from tests._factories import ImageConfig, create_image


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
        mask = iu.get_image_mask(img, threshold=0.5, image_polarity="dark", size_filter=None)
        assert np.all(mask == 1)

        img = np.zeros((10, 10), dtype=np.float32)
        img[4:6, 4:6] = 1.0
        mask = iu.get_image_mask(
            img, threshold=0.5, kernel_size=3, image_polarity="dark", size_filter=None
        )
        assert mask.shape == img.shape
        assert mask[4:6, 4:6].max() == 1

    def test_get_image_mask_bright_all_background_should_be_zeros(self):
        """A bright image that is entirely background yields no foreground."""
        img = np.full((6, 6), 255, dtype=np.float32)
        mask = iu.get_image_mask(img, threshold=0.5, image_polarity="bright", size_filter=None)
        assert np.all(mask == 0)

    def test_get_image_mask_dark_all_background_should_be_zeros(self):
        """A dark image that is entirely background yields no foreground."""
        img = np.zeros((6, 6), dtype=np.float32)
        mask = iu.get_image_mask(img, threshold=0.5, image_polarity="dark", size_filter=None)
        assert np.all(mask == 0)

    def test_get_image_mask_rgb_input_should_return_2d_mask(self):
        """RGB uint8 input is converted to grayscale and returns a 2D mask."""
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[2:8, 3:9, :] = 255
        mask = iu.get_image_mask(img, threshold=128, image_polarity="bright")
        assert mask.shape == (10, 10)

    def test_get_image_mask_should_use_otsu_thresholding_by_default_for_bright(self):
        """The default `threshold='otsu'` computes Otsu's threshold for bright images."""
        img = np.zeros((10, 10), dtype=np.float32)
        img[3:7, 3:7] = 255
        mask = iu.get_image_mask(img, image_polarity="bright", size_filter=None)
        assert mask.shape == img.shape
        assert mask.dtype == np.uint8

    def test_get_image_mask_should_use_otsu_fallback_when_requested(self):
        """`ostu_fall_back=True` applies Otsu's method when the threshold is ineffective."""
        img = np.zeros((10, 10), dtype=np.float32)
        img[3:7, 3:7] = 1.0
        mask = iu.get_image_mask(
            img,
            threshold=2.0,
            image_polarity="dark",
            ostu_fall_back=True,
            size_filter=None,
            kernel_size=0,
        )
        assert mask[3:7, 3:7].max() == 1
        assert mask[0, 0] == 0

    def test_get_image_mask_kernel_size_zero_returns_raw_mask(self):
        """`kernel_size=0` skips morphological closing and returns the raw mask."""
        img = np.zeros((10, 10), dtype=np.float32)
        img[2:8, 3:9] = 1.0
        mask = iu.get_image_mask(img, threshold=0.5, image_polarity="dark", kernel_size=0)
        img_gray = img.astype(np.uint8)
        assert np.array_equal(mask, (img_gray > 0.5).astype(np.uint8))

    def test_get_image_mask_size_filter_should_remove_small_blobs(self):
        """`size_filter` removes small blobs while keeping larger ones."""
        img = np.zeros((30, 30), dtype=np.float32)
        img[2:4, 2:4] = 1.0  # 4px blob, filtered out
        img[10:20, 10:20] = 1.0  # 100px blob, kept
        mask = iu.get_image_mask(
            img, threshold=0.5, image_polarity="dark", kernel_size=1, size_filter=20
        )
        assert mask[2:4, 2:4].sum() == 0
        assert mask[10:20, 10:20].sum() > 0


class TestGetImageMaskFromDatatree:
    """Tests for `iu._get_image_mask_xarray`."""

    def test_should_return_none_for_boolean_false_mask(self):
        """A `mask=False` short-circuits to None regardless of the image."""
        image = np.zeros((5, 5))
        # pylint: disable=protected-access
        assert iu._get_image_mask_xarray(image, mask=False) is None

    def test_should_passthrough_provided_mask_array(self):
        """A pre-computed mask array is returned unchanged."""
        image = np.zeros((5, 5))
        mask = np.ones((5, 5), dtype=np.uint8)
        # pylint: disable=protected-access
        out = iu._get_image_mask_xarray(image, mask=mask)
        assert out is mask

    def test_should_auto_select_highest_resolution_scale_for_small_datatree(self):
        """Small multiscale DataTrees resolve to a scale under the size threshold."""
        image = create_image(ImageConfig(shape=(32, 32), n_channels=2, multiscale=True))
        # pylint: disable=protected-access
        out = iu._get_image_mask_xarray(
            image, mask=None, image_polarity="dark", size_filter=None, kernel_size=0
        )
        assert out.shape == (32, 32)

    def test_should_return_none_for_large_image_without_explicit_scale(self):
        """Images larger than the small-image threshold return None (no auto-mask)."""
        image = DataArray(np.zeros((1, 4001, 5)), dims=("c", "y", "x"))
        # pylint: disable=protected-access
        assert iu._get_image_mask_xarray(image, mask=None) is None


class TestWeights:
    """Tests for windowing/weighting utilities."""

    def test_cosine_weights(self):
        """Test `iu.raised_cosine_weights`."""
        # uniform shape and no border input
        s = (2048, 2048)
        wt = iu.raised_cosine_weights(s)
        assert wt.shape == s
        assert wt.max() <= 1.0
        s = (16, 1024)  # non-uniform shape
        wt = iu.raised_cosine_weights(s)
        assert wt.shape == s
        # test with non-uniform border
        wt = iu.raised_cosine_weights(s, (8, 128))
        assert wt.shape == s
        # with scalar border
        wt = iu.raised_cosine_weights(s, 0.1)
        assert wt.shape == s

    def test_distance_weights(self):
        """Test `iu.distance_weights`."""
        # uniform shape and no border input
        s = (2048, 2048)
        wt = iu.distance_weights(s)
        assert wt.shape == s
        assert wt.max() <= 1.0
        s = (16, 1024)  # non-uniform shape
        wt = iu.distance_weights(s)
        assert wt.shape == s
        # test with non-uniform border
        wt = iu.distance_weights(s, (8, 128))
        assert wt.shape == s
        # with scalar border
        wt = iu.distance_weights(s, 0.1)
        assert wt.shape == s

    def test_cosine_weights_non_uniform_with_scalar_border(self):
        """Test with non-uniform shape and scalar border."""
        s = (16, 1024)
        with pytest.raises(ValueError, match="Border must be None"):
            _ = iu.raised_cosine_weights(s, 10)
        with pytest.raises(ValueError, match="Border must be None"):
            _ = iu.distance_weights(s, 10)

    def test_rc_asym_1d_should_taper_edges_to_zero_and_leave_core_untapered(self):
        """`_rc_asym_1d` tapers each edge to 0 and leaves the untapered core at 1.0."""
        weights = iu.ImageWeights(np.zeros((10, 10)))
        # pylint: disable=protected-access
        w = weights._rc_asym_1d(10, left_w=3, right_w=4)
        assert w[0] == 0.0  # start of the left taper
        assert w[-1] == 0.0  # end of the right taper
        assert np.all(w[3:6] == 1.0)  # untapered core between the two tapers

    def test_rc_asym_1d_should_be_all_ones_when_untapered(self):
        """`_rc_asym_1d` with `left_w=right_w=0` applies no tapering."""
        # pylint: disable=protected-access
        weights = iu.ImageWeights(np.zeros((10, 10)))
        w = weights._rc_asym_1d(10, left_w=0, right_w=0)
        assert np.all(w == 1.0)

    def test_image_weights_should_accept_four_element_border(self):
        """A 4-element border is used directly as (top, bottom, left, right)."""
        s = (16, 32)
        weights = iu.ImageWeights(np.zeros(s), border=[2, 2, 4, 4])
        wt = weights()
        assert wt.shape == s

    def test_image_weights_should_reject_unknown_method(self):
        """An unrecognized method name raises ValueError."""
        weights = iu.ImageWeights(np.zeros((16, 32)))
        with pytest.raises(ValueError, match="Unknown image weighting method"):
            weights(method="bogus")

    def test_image_weights_should_reject_border_with_invalid_length(self):
        """A border list with neither 2 nor 4 elements raises ValueError."""
        with pytest.raises(ValueError, match="Border must be None"):
            iu.ImageWeights(np.zeros((16, 32)), border=[1, 2, 3])
