"""Tests for image operations in the package."""

import numpy as np
import pytest
from xarray import DataArray

from sidus.testing import ImageConfig, create_image
from sidus.tools import images as iu


class TestGetImageMask:
    """`get_image_mask` thresholds an image and cleans the mask up morphologically."""

    @pytest.mark.xfail(
        strict=True,
        reason="the even default kernel_size shifts the mask one pixel down-right per pass",
    )
    def test_masks_foreground_in_place_when_every_option_is_default(self):
        """Otsu, detected polarity, closing, and size filtering keep a block where it is."""
        block = np.zeros((40, 40), np.uint8)
        block[10:30, 8:32] = 1

        mask = iu.get_image_mask(block.astype(np.float32) * 255)

        assert mask.dtype == np.uint8
        np.testing.assert_array_equal(mask, block)

    @pytest.mark.parametrize(
        ("polarity", "threshold", "otsu", "filled"),
        [
            ("dark", 0.5, False, 1),
            ("dark", 2.0, False, 0),
            ("bright", 0, False, 0),
            ("dark", 2.0, True, 1),
        ],
        ids=["dark-threshold", "dark-ineffective", "bright-ineffective", "otsu-fallback"],
    )
    def test_thresholds_raw_mask_when_kernel_is_zero(self, polarity, threshold, otsu, filled):
        """A threshold masks by polarity; an ineffective one gives no mask unless Otsu runs."""
        block = np.zeros((10, 10), np.uint8)
        block[2:8, 3:9] = 1
        img = block.astype(np.float32)

        mask = iu.get_image_mask(
            img, threshold, kernel_size=0, image_polarity=polarity, ostu_fall_back=otsu
        )

        assert mask.dtype == np.uint8
        np.testing.assert_array_equal(mask, block * filled)

    def test_returns_2d_mask_when_input_is_rgb(self):
        """A channel-last RGB array is converted to grayscale, not indexed by channel."""
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[2:8, 3:9, :] = 255

        mask = iu.get_image_mask(img, threshold=128, image_polarity="bright")

        assert mask.shape == (10, 10)

    @pytest.mark.parametrize(
        ("kernel_size", "size_filter", "small_kept"),
        [(1, 20, 0), (3, None, 1)],
        ids=["size-filter", "no-size-filter"],
    )
    def test_drops_small_blobs_only_when_size_filter_is_set(
        self, kernel_size, size_filter, small_kept
    ):
        """Blobs below `size_filter` pixels are removed; with no filter every blob is kept."""
        large = np.zeros((30, 30), np.uint8)
        large[10:20, 10:20] = 1
        small = np.zeros((30, 30), np.uint8)
        small[2:4, 2:4] = 1
        img = (large + small).astype(np.float32)

        mask = iu.get_image_mask(
            img,
            threshold=0.5,
            image_polarity="dark",
            kernel_size=kernel_size,
            size_filter=size_filter,
        )

        np.testing.assert_array_equal(mask, large + small * small_kept)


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
    """`ImageWeights` parses a border and tapers weights from 1 in the core to 0 at edges."""

    def test_tapers_by_wrapper_method_when_border_is_explicit(self):
        """`raised_cosine_weights` tapers by cosine and `distance_weights` by edge distance."""
        image = np.zeros((4, 4))

        cosine = iu.raised_cosine_weights(image, (1, 1))
        distance = iu.distance_weights(image, (1, 1))

        e = 0.292893
        core = [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
        ramp = [[0, e, e, 0], [e, 1, 1, e], [e, 1, 1, e], [0, e, e, 0]]
        np.testing.assert_array_equal(cosine, core)
        np.testing.assert_allclose(distance, ramp, atol=1e-6)

    def test_tapers_each_edge_by_its_width_when_border_has_four_elements(self):
        """A (top, bottom, left, right) border tapers each edge over its own width."""
        weights = iu.ImageWeights((8, 4), border=[3, 4, 0, 0])()

        column = [0.0, 0.25, 0.75, 1.0, 0.853553, 0.5, 0.146447, 0.0]
        np.testing.assert_allclose(weights.T, [column] * 4, atol=1e-6)

    def test_tapers_each_axis_by_its_fraction_when_border_is_float(self):
        """A float border is that fraction of each axis' length, and at least one pixel."""
        weights = iu.ImageWeights((12, 4), border=0.2)()

        # 0.2 of 12 rows is 2; 0.2 of 4 columns is 0, raised to 1
        rows = [0.0, 0.5, *[1.0] * 8, 0.5, 0.0]
        np.testing.assert_allclose(weights, np.outer(rows, [0, 1, 1, 0]), atol=1e-6)

    @pytest.mark.parametrize("border", [10, [1, 2, 3]], ids=["integer", "three-elements"])
    def test_raises_when_border_form_is_unsupported(self, border):
        """A border that is not None, a float, or two or four elements is rejected."""
        with pytest.raises(ValueError, match="Border must be None"):
            iu.ImageWeights(np.zeros((16, 32)), border=border)

    def test_raises_when_method_is_unknown(self):
        """An unrecognized method name raises ValueError."""
        weights = iu.ImageWeights(np.zeros((16, 32)))

        with pytest.raises(ValueError, match="Unknown image weighting method"):
            weights(method="bogus")
