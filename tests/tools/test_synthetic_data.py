"""Tests for synthetic data generation tools."""

import numpy as np
import pytest

from sidus.tools.synthetic_data import (
    SyntheticDataGenerator,
    SyntheticTissueImageGenerator,
    SyntheticTissueMaskGenerator,
)


class TestSyntheticDataGenerator:
    """A generator resolves its `seed` into the NumPy Generator it draws from."""

    def test_generator_seed_adopted_when_given_and_others_rejected(self):
        """A Generator seed is adopted as-is; a seed neither int nor Generator is rejected."""
        rng = np.random.default_rng(0)
        assert SyntheticDataGenerator(shape=(64, 64), seed=rng).rng is rng

        with pytest.raises(ValueError, match="Seed must be an integer"):
            SyntheticDataGenerator(shape=(64, 64), seed="nope")


class TestSyntheticTissueMaskGenerator:
    """Region parameters broadcast across regions, and masks honour the requested areas."""

    @pytest.mark.parametrize("region_sigmas", [7.0, [7.0]], ids=["scalar", "singleton"])
    def test_region_parameter_spread_when_scalar_or_singleton(self, region_sigmas):
        """A scalar or singleton region parameter is spread over every region."""
        mask = SyntheticTissueMaskGenerator((64, 64), n_regions=3, region_sigmas=region_sigmas)
        assert mask.region_sigmas == [7.0, 7.0, 7.0]

    @pytest.mark.parametrize(
        ("region_sigmas", "error", "match"),
        [([1.0, 2.0], ValueError, "must match"), ("abc", TypeError, "cannot be a string")],
        ids=["bad-length", "string"],
    )
    def test_raises_when_region_parameter_cannot_spread(self, region_sigmas, error, match):
        """A region parameter neither scalar, singleton, nor n_regions long is rejected."""
        with pytest.raises(error, match=match):
            SyntheticTissueMaskGenerator((64, 64), n_regions=3, region_sigmas=region_sigmas)

    def test_region_percentages_rescaled_when_over_one_hundred(self):
        """Percentages summing above 100 are scaled down proportionally to sum to 100."""
        mask = SyntheticTissueMaskGenerator((64, 64), n_regions=2, region_pcts=[90.0, 30.0])
        assert mask.region_pcts == [75.0, 25.0]

    def test_masks_cover_requested_fractions_when_generated(self, mask_generator):
        """Tissue fills 65% of the buffered area; regions 80/10/5% of it, inside the tissue."""
        tissue = mask_generator.tissue_mask
        regions = mask_generator.region_mask
        tissue_area = tissue.sum()
        assert tissue.shape == (512, 512)
        assert tissue_area / mask_generator.buffer_area == pytest.approx(0.65, abs=0.005)
        assert tissue[20:-20, 20:-20].sum() == tissue_area
        #
        np.testing.assert_array_equal(np.unique(regions), [0, 1, 2, 3])
        assert (regions == 1).sum() / tissue_area == pytest.approx(0.80, abs=0.005)
        assert (regions == 2).sum() / tissue_area == pytest.approx(0.10, abs=0.005)
        assert (regions == 3).sum() / tissue_area == pytest.approx(0.05, abs=0.005)
        assert np.all(tissue[regions > 0])


class TestSyntheticTissueImageGenerator:
    """Channels carry signal only where the regions they declare are, and stay reproducible."""

    def test_confines_each_channel_to_its_declared_regions(self, image_generator):
        """A channel has signal in exactly the pixels of the regions assigned to it."""
        image = image_generator.image
        regions = image_generator.region_mask
        assert image.shape == (4, 512, 512)
        #
        np.testing.assert_array_equal(image[0] > 0, image_generator.tissue_mask)
        np.testing.assert_array_equal(image[1] > 0, regions == 1)
        np.testing.assert_array_equal(image[2] > 0, (regions == 1) | (regions == 3))
        np.testing.assert_array_equal(image[3] > 0, regions == 2)

    def test_image_reproducible_and_zero_off_tissue_when_noisy(self):
        """Two generators sharing a seed render the same output, zero outside the tissue."""
        config = {
            "shape": (96, 96),
            "seed": 42,
            "n_regions": 2,
            "region_pcts": [70.0, 20.0],
            "n_channels": 3,
            "channel_regions": [0, 1, [1, 2]],
            "noise_std": 0.1,
        }
        first = SyntheticTissueImageGenerator(**config)
        second = SyntheticTissueImageGenerator(**config)
        #
        np.testing.assert_array_equal(first.tissue_mask, second.tissue_mask)
        np.testing.assert_array_equal(first.region_mask, second.region_mask)
        np.testing.assert_array_equal(first.image, second.image)
        assert np.all(first.image[:, ~first.tissue_mask] == 0)

    def test_raises_when_channel_parameter_mismatches_channel_count(self):
        """Channel parameters are spread over the channels, so a wrong length is rejected."""
        with pytest.raises(ValueError, match="must match"):
            SyntheticTissueImageGenerator(shape=(64, 64), n_channels=3, channel_regions=[0, 1])
