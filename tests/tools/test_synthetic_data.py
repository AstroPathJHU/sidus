"""Tests for synthetic data generation tools."""

import numpy as np
import pytest

from sidus.tools.synthetic_data import (
    SyntheticDataGenerator,
    SyntheticTissueImageGenerator,
    SyntheticTissueMaskGenerator,
)


@pytest.fixture
def mask_generator() -> SyntheticTissueMaskGenerator:
    """A 512x512 tissue mask covering 65% of the buffered area, split into three regions.

    The regions take 80%, 10%, and 5% of the tissue area and carry labels 1, 2, and 3.
    """
    return SyntheticTissueMaskGenerator(
        shape=(512, 512),
        seed=0,
        edge_buffer=20,
        n_regions=3,
        tissue_pct=65.0,
        region_pcts=[80.0, 10.0, 5.0],
    )


@pytest.fixture
def image_generator() -> SyntheticTissueImageGenerator:
    """A noiseless four-channel image over the `mask_generator` geometry.

    Channels map to the whole tissue, region 1, regions 1 and 3, and region 2.
    """
    return SyntheticTissueImageGenerator(
        shape=(512, 512),
        seed=0,
        edge_buffer=20,
        n_regions=3,
        tissue_pct=65.0,
        region_pcts=[80.0, 10.0, 5.0],
        n_channels=4,
        channel_regions=[0, 1, [1, 3], 2],
        noise_std=0.0,
    )


class TestSyntheticDataGenerator:
    """A generator resolves its `seed` into the NumPy Generator it draws from."""

    def test_resolves_the_seed_to_a_generator_when_given_an_int_or_a_generator(self):
        """An integer seed builds a Generator; an existing Generator is adopted as-is."""
        assert isinstance(
            SyntheticDataGenerator(shape=(64, 64), seed=123).rng, np.random.Generator
        )
        #
        rng = np.random.default_rng(0)
        assert SyntheticDataGenerator(shape=(64, 64), seed=rng).rng is rng

    def test_raises_when_the_seed_is_neither_an_integer_nor_a_generator(self):
        """A seed of any other type is rejected."""
        with pytest.raises(ValueError, match=r"Seed must be an integer"):
            SyntheticDataGenerator(shape=(64, 64), seed="nope")


class TestSyntheticTissueMaskGenerator:
    """Region parameters broadcast across regions, and masks honour the requested areas."""

    @pytest.mark.parametrize(
        ("region_sigmas", "expected"),
        [
            pytest.param(7.0, [7.0, 7.0, 7.0], id="scalar-broadcast"),
            pytest.param([7.0], [7.0, 7.0, 7.0], id="singleton-repeated"),
            pytest.param([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], id="exact-length-kept"),
        ],
    )
    def test_broadcasts_a_region_parameter_to_one_value_per_region(
        self, region_sigmas, expected
    ):
        """A scalar or singleton region parameter is spread over every region."""
        generator = SyntheticTissueMaskGenerator(
            shape=(64, 64), n_regions=3, region_sigmas=region_sigmas
        )
        assert generator.region_sigmas == expected

    @pytest.mark.parametrize(
        ("region_sigmas", "error", "match"),
        [
            pytest.param([1.0, 2.0], ValueError, r"Length of region_sigmas", id="bad-length"),
            pytest.param("abc", TypeError, r"region_sigmas cannot be a string", id="string"),
        ],
    )
    def test_raises_when_a_region_parameter_cannot_be_spread_over_the_regions(
        self, region_sigmas, error, match
    ):
        """A region parameter that is neither scalar, singleton, nor n_regions long is rejected."""
        with pytest.raises(error, match=match):
            SyntheticTissueMaskGenerator(
                shape=(64, 64), n_regions=3, region_sigmas=region_sigmas
            )

    @pytest.mark.parametrize(
        ("region_pcts", "expected"),
        [
            pytest.param([90.0, 30.0], [75.0, 25.0], id="rescaled-when-over-one-hundred"),
            pytest.param([60.0, 30.0], [60.0, 30.0], id="kept-when-within-one-hundred"),
        ],
    )
    def test_rescales_region_percentages_only_when_they_oversubscribe_the_tissue(
        self, region_pcts, expected
    ):
        """Percentages summing above 100 are scaled down proportionally; others are kept."""
        generator = SyntheticTissueMaskGenerator(
            shape=(64, 64), n_regions=2, region_pcts=region_pcts
        )
        assert generator.region_pcts == expected

    def test_fills_the_target_fraction_of_the_buffered_area_with_tissue(self, mask_generator):
        """The tissue mask covers `tissue_pct` of the area inside the edge buffer."""
        tissue = mask_generator.tissue_mask
        assert tissue.shape == (512, 512)
        assert tissue.sum() / mask_generator.buffer_area == pytest.approx(0.65, abs=0.005)

    def test_divides_the_tissue_into_regions_at_the_requested_fractions(self, mask_generator):
        """Labelled regions cover 80%, 10%, and 5% of the tissue area."""
        regions = mask_generator.region_mask
        tissue_area = mask_generator.tissue_mask.sum()
        #
        np.testing.assert_array_equal(np.unique(regions), [0, 1, 2, 3])
        assert (regions == 1).sum() / tissue_area == pytest.approx(0.80, abs=0.005)
        assert (regions == 2).sum() / tissue_area == pytest.approx(0.10, abs=0.005)
        assert (regions == 3).sum() / tissue_area == pytest.approx(0.05, abs=0.005)

    def test_confines_regions_to_the_tissue_and_tissue_to_the_buffered_area(
        self, mask_generator
    ):
        """Every labelled pixel lies in the tissue, and no tissue lies in the edge buffer."""
        tissue = mask_generator.tissue_mask
        assert np.all(tissue[mask_generator.region_mask > 0])
        #
        buffer = 20
        assert not tissue[:buffer, :].any()
        assert not tissue[-buffer:, :].any()
        assert not tissue[:, :buffer].any()
        assert not tissue[:, -buffer:].any()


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

    def test_leaves_the_area_outside_the_tissue_at_zero_when_noise_is_added(self):
        """Noise reaches the tissue only; everything outside it stays exactly zero."""
        generator = SyntheticTissueImageGenerator(
            shape=(128, 128),
            seed=0,
            tissue_pct=50.0,
            n_regions=2,
            region_pcts=[60.0, 30.0],
            n_channels=2,
            channel_regions=[0, 1],
            noise_std=0.1,
        )
        outside = np.logical_not(generator.tissue_mask)
        assert np.all(generator.image[:, outside] == 0)

    def test_produces_identical_masks_and_image_when_built_twice_from_the_same_seed(self):
        """Two generators sharing a seed and configuration render the same output."""
        config = {
            "shape": (96, 96),
            "seed": 42,
            "n_regions": 2,
            "region_pcts": [70.0, 20.0],
            "n_channels": 3,
            "channel_regions": [0, 1, [1, 2]],
            "noise_std": 0.0,
        }
        first = SyntheticTissueImageGenerator(**config)
        second = SyntheticTissueImageGenerator(**config)
        #
        np.testing.assert_array_equal(first.tissue_mask, second.tissue_mask)
        np.testing.assert_array_equal(first.region_mask, second.region_mask)
        np.testing.assert_array_equal(first.image, second.image)

    def test_raises_when_a_channel_parameter_does_not_match_the_channel_count(self):
        """Channel parameters are spread over the channels the same way region ones are."""
        with pytest.raises(ValueError, match=r"Length of channel_regions must match"):
            SyntheticTissueImageGenerator(shape=(64, 64), n_channels=3, channel_regions=[0, 1])
