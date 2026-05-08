"""Tests for synthetic data generation tools."""

import numpy as np
import pytest

from sidus.tools import synthetic_data as synth

# pylint: disable=protected-access


class TestValidateSeed:
    """Tests for internal seed validation helper."""

    def test_validate_seed_accepts_int(self):
        """Integer seeds are converted into a NumPy Generator."""
        rng = synth._validate_seed(123)
        assert isinstance(rng, np.random.Generator)

    def test_validate_seed_accepts_generator(self):
        """A provided Generator is returned unchanged."""
        original = np.random.default_rng(0)
        rng = synth._validate_seed(original)
        assert rng is original

    def test_validate_seed_rejects_invalid(self):
        """Non-integer, non-Generator seeds raise a ValueError."""
        with pytest.raises(ValueError, match=r"Seed must be an integer"):
            synth._validate_seed("nope")


class TestValidateInputListParam:
    """Tests for `_validate_input_list_param` behavior via base class."""

    def test_scalar_expands_to_length(self):
        """Scalar values expand to the required list length."""
        g = synth.SyntheticDataGenerator(shape=(8, 8))
        # pyright: ignore[reportPrivateUsage]
        out = g._validate_input_list_param(
            1.25,
            3,
            "x",
        )
        assert out == [1.25, 1.25, 1.25]

    def test_singleton_list_expands_to_length(self):
        """Singleton lists are repeated to match the required length."""
        g = synth.SyntheticDataGenerator(shape=(8, 8))
        # pyright: ignore[reportPrivateUsage]
        out = g._validate_input_list_param(
            [7],
            3,
            "x",
        )
        assert out == [7, 7, 7]

    def test_exact_length_list_is_preserved(self):
        """Lists of exact required length are preserved."""
        g = synth.SyntheticDataGenerator(shape=(8, 8))
        # pyright: ignore[reportPrivateUsage]
        out = g._validate_input_list_param(
            [1, 2, 3],
            3,
            "x",
        )
        assert out == [1, 2, 3]

    def test_mismatched_length_raises(self):
        """Lists with mismatched length raise ValueError."""
        g = synth.SyntheticDataGenerator(shape=(8, 8))
        with pytest.raises(ValueError, match=r"Length of x must match"):
            # pyright: ignore[reportPrivateUsage]
            g._validate_input_list_param(
                [1, 2],
                3,
                "x",
            )

    def test_string_raises_typeerror(self):
        """Strings are rejected because they are iterable but not valid."""
        g = synth.SyntheticDataGenerator(shape=(8, 8))
        with pytest.raises(TypeError, match=r"x cannot be a string"):
            # pyright: ignore[reportPrivateUsage]
            g._validate_input_list_param(
                "abc",
                3,
                "x",
            )


class TestSyntheticTissueMaskGenerator:
    """Tests for `synth.SyntheticTissueMaskGenerator`."""

    def test_generate_synthetic_tissue_with_regions(self):
        """Synthetic tissue mask respects target tissue/region percentages."""
        tissue_generator = synth.SyntheticTissueMaskGenerator(
            shape=(512, 512),
            n_regions=3,
            tissue_pct=65,
            region_pcts=[80, 10, 5],
            edge_buffer=20,
        )

        assert tissue_generator.tissue_mask.shape == (512, 512)
        tissue_area = tissue_generator.tissue_mask.sum()
        assert np.allclose(
            tissue_area / tissue_generator.buffer_area,
            0.65,
            atol=0.005,
        )

        # only 4 unique values in region masks
        assert np.array_equal(
            np.unique(tissue_generator.region_mask),
            np.array([0, 1, 2, 3], dtype=np.uint8),
        )

        # region areas should be close to specified percentages of tissue area
        region_areas = [
            (tissue_generator.region_mask == i).sum() for i in range(1, 4)
        ]
        assert np.allclose(sum(region_areas) / tissue_area, 0.95, atol=0.005)
        assert np.allclose(region_areas[0] / tissue_area, 0.80, atol=0.005)
        assert np.allclose(region_areas[1] / tissue_area, 0.10, atol=0.005)
        assert np.allclose(region_areas[2] / tissue_area, 0.05, atol=0.005)

    def test_region_pcts_are_normalized_when_sum_exceeds_100(self):
        """Region percentages are normalized to sum to 100 when needed."""
        g = synth.SyntheticTissueMaskGenerator(
            shape=(64, 64),
            seed=0,
            n_regions=2,
            region_pcts=[80.0, 80.0],
        )
        assert np.isclose(sum(g.region_pcts), 100.0)
        assert np.allclose(g.region_pcts, [50.0, 50.0])

    def test_region_mask_is_within_tissue(self):
        """All nonzero region pixels must lie within the tissue mask."""
        g = synth.SyntheticTissueMaskGenerator(
            shape=(128, 128),
            seed=0,
            edge_buffer=10,
            n_regions=3,
            tissue_pct=60.0,
            region_pcts=[60.0, 25.0, 10.0],
        )
        tissue = g.tissue_mask
        regions = g.region_mask
        assert np.all(tissue[regions > 0])

    def test_edge_buffer_is_empty_in_tissue_mask(self):
        """Edge buffer area should contain no tissue pixels."""
        g = synth.SyntheticTissueMaskGenerator(
            shape=(64, 64),
            seed=0,
            edge_buffer=8,
            tissue_pct=90.0,
        )
        t = g.tissue_mask
        b = 8
        # Tissue is only within the buffer region.
        assert not t[:b, :].any()
        assert not t[-b:, :].any()
        assert not t[:, :b].any()
        assert not t[:, -b:].any()


class TestSyntheticTissueImageGenerator:
    """Tests for `synth.SyntheticTissueImageGenerator`."""

    def test_generate_synthetic_tissue_image(self):
        """Synthetic tissue image channels map to expected region masks."""
        image_generator = synth.SyntheticTissueImageGenerator(
            shape=(512, 512),
            n_regions=3,
            tissue_pct=65,
            region_pcts=[80, 10, 5],
            edge_buffer=20,
            n_channels=4,
            channel_regions=[0, 1, [1, 3], 2],
            noise_std=0,
        )

        assert image_generator.image.shape == (4, 512, 512)
        assert image_generator.tissue_mask.shape == (512, 512)
        assert image_generator.region_mask.shape == (512, 512)

        # first layer should have signal in all tissue mask pixels
        # and only tissue mask pixels
        tissue_area = image_generator.tissue_mask.sum()
        assert tissue_area == (image_generator.image[0] > 0).sum()

        # second layer should have signal in region 1 pixels only
        region_1_area = (image_generator.region_mask == 1).sum()
        assert region_1_area == (image_generator.image[1] > 0).sum()

        # third layer should have signal in regions 1 and 3 pixels
        region_1_and_3_area = (
            (image_generator.region_mask == 1)
            | (image_generator.region_mask == 3)
        ).sum()
        assert region_1_and_3_area == (image_generator.image[2] > 0).sum()

        # fourth layer should have signal in region 2 pixels only
        region_2_area = (image_generator.region_mask == 2).sum()
        assert region_2_area == (image_generator.image[3] > 0).sum()

    def test_image_is_zero_outside_tissue_even_with_noise(self):
        """Noise is applied only inside tissue; outside stays exactly zero."""
        g = synth.SyntheticTissueImageGenerator(
            shape=(128, 128),
            seed=0,
            tissue_pct=50.0,
            n_regions=2,
            region_pcts=[60.0, 30.0],
            n_channels=2,
            channel_regions=[0, 1],
            noise_std=0.1,
        )
        img = g.image
        tissue_mask = g.tissue_mask
        assert tissue_mask is not None
        outside = np.logical_not(tissue_mask)
        assert np.all(img[:, outside] == 0)

    def test_reproducible_given_same_seed(self):
        """Same seed produces identical masks and image outputs."""
        g1 = synth.SyntheticTissueImageGenerator(
            shape=(96, 96),
            seed=42,
            n_regions=2,
            region_pcts=[70.0, 20.0],
            n_channels=3,
            channel_regions=[0, 1, [1, 2]],
            noise_std=0.0,
        )
        g2 = synth.SyntheticTissueImageGenerator(
            shape=(96, 96),
            seed=42,
            n_regions=2,
            region_pcts=[70.0, 20.0],
            n_channels=3,
            channel_regions=[0, 1, [1, 2]],
            noise_std=0.0,
        )
        assert np.array_equal(g1.tissue_mask, g2.tissue_mask)
        assert np.array_equal(g1.region_mask, g2.region_mask)
        assert np.array_equal(g1.image, g2.image)

    def test_invalid_channel_regions_length_raises(self):
        """channel_regions length must match n_channels."""
        with pytest.raises(ValueError, match=r"Length of channel_regions"):
            _ = synth.SyntheticTissueImageGenerator(
                shape=(64, 64),
                n_channels=3,
                channel_regions=[0, 1],
            )
