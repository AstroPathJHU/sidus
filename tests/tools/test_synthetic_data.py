"""
Tests for synthetic data generation tools.
"""

import numpy as np

from sidus.tools import synthetic_data as synth


def test_generate_synthetic_tissue_with_regions():
    """
    Test synthetic tissue masks with specified regions and percentages.
    """
    tissue_generator = synth.SyntheticTissueMaskGenerator(
        shape=(512, 512),
        n_regions=3,
        tissue_pct=65,
        region_pcts=[80, 10, 5],
        edge_buffer=20,
    )
    #
    assert tissue_generator.tissue_mask.shape == (512, 512)
    tissue_area = tissue_generator.tissue_mask.sum()
    #
    assert np.allclose(
        tissue_area / tissue_generator.buffer_area, 0.65, atol=0.005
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
    #
    assert np.allclose(region_areas[0] / tissue_area, 0.80, atol=0.005)
    assert np.allclose(region_areas[1] / tissue_area, 0.10, atol=0.005)
    assert np.allclose(region_areas[2] / tissue_area, 0.05, atol=0.005)


def test_generate_synthetic_tissue_image():
    """
    Test synthetic tissue image generation with specified parameters.
    """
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
    #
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
        (image_generator.region_mask == 1) | (image_generator.region_mask == 3)
    ).sum()
    assert region_1_and_3_area == (image_generator.image[2] > 0).sum()
    # fourth layer should have signal in region 2 pixels only
    region_2_area = (image_generator.region_mask == 2).sum()
    assert region_2_area == (image_generator.image[3] > 0).sum()
