"""Fixtures for the tools tests."""

import pandas as pd
import pytest
from spatialdata.transformations.transformations import BaseTransformation

from sidus.testing import TransformConfig, create_transforms
from sidus.tools.synthetic_data import (
    SyntheticTissueImageGenerator,
    SyntheticTissueMaskGenerator,
)


@pytest.fixture
def dataframe_cmap() -> pd.DataFrame:
    """A DataFrame colormap keyed on ``group`` and ``layer`` with a hex ``color`` column."""
    return pd.DataFrame(
        {
            "group": pd.Categorical(["b", "a"], categories=["b", "a"]),
            "layer": ["b", "a"],
            "color": ["#0000ff", "#ff0000"],
        }
    )


@pytest.fixture
def translation() -> BaseTransformation:
    """An affine translating y by 10 and x by 20; asymmetric to expose axis swaps."""
    return create_transforms(TransformConfig(transform_type="translation"))["global"]


@pytest.fixture
def displacement() -> BaseTransformation:
    """A displacement field transform, which has no inverse."""
    return create_transforms(TransformConfig(transform_type="displacement"))["global"]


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
