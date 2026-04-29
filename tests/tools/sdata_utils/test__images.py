"""images tests."""

import numpy as np
import pytest
from spatial_image import to_spatial_image

from sidus.tools.sdata_utils._images import ImageProperties


@pytest.mark.parametrize(
    "ndim,dims",
    [
        [3, ("c", "y", "x")],
        [4, ("c", "z", "y", "x")],
        # [5, ("c", "t", "z", "y", "x")],
    ],
)
def test_imageproperties(ndim, dims):
    """Test ImageProperties."""
    # c, y, x
    shape = (3, 512, 512)
    # add extra dimensions if needed
    shape = shape + (1,) * (ndim - 3)
    image = np.random.rand(*shape).astype(np.float32)
    #
    assert image.shape == shape
    assert image.ndim == ndim
    #
    image = to_spatial_image(image, dims=dims)
    #
    props = ImageProperties.from_spatial_image(image)
    #
    assert props.ndim == ndim - 1
    assert np.allclose(props.origin, np.array([0.5] * (ndim - 1)))
    assert np.allclose(props.spacing, np.array([1.0] * (ndim - 1)))
