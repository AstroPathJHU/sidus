"""images tests."""

import numpy as np
import pytest

from sidus.tools.sdata_utils._images import ImageProperties
from ..._helpers_tests import _test_spatial_image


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
    image = _test_spatial_image(ndim=ndim, dims=dims)
    #
    assert image.ndim == ndim
    #
    props = ImageProperties.from_spatial_image(image)
    #
    assert props.ndim == ndim - 1
    assert np.allclose(props.origin, np.array([0.5] * (ndim - 1)))
    assert np.allclose(props.spacing, np.array([1.0] * (ndim - 1)))
