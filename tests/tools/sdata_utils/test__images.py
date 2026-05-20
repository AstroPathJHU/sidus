"""images tests."""

import dask.array as da
import numpy as np
import pytest
from xarray import DataArray

from sidus.tools.sdata_utils._images import (
    ImageHandler,
    ImageProperties,
    _compute_coordinates,
    _validate_image_dims,
    _validate_image_scale,
)
from ..._helpers_tests import _dummy_sdata, _test_spatial_image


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


class TestImageHelpers:
    """Tests for image helper functions."""

    def test_compute_coordinates_should_use_half_pixel_centers(self):
        """Coordinates are assigned to pixel centers by default."""
        image = DataArray(np.zeros((1, 2, 3)), dims=("c", "y", "x"))

        out = _compute_coordinates(image)

        assert np.allclose(out.coords["y"].values, [0.5, 1.5])
        assert np.allclose(out.coords["x"].values, [0.5, 1.5, 2.5])

    def test_compute_coordinates_should_scale_to_reference_shape(self):
        """Reference shapes adjust coordinates by relative image spacing."""
        image = DataArray(np.zeros((1, 2, 4)), dims=("c", "y", "x"))

        out = _compute_coordinates(image, reference_shape=(8, 8))

        assert np.allclose(out.coords["y"].values, [2.0, 6.0])
        assert np.allclose(out.coords["x"].values, [1.0, 3.0, 5.0, 7.0])

    @pytest.mark.parametrize(
        "image,dims,expected_shape",
        [
            (np.zeros((5, 6, 2)), ["y", "x", "c"], (2, 5, 6)),
            (da.zeros((5, 2, 6)), ["y", "c", "x"], (2, 5, 6)),
        ],
    )
    def test_validate_image_dims_should_move_channel_axis_to_front(
        self, image, dims, expected_shape
    ):
        """Array inputs are reordered so channel is the first dimension."""
        out = _validate_image_dims(image, input_dims=dims)

        assert out.shape == expected_shape

    def test_validate_image_dims_should_transpose_dataarray_by_named_dims(self):
        """DataArray inputs are transposed using dimension names."""
        image = DataArray(
            np.zeros((4, 5, 2)),
            dims=("y", "x", "c"),
        )

        out = _validate_image_dims(image)

        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 4, 5)

    def test_validate_image_dims_should_reject_unsupported_shape(self):
        """Image arrays must be between two and four dimensions."""
        with pytest.raises(ValueError, match="Unsupported image shape"):
            _validate_image_dims(np.zeros((1, 2, 3, 4, 5)))

    @pytest.mark.parametrize(
        "scale,expected",
        [(0, "/scale0"), ("scale1", "scale1"), ("/scale0", "/scale0")],
    )
    def test_validate_image_scale_should_resolve_supported_names(
        self, scale, expected
    ):
        """Scale lookup accepts numeric, slash-prefixed, and plain labels."""
        out = _validate_image_scale(["/scale0", "scale1"], scale=scale)

        assert out == expected

    def test_validate_image_scale_should_raise_for_missing_scale(self):
        """Missing scale values raise with possible scale names."""
        with pytest.raises(ValueError, match="scale 2 not found"):
            _validate_image_scale(["/scale0", "scale1"], scale=2)


class TestImageHandler:
    """Tests for `ImageHandler`."""

    def test_get_image_should_return_dataarray_without_multiscale(
        self, image_cyx
    ):
        """Non-multiscale images return directly when no scale is requested."""
        sdata = _dummy_sdata(image_cyx)
        image_handler = ImageHandler.from_inputs(
            sdata, "test", images_element_id="hires_image"
        )

        out = image_handler.get_image(bbox=False)

        assert out is sdata["test_hires_image"]

    def test_get_image_should_use_explicit_bounding_box(self, image_cyx):
        """Explicit bounding boxes crop channel-first image arrays."""
        sdata = _dummy_sdata(image_cyx)
        image_handler = ImageHandler.from_inputs(
            sdata,
            "test",
            images_element_id="hires_image",
            bbox=(10, 29, 5, 24),
        )

        out = image_handler.get_image()

        assert out.dims == ("c", "y", "x")
        assert out.shape == (3, 20, 20)

    def test_get_image_should_use_explicit_channels(self, image_cyx):
        """Explicit bounding boxes crop channel-first image arrays."""
        sdata = _dummy_sdata(image_cyx)
        image_handler = ImageHandler.from_inputs(
            sdata,
            "test",
            images_element_id="hires_image",
            channels=[0, 2],
            bbox=(10, 29, 5, 24),
        )

        out = image_handler.get_image()

        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 20, 20)
