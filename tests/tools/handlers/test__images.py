"""images tests."""

import pytest

from sidus.tools.handlers._images import ImageHandler


class TestImageHandler:
    """Tests for `ImageHandler`."""

    def test_get_image_should_return_dataarray_without_multiscale(
        self, mock_sdata_image_param
    ):
        """Non-multiscale images return directly when no scale is requested."""
        image_handler = ImageHandler.from_inputs(
            mock_sdata_image_param, "test", images="hires_image"
        )

        out = image_handler.get_image()
        assert out is mock_sdata_image_param["test_hires_image"]

    def test_get_image_should_use_explicit_bounding_box(self, mock_sdata_image_param):
        """Explicit bounding boxes crop channel-first image arrays."""
        image_handler = ImageHandler.from_inputs(
            mock_sdata_image_param,
            "test",
            images="hires_image",
            bbox=(10, 29, 5, 24),
        )
        n_channels = mock_sdata_image_param["test_hires_image"].shape[0]

        out = image_handler.get_image()

        assert out.dims == ("c", "y", "x")
        assert out.shape == (n_channels, 20, 20)

    def test_get_image_should_use_explicit_bounding_box_non_centered(
        self, mock_sdata_image_param
    ):
        """Explicit bounding boxes crop channel-first image arrays."""
        image_handler = ImageHandler.from_inputs(
            mock_sdata_image_param,
            "test",
            images="hires_image",
            bbox=(10.5, 29, 5.5, 24),
        )
        n_channels = mock_sdata_image_param["test_hires_image"].shape[0]
        out = image_handler.get_image()

        assert out.dims == ("c", "y", "x")
        assert out.shape == (n_channels, 19, 19)

    def test_get_image_should_use_explicit_channels(self, mock_sdata_image_param):
        """Explicit bounding boxes crop channel-first image arrays."""
        n_channels = mock_sdata_image_param["test_hires_image"].shape[0]
        if n_channels < 3:
            pytest.skip("Test requires at least 3 channels in fixture image.")
        #
        image_handler = ImageHandler.from_inputs(
            mock_sdata_image_param,
            "test",
            images="hires_image",
            channels=[0, 2],
            bbox=(10, 29, 5, 24),
        )

        out = image_handler.get_image()

        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 20, 20)

    def test_get_image_should_use_named_channels(self, mock_sdata_image_param):
        """Named channels should resolve via xarray label-based selection."""
        n_channels = mock_sdata_image_param["test_hires_image"].shape[0]
        if n_channels < 3:
            pytest.skip("Test requires at least 3 channels in fixture image.")
        image_handler = ImageHandler.from_inputs(
            mock_sdata_image_param,
            "test",
            images="hires_image",
            channels=["Channel_0", "Channel_2"],
            bbox=(10, 29, 5, 24),
        )

        out = image_handler.get_image()

        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 20, 20)
        assert list(out.c.values) == ["Channel_0", "Channel_2"]

    def test_get_image_should_raise_for_mixed_channel_types(self, mock_sdata_image_param):
        """Mixed integer/string channel selectors are rejected."""
        image_handler = ImageHandler.from_inputs(
            mock_sdata_image_param,
            "test",
            images="hires_image",
            channels=[0, "Channel_2"],
            bbox=(10, 29, 5, 24),
        )

        with pytest.raises(TypeError, match="Channels must be integer"):
            image_handler.get_image()

    def test_get_image_should_raise_for_non_sequence_channels(self, mock_sdata_image_param):
        """Channel selectors must be int/string or list/tuple of those."""
        n_channels = mock_sdata_image_param["test_hires_image"].shape[0]
        if n_channels < 3:
            pytest.skip("Test requires at least 3 channels in fixture image.")
        image_handler = ImageHandler.from_inputs(
            mock_sdata_image_param,
            "test",
            images="hires_image",
            channels={0, 1},
            bbox=(10, 29, 5, 24),
        )

        with pytest.raises(TypeError, match="Channels must be an int, string"):
            image_handler.get_image()
