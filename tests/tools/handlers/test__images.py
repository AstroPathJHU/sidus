"""images tests."""

import pytest

from sidus.testing import SpatialDataConfig, create_sdata
from sidus.tools.handlers._images import ImageHandler


class TestImageHandler:
    """Tests for `ImageHandler`."""

    def test_query_should_return_dataarray_without_multiscale(self, multichannel_images_1_3_4):
        """Non-multiscale images return directly when no scale is requested."""
        data = create_sdata(SpatialDataConfig(image=multichannel_images_1_3_4))
        image_handler = ImageHandler.from_inputs(data, "test", images="hires_image")

        out = image_handler.query("test_hires_image")
        assert out is data["test_hires_image"]

    def test_query_without_element_id_returns_each_image_by_id(self, multichannel_images_3_4):
        """No element id selects every resolved image; an unresolved id is refused."""
        data = create_sdata(SpatialDataConfig(image=multichannel_images_3_4))
        image_handler = ImageHandler.from_inputs(data, "test", images="hires_image")

        out = image_handler.query()

        assert list(out) == ["test_hires_image"]
        assert out["test_hires_image"] is data["test_hires_image"]
        with pytest.raises(ValueError, match="No elements found"):
            image_handler.query("absent_image")

    @pytest.mark.parametrize(
        ("bbox", "expected"),
        [
            pytest.param((10, 29, 5, 24), (20, 20), id="centered_bbox"),
            pytest.param((10.5, 29, 5.5, 24), (19, 19), id="non-centered_bbox"),
        ],
    )
    def test_query_should_use_explicit_bounding_box(
        self, multichannel_images_1_3_4, bbox, expected
    ):
        """Explicit bounding boxes crop channel-first image arrays."""
        image_handler = ImageHandler.from_inputs(
            create_sdata(SpatialDataConfig(image=multichannel_images_1_3_4)),
            "test",
            images="hires_image",
            bbox=bbox,
        )
        n_channels = multichannel_images_1_3_4.shape[0]
        out = image_handler.query("test_hires_image")

        assert out.dims == ("c", "y", "x")
        assert out.shape == (n_channels, *expected)

    def test_query_should_use_explicit_channels(self, multichannel_images_3_4):
        """Explicit bounding boxes crop channel-first image arrays."""
        image_handler = ImageHandler.from_inputs(
            create_sdata(SpatialDataConfig(image=multichannel_images_3_4)),
            "test",
            images="hires_image",
            channels=[0, 2],
            bbox=(10, 29, 5, 24),
        )

        out = image_handler.query("test_hires_image")

        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 20, 20)

    def test_query_should_use_named_channels(self, multichannel_images_3_4):
        """Named channels should resolve via xarray label-based selection."""
        image_handler = ImageHandler.from_inputs(
            create_sdata(SpatialDataConfig(image=multichannel_images_3_4)),
            "test",
            images="hires_image",
            channels=["Channel_0", "Channel_2"],
            bbox=(10, 29, 5, 24),
        )

        out = image_handler.query("test_hires_image")

        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 20, 20)
        assert list(out.c.values) == ["Channel_0", "Channel_2"]

    def test_query_should_raise_for_mixed_channel_types(self, multichannel_images_1_3_4):
        """Mixed integer/string channel selectors are rejected."""
        image_handler = ImageHandler.from_inputs(
            create_sdata(SpatialDataConfig(image=multichannel_images_1_3_4)),
            "test",
            images="hires_image",
            channels=[0, "Channel_2"],
            bbox=(10, 29, 5, 24),
        )

        with pytest.raises(TypeError, match="Channels must be integer"):
            image_handler.query("test_hires_image")

    def test_query_should_raise_for_non_sequence_channels(self, multichannel_images_3_4):
        """Channel selectors must be int/string or list/tuple of those."""
        image_handler = ImageHandler.from_inputs(
            create_sdata(SpatialDataConfig(image=multichannel_images_3_4)),
            "test",
            images="hires_image",
            channels={0, 1},
            bbox=(10, 29, 5, 24),
        )

        with pytest.raises(TypeError, match="Channels must be an int, string"):
            image_handler.query("test_hires_image")
