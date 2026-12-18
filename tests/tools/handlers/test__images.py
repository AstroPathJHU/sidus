"""images tests."""

import pytest

from sidus.logging.exceptions import ImageChannelError
from sidus.tools.handlers._images import ImageHandler


class TestImageHandler:
    """``ImageHandler.query`` serves, crops, and channel-selects the resolved images."""

    def test_query_returns_source_images_when_unconfigured(self, sdata_image):
        """Unconfigured, an id or no id serves the source; an unknown id is refused."""
        image_handler = ImageHandler.from_inputs(sdata_image, "test", images="hires_image")

        out = image_handler.query()

        assert image_handler.query("test_hires_image") is sdata_image["test_hires_image"]
        assert list(out) == ["test_hires_image"]
        assert out["test_hires_image"] is sdata_image["test_hires_image"]
        with pytest.raises(ValueError, match="No elements found"):
            image_handler.query("absent_image")

    def test_query_excludes_edge_pixel_when_bbox_edge_is_inside_it(self, sdata_image):
        """A box edge inside a pixel leaves that pixel out of the crop."""
        bbox = (10.5, 29, 5.5, 24)
        image_handler = ImageHandler.from_inputs(
            sdata_image, "test", images="hires_image", bbox=bbox
        )

        out = image_handler.query("test_hires_image")

        assert out.dims == ("c", "y", "x")
        assert out.shape == (3, 19, 19)

    @pytest.mark.parametrize("channels", [[0, 2], ["DAPI", "CD8"]], ids=["index", "label"])
    def test_query_crops_selected_channels_when_channels_given(self, sdata_image, channels):
        """Channels selected by position or by label are kept, cropped to the box."""
        image_handler = ImageHandler.from_inputs(
            sdata_image, "test", images="hires_image", channels=channels, bbox=(10, 29, 5, 24)
        )

        out = image_handler.query("test_hires_image")

        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 20, 20)
        assert list(out.c.values) == ["DAPI", "CD8"]

    @pytest.mark.parametrize(
        ("channels", "match"),
        [([0, "CD8"], "integer\\(s\\) or string\\(s\\)"), ({0, 1}, "an int, string")],
        ids=["mixed", "non-sequence"],
    )
    def test_query_raises_when_channels_are_invalid(self, sdata_image, channels, match):
        """Mixed int and label selectors, or a non-sequence selector, are refused."""
        image_handler = ImageHandler.from_inputs(
            sdata_image, "test", images="hires_image", channels=channels, bbox=(10, 29, 5, 24)
        )

        with pytest.raises(TypeError, match=match):
            image_handler.query("test_hires_image")

    @pytest.mark.parametrize(
        ("image", "channels", "match"),
        [
            (["DAPI", "CD3", "CD8"], ["CD4"], r"\['DAPI', 'CD3', 'CD8'\].*by position"),
            ([0, 1, 2], ["0"], r"\[0, 1, 2\].*by position"),
        ],
        indirect=["image"],
        ids=["label-coordinate", "integer-coordinate"],
    )
    def test_query_lists_c_values_when_channel_name_is_absent(
        self, sdata_image, channels, match
    ):
        """A channel name the ``c`` coordinate lacks is refused, listing its values."""
        image_handler = ImageHandler.from_inputs(
            sdata_image, "test", images="hires_image", channels=channels
        )

        with pytest.raises(ImageChannelError, match=match):
            image_handler.query("test_hires_image")
