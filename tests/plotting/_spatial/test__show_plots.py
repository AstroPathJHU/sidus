"""Deprecation-focused tests for legacy spatial plotting wrappers."""

from sidus import plotting as pl
from tests._helpers_tests import _dummy_sdata


class TestShowImageDeprecatedWrapper:
    """ShowImage should only be tested as a deprecated wrapper."""

    def test_should_log_deprecation_warning_on_construction(
        self, image_cyx, caplog
    ):
        """Log deprecation warning when constructing ShowImage."""
        sdata = _dummy_sdata(image_cyx)
        with caplog.at_level("WARNING", logger="sidus"):
            pl.ShowImage(data=sdata, images="test_hires_image")
        assert (
            "'ShowImage' is deprecated use 'SpatialPlot' instead."
            in caplog.text
        )

    def test_should_forward_legacy_images_selector(self, image_cyx):
        """Forward legacy selector kwargs through ShowImage wrapper."""
        sdata = _dummy_sdata(image_cyx)
        out = pl.ShowImage(data=sdata, images_element_id="test_hires_image")
        out.resolve()
        assert out.ehandler.images.element_ids() == ["test_hires_image"]


class TestShowShapesDeprecatedWrapper:
    """ShowShapes should only be tested as a deprecated wrapper."""

    def test_should_log_deprecation_warning_on_construction(
        self, image_cyx, caplog
    ):
        """Log deprecation warning when constructing ShowShapes."""
        sdata = _dummy_sdata(image_cyx)
        with caplog.at_level("WARNING", logger="sidus"):
            pl.ShowShapes(data=sdata, shapes="test_shapes")
        assert (
            "'ShowShapes' is deprecated use 'SpatialPlot' instead."
            in caplog.text
        )

    def test_should_forward_legacy_shapes_selector(self, image_cyx):
        """Forward legacy selector kwargs through ShowShapes wrapper."""
        sdata = _dummy_sdata(image_cyx)
        out = pl.ShowShapes(data=sdata, shapes_element_id="test_shapes")
        out.resolve()
        assert out.ehandler.shapes.element_ids() == ["test_shapes"]
