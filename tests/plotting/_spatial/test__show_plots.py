"""Deprecation-focused tests for legacy spatial plotting wrappers."""

from sidus import plotting as pl


class TestShowImageDeprecatedWrapper:
    """ShowImage should only be tested as a deprecated wrapper."""

    def test_should_log_deprecation_warning_on_construction(
        self, mock_sdata_image, caplog
    ):
        """Log deprecation warning when constructing ShowImage."""
        with caplog.at_level("WARNING", logger="sidus"):
            pl.ShowImage(data=mock_sdata_image, images="test_hires_image")
        assert (
            "'ShowImage' is deprecated use 'SpatialPlot' instead."
            in caplog.text
        )

    def test_should_forward_legacy_images_selector(self, mock_sdata_image):
        """Forward legacy selector kwargs through ShowImage wrapper."""
        out = pl.ShowImage(
            data=mock_sdata_image, images_element_id="test_hires_image"
        )
        out.resolve()
        assert out.ehandler.images.element_ids() == ["test_hires_image"]


class TestShowShapesDeprecatedWrapper:
    """ShowShapes should only be tested as a deprecated wrapper."""

    def test_should_log_deprecation_warning_on_construction(
        self, mock_sdata_image, caplog
    ):
        """Log deprecation warning when constructing ShowShapes."""
        with caplog.at_level("WARNING", logger="sidus"):
            pl.ShowShapes(data=mock_sdata_image, shapes="test_shapes")
        assert (
            "'ShowShapes' is deprecated use 'SpatialPlot' instead."
            in caplog.text
        )

    def test_should_forward_legacy_shapes_selector(self, mock_sdata_image):
        """Forward legacy selector kwargs through ShowShapes wrapper."""
        out = pl.ShowShapes(
            data=mock_sdata_image, shapes_element_id="test_shapes"
        )
        out.resolve()
        assert out.ehandler.shapes.element_ids() == ["test_shapes"]
