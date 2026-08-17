"""Deprecation-focused tests for legacy spatial plotting wrappers."""

from sidus import plotting as pl


class TestShowImageShapesDeprecatedWrappers:
    """ShowImage should only be tested as a deprecated wrapper."""

    def test_should_log_deprecation_warning_on_show_image_construction(
        self, mock_sdata_image, caplog
    ):
        """Log deprecation warning when constructing ShowImage."""
        with caplog.at_level("WARNING", logger="sidus"):
            pl.ShowImage(data=mock_sdata_image, images_element_id="test_hires_image")
        assert "'ShowImage' is deprecated use 'SpatialPlot' instead." in caplog.text
        assert "'images_element_id' is deprecated use 'images' instead." in caplog.text

    def test_should_log_deprecation_warning_on_show_shapes_construction(
        self, mock_sdata_image, caplog
    ):
        """Log deprecation warning when constructing ShowShapes."""
        with caplog.at_level("WARNING", logger="sidus"):
            pl.ShowShapes(data=mock_sdata_image, shapes_element_id="test_shapes")
        assert "'ShowShapes' is deprecated use 'SpatialPlot' instead." in caplog.text
        assert "'shapes_element_id' is deprecated use 'shapes' instead." in caplog.text
