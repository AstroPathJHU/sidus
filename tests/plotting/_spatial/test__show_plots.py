"""Deprecation-focused tests for legacy spatial plotting wrappers."""

import pytest

from sidus import plotting as pl


class TestShowImageShapesDeprecatedWrappers:
    """ShowImage and ShowShapes are tested only as deprecated wrappers."""

    @pytest.mark.parametrize("wrapper", [pl.ShowImage, pl.ShowShapes], ids=["image", "shapes"])
    def test_logs_deprecation_when_wrapper_constructed(self, sdata_image, caplog, wrapper):
        """Constructing a legacy wrapper logs its deprecation once and builds a SpatialPlot."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = wrapper(data=sdata_image)
        expected = f"'{wrapper.__name__}' is deprecated use 'SpatialPlot' instead."
        assert caplog.text.count(expected) == 1
        assert isinstance(viz, pl.SpatialPlot)
