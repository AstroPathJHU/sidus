"""Deprecation-focused tests for legacy spatial plotting wrappers."""

import pytest

from sidus import plotting as pl


class TestShowImageShapesDeprecatedWrappers:
    """ShowImage and ShowShapes are tested only as deprecated wrappers."""

    @pytest.mark.parametrize(
        ("wrapper_cls", "legacy_kwarg", "new_name", "element_id"),
        [
            pytest.param(
                pl.ShowImage, "images_element_id", "images", "test_hires_image", id="image"
            ),
            pytest.param(
                pl.ShowShapes, "shapes_element_id", "shapes", "test_shapes", id="shapes"
            ),
        ],
    )
    def test_logs_class_and_kwarg_deprecations_when_wrapper_is_constructed(
        self, mock_sdata_image, caplog, wrapper_cls, legacy_kwarg, new_name, element_id
    ):
        """Constructing a legacy wrapper logs both the class and kwarg deprecations."""
        with caplog.at_level("WARNING", logger="sidus"):
            wrapper_cls(data=mock_sdata_image, **{legacy_kwarg: element_id})
        assert (
            f"'{wrapper_cls.__name__}' is deprecated use 'SpatialPlot' instead." in caplog.text
        )
        assert f"'{legacy_kwarg}' is deprecated use '{new_name}' instead." in caplog.text
