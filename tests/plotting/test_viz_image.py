# pylint: disable=protected-access
"""tests for plotting the images"""

import matplotlib.pyplot as plt
import pytest

from sidus import plotting as pl

from .._helpers_tests import _translated_cs, _dummy_sdata


class TestShowImage:
    """Tests for `ShowImage`."""

    def test_image_plots_when_one_image_is_provided(self, image_cyx):
        """
        Load visium sample as a single sample or as a project
        """
        #
        sdata = _dummy_sdata(image_cyx)
        del sdata["test_lowres_image"]
        #
        assert pl.ShowImage(data=sdata).show() is None
        # change fig_kwargs and imshow_kwargs
        assert (
            pl.ShowImage(
                sdata,
                fig_kwargs={"figsize": (4, 3), "dpi": 300},
                imshow_kwargs={"alpha": 0.5},
            ).show()
            is None
        )
        # turn the axes on
        assert pl.ShowImage(sdata, axes_visible=True).show() is None
        # bounding box
        assert (
            pl.ShowImage(
                sdata,
                bb=[12, 12, 24, 24],
                fig_kwargs={"figsize": (3, 3), "dpi": 300},
            ).show()
            is None
        )
        #
        plt.close("all")

    def test_image_plots_when_multiple_images_and_elements_are_provided(
        self, image_cyx
    ):
        """test that a basic sdata object with a non-multiscale image plots"""
        sdata = _dummy_sdata(image_cyx)
        assert (
            pl.ShowImage(
                data=sdata, images_element_id="test_hires_image"
            ).show()
            is None
        )
        assert (
            pl.ShowImage(
                data=sdata,
                images_element_id="test_hires_image",
                bb=[12, 12, 24, 24],
            ).show()
            is None
        )
        #
        plt.close("all")

    def test_multiple_images_plot_when_plotted_together(self, image_cyx):
        """test for"""
        sdata = _dummy_sdata(image_cyx)
        #
        show_image = pl.ShowImage(data=sdata)
        assert len(show_image.ehandler.images.element_ids()) == 2
        assert show_image.coordinate_system == "global"


class TestShowImageErrors:
    """Tests for `ShowImage` errors"""

    def test_element_id_input_errors_raised_when_element_id_is_not_found(
        self, image_cyx
    ):
        """test that input errors are raised correctly"""
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            pl.ShowImage(
                data=sdata, sampleid=None, images_element_id="nonexistent"
            )

    def test_sampleid_input_errors_raised_when_sampleid_is_not_found(
        self, image_cyx
    ):
        """test that input errors are raised correctly"""
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(
            ValueError, match=r"No images found for requested ids.*"
        ):
            pl.ShowImage(data=sdata, sampleid="nonexistent")

    def test_no_common_coordinate_system_error_raised_when_not_found(
        self, image_cyx
    ):
        """test for"""
        sdata = _dummy_sdata(image_cyx)
        #
        sdata["test2_image"] = sdata["test_hires_image"].copy()
        _translated_cs(sdata["test2_image"])
        #
        with pytest.raises(
            ValueError, match=r"No common coordinate system found across.*"
        ):
            pl.ShowImage(data=sdata)

    def test_empty_input_errors_raised_when_no_images_provided(self):
        """test error is raise on empty input"""
        with pytest.raises(
            ValueError, match=r"No images found for requested ids.*"
        ):
            pl.ShowImage()
