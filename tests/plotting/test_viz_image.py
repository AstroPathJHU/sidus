# pylint: disable=protected-access
"""tests for plotting the images"""

import matplotlib.pyplot as plt
import pytest

from sidus import io
from sidus.logging.exceptions import ElementLookupError
from sidus import plotting as pl

from .._helpers_tests import load_rna_sdata, _translated_cs


class TestShowImage:
    """Tests for `ShowImage`."""

    def test_visium_image_plot(self, sampleid_pt15, datafiles):
        """
        Load visium sample as a single sample or as a project
        """
        #
        sample_path = datafiles / sampleid_pt15
        spatialobj = io.load_visium(sampleid_pt15, sample_path, datatype="rna")
        #
        assert pl.ShowImage(data=spatialobj).show() is None
        # change fig_kwargs and imshow_kwargs
        assert (
            pl.ShowImage(
                spatialobj,
                fig_kwargs={"figsize": (4, 3), "dpi": 300},
                imshow_kwargs={"alpha": 0.5},
            ).show()
            is None
        )
        # turn the axes on
        assert pl.ShowImage(spatialobj, axes_visible=True).show() is None
        # bounding box
        assert (
            pl.ShowImage(
                spatialobj,
                bb=[5000, 8000, 15000, 12000],
                fig_kwargs={"figsize": (3, 3), "dpi": 300},
            ).show()
            is None
        )
        #
        plt.close("all")

    def test_basic_sdata_image_plot(self, sampleid_pt15, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        assert (
            pl.ShowImage(
                data=sdata, images_element_id="pt15_hires_image"
            ).show()
            is None
        )
        assert (
            pl.ShowImage(
                data=sdata,
                images_element_id="pt15_hires_image",
                bb=[500, 1000, 1000, 1500],
            ).show()
            is None
        )
        #
        plt.close("all")

    def test_multiple_images(self, sampleid_pt15, datafiles):
        """test for"""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        show_image = pl.ShowImage(data=sdata)
        assert len(show_image._images.elements) == 2
        assert show_image.coordinate_system == sampleid_pt15


class TestShowImageErrors:
    """Tests for `ShowImage` errors"""

    def test_element_id_input_errors(self, sampleid_pt15, datafiles):
        """test that input errors are raised correctly"""
        #
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            pl.ShowImage(
                data=sdata, sampleid=None, images_element_id="nonexistent"
            )

    def test_sampleid_input_errors(self, sampleid_pt15, datafiles):
        """test that input errors are raised correctly"""
        #
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        with pytest.raises(
            ElementLookupError, match=r"No images found for requested ids.*"
        ):
            pl.ShowImage(
                data=sdata, sampleid="nonexistent", images_element_id=None
            )

    def test_multiple_images_no_common_coordinate_system_error(
        self, sampleid_pt15, datafiles
    ):
        """test for"""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        sdata["pt16_image"] = sdata["pt15_hires_image"].copy()
        _translated_cs(sdata["pt16_image"])
        #
        with pytest.raises(
            ValueError, match=r"No common coordinate system found across.*"
        ):
            pl.ShowImage(data=sdata)

    def test_empty_input_errors(self):
        """test error is raise on empty input"""
        with pytest.raises(
            ElementLookupError, match=r"No images found for requested ids.*"
        ):
            pl.ShowImage()
