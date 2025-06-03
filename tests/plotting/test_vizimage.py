"""tests for plotting the images"""

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from sidus import io
from sidus import plotting as pl
from .._helpers_tests import load_rna_sdata

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_visium_image_plot(sampleid_pt15, datafiles):
    """
    Load visium sample as a single sample or as a project
    """
    #
    sample_path = datafiles / sampleid_pt15
    spatialobj = io.load_visium(sampleid_pt15, sample_path, datatype="rna")
    #
    assert pl.ShowImage(sdata=spatialobj).show() is None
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


@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_sdata_image_plot(sampleid_pt15, datafiles):
    """test that a basic sdata object with a non-multiscale image plots"""
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    assert (
        pl.ShowImage(sdata=sdata, image_element_id="pt15_hires_image").show()
        is None
    )
    assert (
        pl.ShowImage(
            sdata=sdata,
            image_element_id="pt15_hires_image",
            bb=[500, 1000, 1000, 1500],
        ).show()
        is None
    )
    #
    plt.close("all")


@pytest.mark.datafiles(FIXTURE_DIR)
def test_show_image_input_errors(sampleid_pt15, datafiles):
    """test that input errors are raised correctly"""
    #
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    #
    with pytest.raises(ValueError, match=r"could not find.*"):
        pl.ShowImage(sdata=sdata, image_element_id="things").show()
    #
    with pytest.raises(ValueError, match=r"image element to plot could not.*"):
        pl.ShowImage(sdata=sdata, sampleid="thing").show()
    #
    with pytest.raises(ValueError, match=r"More than one image.*"):
        pl.ShowImage(sdata=sdata).show()
    #
    with pytest.raises(ValueError, match="no image element in sdata to plot"):
        pl.ShowImage().show()
