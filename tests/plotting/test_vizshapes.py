"""tests for plotting the shapes"""

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from sidus import io
from sidus import plotting as pl
from .._helpers_tests import load_rna_sdata

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_geopandas_shape_plot(sampleid_pt15, datafiles):
    """test that a basic sdata object with a non-multiscale image plots"""
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    #
    assert pl.ShowShapes(shapes_element_id=sdata["pt15"]).show() is None
    # with cmap
    assert (
        pl.ShowShapes(
            shapes_element_id=sdata["pt15"],
            shapes_kwargs={"cmap": "viridis"},
        ).show()
        is None
    )
    # datashader
    assert (
        pl.ShowShapes(
            shapes_element_id=sdata["pt15"],
            shapes_kwargs={"as_datashader": True},
        ).show()
        is None
    )
    # datashader with cmap
    with pytest.raises(ValueError, match=r"The span of ds.agg.*"):
        pl.ShowShapes(
            shapes_element_id=sdata["pt15"],
            shapes_kwargs={"cmap": "viridis", "as_datashader": True},
        ).show()
    #
    plt.close("all")


@pytest.mark.datafiles(FIXTURE_DIR)
def test_visium_shape_plot(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the shapes
    """
    #
    sample_path = datafiles / sampleid_pt15
    spatialobj = io.load_visium(sampleid_pt15, sample_path, datatype="rna")
    #
    assert pl.ShowShapes(sdata=spatialobj, sampleid="pt15").show() is None
    # change fig_kwargs and imshow_kwargs and specify elements
    assert (
        pl.ShowShapes(
            spatialobj,
            shapes_element_id="pt15_spots",
            image_element_id="pt15_image",
            fig_kwargs={"figsize": (4, 3), "dpi": 300},
            imshow_kwargs={"alpha": 0.5},
        ).show()
        is None
    )
    # turn the axes on
    assert (
        pl.ShowShapes(spatialobj, sampleid="pt15", axes_visible=True).show()
        is None
    )
    # bounding box and cmap in shapes_kwargs
    assert (
        pl.ShowShapes(
            spatialobj,
            sampleid="pt15",
            image_element_id="pt15_image",
            bb=[5000, 8000, 15000, 12000],
            fig_kwargs={"figsize": (3, 3), "dpi": 300},
            shapes_kwargs={"cmap": "viridis"},
        ).show()
        is None
    )
    plt.close("all")


@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_sdata_shape_plot(sampleid_pt15, datafiles):
    """test that a basic sdata object with a non-multiscale image plots"""
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    assert (
        pl.ShowShapes(
            sdata=sdata,
            shapes_element_id="pt15",
            image_element_id="pt15_hires_image",
        ).show()
        is None
    )
    assert (
        pl.ShowShapes(
            sdata=sdata,
            shapes_element_id="pt15",
            image_element_id="pt15_hires_image",
            bb=[500, 1000, 1000, 1500],
        ).show()
        is None
    )
    plt.close("all")


def load_astropath_sdata(sampleid, datafiles):
    """Load astropath sdata object"""
    sample_path = datafiles / sampleid
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sampleid,
        image_path=True,
        cells_table_path=True,
        cells_boundaries_path=True,
    )
    return spatialobj


@pytest.mark.datafiles(FIXTURE_DIR)
def test_astropath_shape_plot(sampleid_astropath, datafiles):
    """test that a basic sdata object with a non-multiscale image plots"""
    spatialobj = load_astropath_sdata(sampleid_astropath, datafiles)
    # regular plot
    assert pl.ShowShapes(sdata=spatialobj, sampleid=1).show() is None
    plt.close("all")


@pytest.mark.datafiles(FIXTURE_DIR)
def test_astropath_shape_plot_column(sampleid_astropath, datafiles):
    """test that a basic sdata object with a non-multiscale image plots"""
    spatialobj = load_astropath_sdata(sampleid_astropath, datafiles)
    # color by var
    assert (
        pl.ShowShapes(
            sdata=spatialobj,
            sampleid=1,
            column="meanentirecell520",
            shapes_kwargs={"cmap": "magma"},
        ).show()
        is None
    )
    # column
    assert (
        pl.ShowShapes(
            sdata=spatialobj,
            sampleid=1,
            column="phenotype",
        ).show()
        is None
    )
    #
    color_dict = {
        "FoxP3": (255, 0, 0),
        "CD8FoxP3": (0, 255, 0),
        "CD8": (255, 255, 0),
        "Other": (0, 0, 255),
        "CD163": (255, 0, 255),
        "Tumor": (255, 127, 80),
    }
    # color by a column and specify the color map
    assert (
        pl.ShowShapes(
            sdata=spatialobj,
            sampleid=1,
            column="phenotype",
            shapes_kwargs={"cmap": color_dict},
        ).show()
        is None
    )
    #
    # numeric filter
    assert (
        pl.ShowShapes(
            sdata=spatialobj,
            sampleid=1,
            column="exprphenotype",
            groups={"exprphenotype": [4, 64]},
        ).show()
        is None
    )
    plt.close("all")


@pytest.mark.datafiles(FIXTURE_DIR)
def test_astropath_shape_plot_groups(sampleid_astropath, datafiles):
    """test that a basic sdata object with a non-multiscale image plots"""
    spatialobj = load_astropath_sdata(sampleid_astropath, datafiles)
    # column with single value filter
    assert (
        pl.ShowShapes(
            sdata=spatialobj,
            sampleid=1,
            column="phenotype",
            groups={"phenotype": "CD8"},
        ).show()
        is None
    )
    #
    # column with list filter
    assert (
        pl.ShowShapes(
            sdata=spatialobj,
            sampleid=1,
            column="phenotype",
            groups={"phenotype": ["CD8", "FoxP3"]},
        ).show()
        is None
    )
    plt.close("all")


@pytest.mark.datafiles(FIXTURE_DIR)
def test_astropath_shape_plot_annotations(sampleid_astropath, datafiles):
    """test that a basic sdata object with a non-multiscale image plots"""
    spatialobj = load_astropath_sdata(sampleid_astropath, datafiles)
    # bounding box and column in kwargs
    assert (
        pl.ShowShapes(
            spatialobj,
            sampleid=1,
            bb=(11000, 26000, 12000, 32000),
            shapes_kwargs={
                "annos_kwargs": {"column": "layer", "cmap": "tab10"}
            },
        ).show()
        is None
    )
    #
    plt.close("all")


@pytest.mark.datafiles(FIXTURE_DIR)
def test_show_shapes_input_errors(sampleid_pt15, datafiles):
    """test that input errors are raised correctly"""
    #
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    #
    with pytest.raises(ValueError, match=r"shapes_element_id.*"):
        pl.ShowShapes(sdata=sdata).show()
    #
    with pytest.raises(ValueError, match=r"no shapes found.*"):
        pl.ShowShapes(sdata=sdata, shapes_element_id="thing").show()
    #
    with pytest.raises(TypeError, match=r"sdata must be.*"):
        pl.ShowShapes(sdata=sdata["pt15"]).show()
    #
    with pytest.raises(TypeError, match=r"sdata must be.*"):
        pl.ShowShapes(sdata=sdata["pt15_rna"]).show()
    #
    with pytest.raises(ValueError, match=r"table name input.*"):
        pl.ShowShapes(
            sdata=sdata,
            shapes_element_id="pt15",
            table_name="pt15_rna",
            column="things",
        ).show()
    #
    with pytest.raises(ValueError, match=r"table could not be found with.*"):
        pl.ShowShapes(
            sdata=sdata, shapes_element_id="pt15", column="things"
        ).show()
