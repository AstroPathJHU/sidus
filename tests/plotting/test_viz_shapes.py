# pylint: skip-file
# flake8: noqa

"""tests for plotting the shapes"""

import matplotlib

matplotlib.use("Agg")

# pylint: disable=C0413
import matplotlib.pyplot as plt
from geopandas import GeoDataFrame
import pytest

from sidus import io
from sidus.logging.exceptions import ElementLookupError
from sidus import plotting as pl

from .._helpers_tests import load_rna_sdata, load_astropath_plotting_sdata


class TestShowShapes:
    """basic tests for show shapes class"""

    def test_geopandas_shape_plot(self, sampleid_pt15, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        gdf = GeoDataFrame(sdata["pt15"])
        assert pl.ShowShapes(shapes_element_id=gdf).show() is None
        # with cmap
        assert (
            pl.ShowShapes(
                shapes_element_id=gdf,
                shapes_kwargs={"cmap": "viridis"},
            ).show()
            is None
        )
        # datashader
        assert (
            pl.ShowShapes(
                shapes_element_id=gdf,
                shapes_kwargs={"as_datashader": True},
            ).show()
            is None
        )
        # datashader with cmap
        with pytest.raises(ValueError, match=r"The span of ds.agg.*"):
            pl.ShowShapes(
                shapes_element_id=gdf,
                shapes_kwargs={"cmap": "viridis", "as_datashader": True},
            ).show()
        #
        plt.close("all")

    def test_visium_shape_plot(self, sampleid_pt15, datafiles):
        """
        Load visium sample and plot the shapes
        """
        #
        sample_path = datafiles / sampleid_pt15
        spatialobj = io.load_visium(sampleid_pt15, sample_path, datatype="rna")
        #
        assert pl.ShowShapes(data=spatialobj, sampleid="pt15").show() is None
        # change fig_kwargs and imshow_kwargs and specify elements
        assert (
            pl.ShowShapes(
                spatialobj,
                shapes_element_id="pt15_spots",
                images_element_id="pt15_image",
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
                images_element_id="pt15_image",
                bb=[5000, 8000, 15000, 12000],
                fig_kwargs={"figsize": (3, 3), "dpi": 300},
                shapes_kwargs={"cmap": "viridis"},
            ).show()
            is None
        )
        plt.close("all")

    def test_no_multiscale_image_shape_plots(self, sampleid_pt15, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        assert (
            pl.ShowShapes(
                data=sdata,
                shapes_element_id="pt15",
                images_element_id="pt15_hires_image",
            ).show()
            is None
        )
        assert (
            pl.ShowShapes(
                data=sdata,
                shapes_element_id="pt15",
                images_element_id="pt15_hires_image",
                bb=[500, 1000, 1000, 1500],
            ).show()
            is None
        )
        plt.close("all")
        print("test_basic_sdata_shape_plot passed")


class TestShowShapesAstroPath:
    """Tests for `ShowShapes` astropath plotting."""

    def test_astropath_shape_plot(self, sampleid_astropath, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        spatialobj = load_astropath_plotting_sdata(
            sampleid_astropath, datafiles
        )
        # regular plot
        print("test_astropath_shape_plot")
        assert pl.ShowShapes(data=spatialobj, sampleid=1).show() is None
        print("test_astropath_shape_plot passed")
        plt.close("all")

    def test_astropath_shape_plot_column(self, sampleid_astropath, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        spatialobj = load_astropath_plotting_sdata(
            sampleid_astropath, datafiles
        )
        # color by var
        assert (
            pl.ShowShapes(
                data=spatialobj,
                sampleid=1,
                column="meanentirecell520",
                shapes_kwargs={"cmap": "magma"},
            ).show()
            is None
        )
        # column
        assert (
            pl.ShowShapes(
                data=spatialobj,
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
                data=spatialobj,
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
                data=spatialobj,
                sampleid=1,
                column="exprphenotype",
                groups={"exprphenotype": [4, 64]},
            ).show()
            is None
        )
        plt.close("all")

    def test_astropath_shape_plot_groups(self, sampleid_astropath, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        spatialobj = load_astropath_plotting_sdata(
            sampleid_astropath, datafiles
        )
        # column with single value filter
        assert (
            pl.ShowShapes(
                data=spatialobj,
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
                data=spatialobj,
                sampleid=1,
                column="phenotype",
                groups={"phenotype": ["CD8", "FoxP3"]},
            ).show()
            is None
        )
        plt.close("all")

    def test_astropath_shape_plot_annotations(
        self, sampleid_astropath, datafiles
    ):
        """test that a basic sdata object with a non-multiscale image plots"""
        spatialobj = load_astropath_plotting_sdata(
            sampleid_astropath, datafiles
        )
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


class TestShowShapesErrors:
    """Tests for `ShowShapes` errors."""

    def test_show_shapes_input_errors(self, sampleid_pt15, datafiles):
        """test that input errors are raised correctly"""
        #
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        with pytest.raises(
            ElementLookupError, match=r"No shapes found for requested ids.*"
        ):
            pl.ShowShapes(data=sdata).show()
        #

    def test_element_id_input_error(self, sampleid_pt15, datafiles):
        #
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            pl.ShowShapes(data=sdata, shapes_element_id="nonexistent").show()

    def test_table_column_lookup_input_error(self, sampleid_pt15, datafiles):
        #
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        with pytest.raises(
            ElementLookupError, match=r"No tables found for requested ids.*"
        ):
            pl.ShowShapes(
                data=sdata,
                shapes_element_id="pt15",
                table_name="pt15_rna",
                column="nonexistent",
            ).show()

    def test_table_name_lookup_input_error(self, sampleid_pt15, datafiles):
        #
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        with pytest.raises(
            ElementLookupError, match=r"No tables found for requested ids.*"
        ):
            pl.ShowShapes(
                data=sdata, shapes_element_id="pt15", column="things"
            ).show()
