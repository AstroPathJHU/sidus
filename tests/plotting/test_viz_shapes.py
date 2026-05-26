# pylint: skip-file
# flake8: noqa

"""tests for plotting the shapes"""

import matplotlib

matplotlib.use("Agg")

# pylint: disable=C0413
import matplotlib.pyplot as plt
import numpy as np
from geopandas import GeoDataFrame
import pytest

from sidus import io
from sidus import plotting as pl
from sidus.tools.sdata_utils import BBox

from .._helpers_tests import (
    load_rna_sdata,
    load_astropath_plotting_sdata,
    _dummy_sdata,
)


class TestShowShapes:
    """basic tests for show shapes class"""

    def test_geopandas_shape_plot(self, sampleid_pt15, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        #
        gdf = GeoDataFrame(sdata["pt15"])
        assert pl.SpatialShapesPlot(shapes_element_id=gdf).show() is None
        # with cmap
        assert (
            pl.SpatialShapesPlot(
                shapes=gdf,
                shapes_kwargs={"cmap": "viridis"},
            ).show()
            is None
        )
        # datashader
        assert (
            pl.SpatialShapesPlot(
                shapes=gdf,
                shapes_kwargs={"as_datashader": True},
            ).show()
            is None
        )
        # datashader with cmap
        with pytest.raises(ValueError, match=r"The span of ds.agg.*"):
            pl.SpatialShapesPlot(
                shapes=gdf,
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
        assert (
            pl.SpatialShapesPlot(data=spatialobj, sampleid="pt15").show()
            is None
        )
        # change fig_kwargs and imshow_kwargs and specify elements
        assert (
            pl.SpatialShapesPlot(
                spatialobj,
                shapes="pt15_spots",
                images="pt15_image",
                fig_kwargs={"figsize": (4, 3), "dpi": 300},
                imshow_kwargs={"alpha": 0.5},
            ).show()
            is None
        )
        # turn the axes on
        assert (
            pl.SpatialShapesPlot(
                spatialobj, sampleid="pt15", axes_visible=True
            ).show()
            is None
        )
        # bounding box and cmap in shapes_kwargs
        assert (
            pl.SpatialShapesPlot(
                spatialobj,
                sampleid="pt15",
                images="pt15_image",
                bbox=[5000, 8000, 15000, 12000],
                fig_kwargs={"figsize": (3, 3), "dpi": 300},
                shapes_kwargs={"cmap": "viridis"},
            ).show()
            is None
        )
        plt.close("all")

    def test_no_multiscale_image_shape_plots(self, sampleid_pt15, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        spatial_plot_1 = pl.SpatialShapesPlot(
            data=sdata,
            shapes="pt15",
            images="pt15_hires_image",
            coordinate_system="pt15_downscaled_hires",
        )
        spatial_plot_1.resolve()
        assert spatial_plot_1.plot_context.context.bbox == BBox.from_input(
            [0, np.float64(1870.0), 0, np.float64(2000.0)]
        )
        assert spatial_plot_1.show() is None
        #
        bbox = [0, 500, 500, 1500]
        spatial_plot = pl.SpatialShapesPlot(
            data=sdata,
            shapes="pt15",
            images="pt15_hires_image",
            coordinate_system="pt15_downscaled_hires",
            bbox=bbox,
        )
        #
        assert spatial_plot.plot_context.context.bbox == BBox.from_input(bbox)
        spatial_plot.resolve()
        assert spatial_plot.plot_context.context.bbox == BBox.from_input(bbox)
        #
        assert spatial_plot.ehandler.shapes.get_bbox("pt15") == BBox.from_input(
            bbox
        )
        assert spatial_plot.show() is None

        plt.close("all")


class TestShowShapesAstroPath:
    """Tests for `ShowShapes` astropath plotting."""

    def test_astropath_shape_plot(self, sampleid_astropath, datafiles):
        """test that a basic sdata object with a non-multiscale image plots"""
        spatialobj = load_astropath_plotting_sdata(
            sampleid_astropath, datafiles
        )
        # regular plot
        assert pl.SpatialShapesPlot(data=spatialobj, sampleid=1).show() is None
        plt.close("all")

    def test_astropath_shape_plots_when_column_is_specified(
        self, sampleid_astropath, datafiles
    ):
        """test that a basic sdata object with a non-multiscale image plots"""
        spatialobj = load_astropath_plotting_sdata(
            sampleid_astropath, datafiles
        )
        # column in var
        assert (
            pl.SpatialShapesPlot(
                data=spatialobj,
                sampleid=1,
                column="meanentirecell520",
                shapes_kwargs={"cmap": "magma"},
            ).show()
            is None
        )
        # column in obs
        assert (
            pl.SpatialShapesPlot(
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
        # color by a obs column and specify the color map as a dict
        assert (
            pl.SpatialShapesPlot(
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
            pl.SpatialShapesPlot(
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
            pl.SpatialShapesPlot(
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
            pl.SpatialShapesPlot(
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
        bbox = [
            np.float64(13276.0),
            np.float64(38076.0),
            np.float64(9074.0),
            np.float64(31914.0),
        ]
        spatial_plot = pl.SpatialShapesPlot(
            data=spatialobj,
            sampleid=1,
            shapes_kwargs={
                "annos_kwargs": {"column": "layer", "cmap": "tab10"}
            },
        )
        spatial_plot.resolve()
        #
        assert BBox.from_input(bbox) == spatial_plot.plot_context.context.bbox
        assert spatial_plot.show() is None
        #
        bbox = [14000, 20000, 10000, 20000]
        spatial_plot = pl.SpatialShapesPlot(
            data=spatialobj,
            sampleid=1,
            shapes_kwargs={
                "annos_kwargs": {"column": "layer", "cmap": "tab10"}
            },
            bbox=bbox,
        )
        #
        spatial_plot.resolve()
        assert BBox.from_input(bbox) == spatial_plot.plot_context.context.bbox
        assert spatial_plot.show() is None
        #
        plt.close("all")


class TestSpatialShapesPlotErrors:
    """Tests for `SpatialShapesPlot` errors."""

    def test_show_shapes_input_errors(self, image_cyx):
        """test that input errors are raised correctly"""
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(
            ValueError, match=r"No shapes found for requested ids.*"
        ):
            pl.SpatialShapesPlot(data=sdata).show()
        #

    def test_element_id_input_error(self, image_cyx):
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            pl.SpatialShapesPlot(data=sdata, shapes="nonexistent").show()

    def test_table_column_lookup_input_error(self, image_cyx):
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(ValueError, match=r"No tables found matching.*"):
            pl.SpatialShapesPlot(
                data=sdata,
                shapes="test_shapes",
                table_name="test_rna",
                column="nonexistent",
            ).show()

    def test_table_name_lookup_input_error(self, image_cyx):
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(ValueError, match=r"No tables found matching.*"):
            pl.SpatialShapesPlot(
                data=sdata, shapes="test_shapes", column="things"
            ).show()
