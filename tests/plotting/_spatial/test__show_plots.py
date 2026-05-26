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

from ..._helpers_tests import (
    load_rna_sdata,
    load_astropath_plotting_sdata,
    _dummy_sdata,
    _translated_cs,
)


class TestShowImage:
    """Tests for `ShowImage`."""

    @staticmethod
    def _assert_show_image_deprecation_logged(caplog) -> None:
        """Assert ShowImage class deprecation warning was logged."""
        assert (
            "'ShowImage' is deprecated use 'SpatialPlot' instead."
            in caplog.text
        )

    def test_show_image_deprecation_warning_logged_but_still_renders(
        self, mock_sdata_image, caplog
    ):
        """ShowImage should log deprecation warning on construction."""
        with caplog.at_level("WARNING", logger="sidus"):
            assert (
                pl.ShowImage(
                    mock_sdata_image,
                    bb=[12, 12, 24, 24],
                    fig_kwargs={"figsize": (3, 3), "dpi": 300},
                ).show()
                is None
            )
        self._assert_show_image_deprecation_logged(caplog)
        assert "'bb' is deprecated use 'bbox' instead." in caplog.text
        #
        plt.close("all")

    def test_image_plots_when_multiple_images_and_elements_are_provided(
        self, mock_sdata_image, caplog
    ):
        """test that a basic sdata object with a non-multiscale image plots"""
        sdata = mock_sdata_image
        with caplog.at_level("WARNING", logger="sidus"):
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
        self._assert_show_image_deprecation_logged(caplog)
        assert (
            "'images_element_id' is deprecated use 'images' instead."
            in caplog.text
        )
        assert "'bb' is deprecated use 'bbox' instead." in caplog.text
        #
        plt.close("all")

    def test_spatial_image_plot_accepts_canonical_images_argument(
        self, image_cyx
    ):
        """ShowImage should accept canonical `images` selector input."""
        sdata = _dummy_sdata(image_cyx)
        assert (
            pl.ShowImage(data=sdata, images="test_hires_image").show() is None
        )

    def test_constructor_does_not_render_before_show(self, image_cyx):
        """Constructor should not render image artists before show()."""
        sdata = _dummy_sdata(image_cyx)
        out = pl.ShowImage(data=sdata, images="test_hires_image")
        assert out.plot_context.ax is None

    def test_image_plots_when_one_image_is_provided(self, mock_sdata_image):
        """
        Load visium sample as a single sample or as a project
        """
        #
        sdata = mock_sdata_image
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
        plt.close("all")

    def test_multiple_images_plot_when_plotted_together(self, mock_sdata_image):
        """test for plotting multiple images together"""
        #
        show_image = pl.ShowImage(data=mock_sdata_image)
        assert show_image.show() is None
        #
        assert len(show_image.ehandler.images.element_ids()) == 2
        assert show_image.coordinate_system == "global"


class TestShowImageCompat:
    """Compatibility tests for deprecated `ShowImage`."""

    def test_show_image_emits_deprecation_warning(self, image_cyx, caplog):
        """ShowImage should log deprecation warning on construction."""
        sdata = _dummy_sdata(image_cyx)
        with caplog.at_level("WARNING", logger="sidus"):
            pl.ShowImage(
                data=sdata,
                images="test_hires_image",
            )
        assert (
            "'ShowImage' is deprecated use 'SpatialPlot' instead."
            in caplog.text
        )

    def test_show_image_forwards_images_element_id(self, image_cyx):
        """
        Legacy `images_element_id` should map to canonical image selection.
        """
        sdata = _dummy_sdata(image_cyx)
        out = pl.ShowImage(data=sdata, images_element_id="test_hires_image")
        out.resolve()
        assert out.ehandler.images.element_ids() == ["test_hires_image"]

    def test_show_image_translates_bb_to_bbox(self, image_cyx):
        """Legacy `bb` alias should be translated to bbox context."""
        sdata = _dummy_sdata(image_cyx)
        out = pl.ShowImage(
            data=sdata, images="test_hires_image", bb=(1, 2, 3, 4)
        )
        assert out.plot_context.context.bbox == BBox.from_input((1, 2, 3, 4))

    def test_show_image_raises_when_both_bb_and_bbox_are_set(self, image_cyx):
        """
        Legacy and canonical bbox args should not be accepted together.
        """
        sdata = _dummy_sdata(image_cyx)
        with pytest.raises(
            TypeError,
            match=(
                "Received both deprecated argument 'bb' "
                "and replacement argument 'bbox'."
            ),
        ):
            pl.ShowImage(
                data=sdata,
                images="test_hires_image",
                bb=(1, 2, 3, 4),
                bbox=(2, 3, 4, 5),
            )


class TestShowImageErrors:
    """Tests for `ShowImage` errors"""

    def test_element_id_input_errors_raised_when_element_id_is_not_found(
        self, mock_sdata_image
    ):
        """test that input errors are raised correctly"""
        #
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            pl.ShowImage(
                data=mock_sdata_image,
                sampleid=None,
                images_element_id="nonexistent",
            ).show()

    def test_sampleid_input_errors_raised_when_sampleid_is_not_found(
        self, mock_sdata_image
    ):
        """test that input errors are raised correctly"""
        #
        with pytest.raises(
            ValueError, match=r"No elements found for provided inputs.*"
        ):
            pl.ShowImage(data=mock_sdata_image, sampleid="nonexistent").show()

    def test_no_common_coordinate_system_error_raised_when_not_found(
        self, mock_sdata_image
    ):
        """test for"""
        #
        mock_sdata_image["test2_image"] = mock_sdata_image[
            "test_hires_image"
        ].copy()
        _translated_cs(mock_sdata_image["test2_image"])
        #
        with pytest.raises(
            ValueError, match=r"No common coordinate system found across.*"
        ):
            pl.ShowImage(data=mock_sdata_image, sampleid=None).show()

    def test_empty_input_errors_raised_when_no_images_provided(self):
        """test error is raise on empty input"""
        with pytest.raises(
            ValueError, match=r"No elements found for provided inputs.*"
        ):
            pl.ShowImage().show()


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
                shapes=gdf,
                shapes_kwargs={"cmap": "viridis"},
            ).show()
            is None
        )
        # datashader
        assert (
            pl.ShowShapes(
                shapes=gdf,
                shapes_kwargs={"as_datashader": True},
            ).show()
            is None
        )
        # datashader with cmap
        with pytest.raises(ValueError, match=r"The span of ds.agg.*"):
            pl.ShowShapes(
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
        assert pl.ShowShapes(data=spatialobj, sampleid="pt15").show() is None
        # change fig_kwargs and imshow_kwargs and specify elements
        assert (
            pl.ShowShapes(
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
            pl.ShowShapes(spatialobj, sampleid="pt15", axes_visible=True).show()
            is None
        )
        # bounding box and cmap in shapes_kwargs
        assert (
            pl.ShowShapes(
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
        spatial_plot_1 = pl.ShowShapes(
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
        spatial_plot = pl.ShowShapes(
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
        assert pl.ShowShapes(data=spatialobj, sampleid=1).show() is None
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
            pl.ShowShapes(
                data=spatialobj,
                sampleid=1,
                column="meanentirecell520",
                shapes_kwargs={"cmap": "magma"},
            ).show()
            is None
        )
        # column in obs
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
        # color by a obs column and specify the color map as a dict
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
        bbox = [
            np.float64(13276.0),
            np.float64(38076.0),
            np.float64(9074.0),
            np.float64(31914.0),
        ]
        spatial_plot = pl.ShowShapes(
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
        spatial_plot = pl.ShowShapes(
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


class TestShowShapesErrors:
    """Tests for `ShowShapes` errors."""

    def test_element_id_input_error(self, image_cyx):
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            pl.ShowShapes(data=sdata, shapes="nonexistent").show()

    def test_table_column_lookup_input_error(self, image_cyx):
        #
        sdata = _dummy_sdata(image_cyx)
        #
        with pytest.raises(ValueError, match=r"No tables found matching.*"):
            pl.ShowShapes(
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
            pl.ShowShapes(
                data=sdata, shapes="test_shapes", column="things"
            ).show()
