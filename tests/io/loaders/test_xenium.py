"""Tests for loading Xenium Onboard Analysis (XOA) outputs."""

import dask
import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.transformations import Identity, get_transformation

from sidus import io
from sidus.logging.exceptions import XOAOutputError
from sidus.testing import Data, refuse_compute

ELEMENTS_OFF = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
UNSTORED_FOCUS = {**ELEMENTS_OFF, "morphology_focus": True, "raster_store": False}


class TestLoadXenium:
    """`io.load_xenium` on an XOA output."""

    def test_returns_empty_sdata_when_every_element_is_off(self, xenium_sample):
        """With every element flag off the load returns an empty SpatialData."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

        assert isinstance(sdata, SpatialData)
        assert not list(sdata.gen_elements())


class TestRasters:
    """The raster elements of an XOA output."""

    def test_focus_image_holds_stored_levels_when_flag_on(self, xenium_sample):
        """The focus image holds the file's stored levels as the image model shapes them."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **UNSTORED_FOCUS)
        image = sdata.images["sampleid_test_sample_image"]
        scale1 = image["scale1"]["image"]

        assert list(image.children) == ["scale0", "scale1", "scale2"]
        assert [list(level.data_vars) for level in image.children.values()] == [["image"]] * 3
        assert scale1.dims == ("c", "y", "x")
        assert scale1.coords["c"].values.tolist() == ["DAPI"]
        np.testing.assert_array_equal(scale1.coords["y"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1.coords["x"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1[0, 40:42, 40:42].values, [[13000, 13000]] * 2)
        assert get_transformation(image, get_all=True) == {"sampleid_test_sample": Identity()}

    def test_load_stays_lazy_when_raster_store_off(self, xenium_sample):
        """A load of the unstored rasters computes nothing."""
        with dask.config.set(scheduler=refuse_compute):
            sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **UNSTORED_FOCUS)
        crop = sdata.images["sampleid_test_sample_image"]["scale2"]["image"][0, :2, :2]

        np.testing.assert_array_equal(crop.values, [[20100, 20100]] * 2)


class TestXOAVersionGate:
    """The XOA version read from the manifest decides whether the output loads."""

    @pytest.mark.parametrize(
        "xenium_sample",
        [{"analysis_sw_version": None}, {"analysis_sw_version": "3.0.0.15"}],
        indirect=True,
        ids=["missing", "unparsable"],
    )
    def test_raises_when_version_unreadable(self, xenium_sample):
        """A manifest without a readable XOA version is refused."""
        with pytest.raises(XOAOutputError, match="version could not be read"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

    @pytest.mark.parametrize(
        "xenium_sample", [{"analysis_sw_version": "xenium-1.9.0.2"}], indirect=True
    )
    def test_raises_when_version_below_floor(self, xenium_sample):
        """An output older than XOA 2.0.0 is refused."""
        with pytest.raises(XOAOutputError, match="is below the oldest supported"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

    @pytest.mark.parametrize(
        "xenium_sample", [{"analysis_sw_version": "xenium-5.0.0.1"}], indirect=True
    )
    def test_warns_once_and_loads_when_version_above_ceiling(self, xenium_sample, caplog):
        """An output newer than XOA major 4 logs one notice and still loads."""
        with caplog.at_level("WARNING", logger="sidus"):
            sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

        assert isinstance(sdata, SpatialData)
        assert caplog.text.count("newer than the newest supported") == 1

    @pytest.mark.parametrize(
        "xenium_sample", [{"xenium_ranger_version": "xenium-1.5.0.1"}], indirect=True
    )
    def test_rerun_version_takes_precedence(self, xenium_sample):
        """A xeniumranger rerun's version decides the gate over the original run's."""
        with pytest.raises(XOAOutputError, match="is below the oldest supported"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)
