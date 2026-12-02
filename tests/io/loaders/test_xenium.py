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


class TestLoadXenium:
    """`io.load_xenium` on an XOA output."""

    def test_returns_empty_sdata_when_every_element_is_off(self, xenium_sample):
        """With every element flag off the load returns an empty SpatialData."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

        assert isinstance(sdata, SpatialData)
        assert not list(sdata.gen_elements())


class TestRasters:
    """The rasters `io.load_xenium` returns from an XOA output."""

    @pytest.mark.parametrize(
        ("flags", "expected"),
        [
            ({"cells_labels": True}, ["sampleid_test_sample_cells_labels"]),
            ({"nucleus_labels": True}, ["sampleid_test_sample_nucleus_labels"]),
        ],
        ids=["cells", "nucleus"],
    )
    def test_holds_label_image_when_flag_on_and_omits_it_otherwise(
        self, xenium_sample, flags, expected
    ):
        """A label image is loaded under its element label only when its flag is on."""
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, raster_store=False, **flags
        )

        assert list(sdata.labels) == expected

    @pytest.mark.parametrize(
        ("flag", "row"),
        [
            ("cells_labels", [0, 1, 1, 1, 0, 2, 2, 2, 0, 3, 3, 3, 0, 4, 4, 4]),
            ("nucleus_labels", [0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0]),
        ],
        ids=["cells", "nucleus"],
    )
    def test_label_image_is_multiscale_of_its_mask_when_loaded(self, xenium_sample, flag, row):
        """A label image is a five-level integer multiscale of its mask, in the mask's chunks."""
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, raster_store=False, **{flag: True}
        )
        (labels,) = sdata.labels.values()
        scale0 = labels["scale0"]["image"]

        assert list(labels) == ["scale0", "scale1", "scale2", "scale3", "scale4"]
        assert scale0.dims == ("y", "x")
        assert np.issubdtype(scale0.dtype, np.integer)
        assert scale0.data.chunks == ((200, 200, 112), (300, 300, 168))
        assert get_transformation(labels, get_all=True) == {"sampleid_test_sample": Identity()}
        np.testing.assert_array_equal(scale0[100, ::48], row)

    def test_load_computes_nothing_when_raster_store_off(self, xenium_sample):
        """With the raster store, the table, and the boundaries off, a load computes nothing."""
        flags = {"cells_labels": True, "nucleus_labels": True}
        with dask.config.set(scheduler=refuse_compute):
            io.load_xenium(
                Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, raster_store=False, **flags
            )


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
