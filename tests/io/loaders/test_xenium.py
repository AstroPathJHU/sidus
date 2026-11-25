"""Tests for loading Xenium Onboard Analysis (XOA) outputs."""

import pytest
from spatialdata import SpatialData

from sidus import io
from sidus.logging.exceptions import XOAOutputError
from sidus.testing import Data

ELEMENTS_OFF = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}


class TestLoadXenium:
    """`io.load_xenium` on an XOA output."""

    def test_returns_empty_sdata_when_every_element_is_off(self, xenium_sample):
        """With every element flag off the load returns an empty SpatialData."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

        assert isinstance(sdata, SpatialData)
        assert not list(sdata.gen_elements())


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
