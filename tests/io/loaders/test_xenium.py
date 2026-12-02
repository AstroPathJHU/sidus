"""Tests for loading Xenium Onboard Analysis (XOA) outputs."""

import dask
import pandas as pd
import pytest
from spatialdata import SpatialData
from spatialdata.models import get_axes_names
from spatialdata.transformations import Scale, get_transformation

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

    def test_computes_nothing_when_raster_store_off(self, xenium_sample):
        """With the raster store off, loading the lazy elements runs no dask computation."""
        flags = {**ELEMENTS_OFF, "raster_store": False, "transcripts": True}
        with dask.config.set(scheduler=refuse_compute):
            sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)

        assert list(sdata.points) == [f"sampleid_{Data.SAMPLEID}_transcripts"]


class TestTranscripts:
    """The transcripts points element."""

    def test_names_keys_and_maps_into_sample_when_loaded(self, xenium_sample):
        """The transcripts name their feature and instance keys and map into the sample alone."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, transcripts=True)

        points = sdata.points[f"sampleid_{Data.SAMPLEID}_transcripts"]
        scale = Scale([1 / 0.2125, 1 / 0.2125], axes=("x", "y"))
        keys = {"feature_key": "feature_name", "instance_key": "cell_id"}
        assert points.attrs["spatialdata_attrs"] == keys
        assert get_transformation(points, get_all=True) == {f"sampleid_{Data.SAMPLEID}": scale}

    def test_is_3d_with_every_column_in_order_when_loaded(self, xenium_sample):
        """The transcripts are 3D and hold every file column, keys first, in one partition."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, transcripts=True)

        points = sdata.points[f"sampleid_{Data.SAMPLEID}_transcripts"]
        rest = ["transcript_id", "overlaps_nucleus", "qv", "fov_name", "nucleus_distance"]
        rest += ["codeword_index", "codeword_category", "is_gene"]
        assert get_axes_names(points) == ("x", "y", "z")
        assert list(points.columns) == ["x", "y", "z", "feature_name", "cell_id", *rest]
        assert points.npartitions == 1

    def test_keeps_file_features_and_unassigned_when_computed(self, xenium_sample):
        """Every transcript is kept, with the file's sorted features and unassigned cell ids."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, transcripts=True)

        points = sdata.points[f"sampleid_{Data.SAMPLEID}_transcripts"]
        computed = points.compute()
        features = ["Actb", "Cd3e", "Epcam", "Krt20", "NegControlCodeword_0500"]
        features += ["NegControlProbe_00042", "Ptprc", "UnassignedCodeword_0007", "Vim"]
        assert points["feature_name"].cat.known
        assert list(computed["feature_name"].cat.categories) == features
        assert set(computed["feature_name"]) == set(features)
        assert isinstance(computed["cell_id"].dtype, pd.StringDtype)
        assert (computed["cell_id"] == "UNASSIGNED").sum() == 3
        assert len(computed) == 35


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
