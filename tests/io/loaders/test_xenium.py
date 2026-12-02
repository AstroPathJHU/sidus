"""Tests for loading Xenium Onboard Analysis (XOA) outputs."""

import numpy as np
import pandas as pd
import pytest
from spatialdata import SpatialData, transform
from spatialdata.transformations import get_transformation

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


class TestShapes:
    """The cell and nucleus boundaries load as shapes elements."""

    def test_boundaries_index_cells_by_id_and_nuclei_by_label_when_on(self, xenium_sample):
        """Cells are indexed by string cell id; nuclei by integer label id, beside a cell id."""
        sdata = io.load_xenium(
            Data.SAMPLEID,
            xenium_sample,
            cells_table=False,
            morphology_focus=False,
            nucleus_boundaries=True,
        )
        cells = sdata["sampleid_test_sample_cells_boundaries"]
        nuclei = sdata["sampleid_test_sample_nucleus_boundaries"]

        cell_ids = [
            "aaaaaaab-1",
            "aaaaaaac-1",
            "aaaaaaad-1",
            "aaaaaaae-1",
            "aaaaaaaf-1",
            "aaaaaaag-1",
            "aaaaaaah-1",
            "aaaaaaai-1",
        ]
        assert list(cells.index) == cell_ids
        assert cells.index.name == "cell_id"
        assert pd.api.types.is_string_dtype(cells.index)
        assert list(nuclei.index) == [1, 2, 3, 4, 5, 6, 7, 8]
        assert nuclei.index.name == "label_index"
        assert pd.api.types.is_integer_dtype(nuclei.index)
        assert list(nuclei["cell_id"]) == cell_ids

    @pytest.mark.parametrize(
        ("xenium_sample", "cell_id", "labels", "rows"),
        [
            ({"multinucleate": True}, "aaaaaaac-1", [2, 3], 9),
            ({"nucleus_free": True}, "aaaaaaad-1", [], 7),
        ],
        indirect=["xenium_sample"],
        ids=["multinucleate", "nucleus-free"],
    )
    def test_one_row_per_nucleus_when_cell_has_two_or_none(
        self, xenium_sample, cell_id, labels, rows
    ):
        """A multinucleate cell has one row per nucleus, and a nucleus-free cell has none."""
        sdata = io.load_xenium(
            Data.SAMPLEID,
            xenium_sample,
            cells_table=False,
            morphology_focus=False,
            nucleus_boundaries=True,
        )
        nuclei = sdata["sampleid_test_sample_nucleus_boundaries"]

        assert list(nuclei.index[nuclei["cell_id"] == cell_id]) == labels
        assert len(nuclei) == rows

    @pytest.mark.parametrize(
        ("element", "bounds"),
        [("cells_boundaries", [32, 32, 160, 224]), ("nucleus_boundaries", [80, 80, 112, 176])],
        ids=["cells", "nucleus"],
    )
    def test_boundaries_load_alone_in_sample_pixels_when_flag_on(
        self, xenium_sample, element, bounds
    ):
        """One boundary flag loads only its element, scaled from microns into sample pixels."""
        flags = {"cells_boundaries": False, element: True}
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, cells_table=False, morphology_focus=False, **flags
        )
        shapes = sdata[f"sampleid_test_sample_{element}"]
        pixels = transform(shapes, to_coordinate_system="sampleid_test_sample")

        assert list(sdata.shapes) == [f"sampleid_test_sample_{element}"]
        assert list(get_transformation(shapes, get_all=True)) == ["sampleid_test_sample"]
        np.testing.assert_allclose(pixels.geometry.iloc[0].bounds, bounds, atol=1e-4)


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
