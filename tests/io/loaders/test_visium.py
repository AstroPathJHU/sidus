"""tests for loading visium methods."""

import pytest
from xarray import DataTree

from sidus import io
from sidus.io.loaders.visium import VisiumSample
from tests._data import Data, VisiumData
from tests.io._test_io_factories._visium import _write_annotations_csv, make_visium_sample


class TestLoadVisium:
    """Tests for `io.load_visium` and `io.load_project` (visium modality)."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        """Setup for visium tests."""
        make_visium_sample(tmp_path, sampleid=Data.SAMPLEID)

    def test_load_visium_sample(self, tmp_path):
        """Load a Visium sample and validate basic elements."""
        sample_path = tmp_path / Data.SAMPLEID
        sdata = io.load_visium(Data.SAMPLEID, sample_path)

        assert f"{Data.SAMPLEID}_rna" in sdata.tables
        assert sdata[f"{Data.SAMPLEID}_rna"].obs["spot_id"].dtype == int
        assert sdata[f"{Data.SAMPLEID}_rna"].shape == (3, 2)

        # check images
        assert f"{Data.SAMPLEID}_image" in sdata.images
        assert isinstance(sdata[f"{Data.SAMPLEID}_image"], DataTree)
        assert len(sdata[f"{Data.SAMPLEID}_image"].keys()) == 2

        # check shapes
        assert f"{Data.SAMPLEID}_spots" in sdata.shapes
        assert sdata[f"{Data.SAMPLEID}_spots"].shape == (3, 2)

    def test_load_visium_annotations(self, tmp_path):
        """Optional cell annotations are propagated into the RNA table obs."""
        sample_path = tmp_path / Data.SAMPLEID
        cell_annotations_path = tmp_path / Data.SAMPLEID / "spatial_rna" / "PathAnns.csv"
        _write_annotations_csv(cell_annotations_path, VisiumData.OBS_NAMES)
        spatialobj = io.load_visium(
            Data.SAMPLEID, sample_path, cell_annotations=cell_annotations_path
        )

        assert "pathology_annotations" in spatialobj[f"{Data.SAMPLEID}_rna"].obs.columns

    def test_load_visium_raises_when_spatial_rna_is_disabled(self, tmp_path):
        """Reject a Visium load without an available spatial RNA directory."""
        sample_path = tmp_path / Data.SAMPLEID
        sample = VisiumSample(Data.SAMPLEID, sample_path, spatial_rna=False)

        with pytest.raises(ValueError, match="'spatial_rna' path is required"):
            sample.load_visium()
