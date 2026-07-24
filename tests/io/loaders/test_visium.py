"""tests for loading visium methods."""

import pytest
from xarray import DataTree

from sidus import io
from tests._data import Data, VisiumData
from tests.io._test_io_factories._visium import (
    _write_annotations_csv,
    make_visium_project,
    make_visium_sample,
)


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


class TestLoadVisiumProject:
    """Tests for `io.load_visium` and `io.load_project` (visium modality)."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        """Setup for visium tests."""
        make_visium_project(tmp_path, sampleids=(Data.SAMPLEID, Data.SAMPLEID_2))

    def test_load_visium_samples_arg(self, tmp_path):
        """`load_project` accepts single or list of samples."""
        sample_path = tmp_path / Data.SAMPLEID
        spatialobj = io.load_visium(Data.SAMPLEID, sample_path)

        sample_path2 = tmp_path / Data.SAMPLEID_2
        spatialobj2 = io.load_visium(Data.SAMPLEID_2, sample_path2, datatype="rna")

        spatialproject = io.load_project(samples=spatialobj)
        assert len(spatialproject.tables) == 1

        spatialproject = io.load_project(samples=[spatialobj, spatialobj2])
        assert len(spatialproject.tables) == 2

    @pytest.mark.parametrize(
        ("project_path", "samples_csv_path", "sampleids", "merge_tables", "expected_n_tables"),
        [
            pytest.param(True, None, None, False, 2, id="project_path"),
            pytest.param(True, None, Data.SAMPLEID, False, 1, id="project_path_with_sampleids"),
            pytest.param(
                True, "", Data.SAMPLEID, False, 1, id="project_path_sampleids_csv_empty_string"
            ),
            pytest.param(None, "samples.csv", None, False, 2, id="samples_csv_path"),
            pytest.param(True, None, None, True, 3, id="merge_tables"),
        ],
    )
    def test_load_visium_init_project_path(
        self, tmp_path, project_path, samples_csv_path, sampleids, merge_tables, expected_n_tables
    ):
        """`load_project` initializes correctly for common visium workflows."""
        if project_path:
            project_path = tmp_path

        if samples_csv_path:
            samples_csv_path = tmp_path / "samples.csv"
        spatialproject = io.load_project(
            project_path=project_path,
            samples_csv_path=samples_csv_path,
            sampleids=sampleids,
            merge_tables=merge_tables,
            modality="visium",
        )
        #
        assert len(spatialproject.tables) == expected_n_tables
        n = expected_n_tables if not merge_tables else expected_n_tables - 1
        assert len(spatialproject.images) == n
        assert len(spatialproject.shapes) == n
