"""test for project level loading functions."""

import csv

import pytest

from sidus import io
from tests._data import Data
from tests.io._test_io_factories._visium import make_visium_project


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
            pytest.param(
                True, None, Data.SAMPLEID, False, 1, id="project_path_with_sampleids"
            ),
            pytest.param(
                True, "", Data.SAMPLEID, False, 1, id="project_path_sampleids_csv_empty_string"
            ),
            pytest.param(None, "samples.csv", None, False, 2, id="samples_csv_path"),
            pytest.param(  # ensures that samples.csv arguments are passed
                None, "subdir/samples.csv", None, False, 2, id="samples_csv_path_in_subdir"
            ),
            pytest.param(True, None, None, True, 3, id="merge_tables"),
        ],
    )
    def test_load_visium_init_project_path(
        self,
        tmp_path,
        project_path,
        samples_csv_path,
        sampleids,
        merge_tables,
        expected_n_tables,
    ):
        """`load_project` initializes correctly for common visium workflows."""
        if project_path:
            project_path = tmp_path
        if samples_csv_path:
            samples_csv_path = tmp_path / samples_csv_path
        #
        if samples_csv_path and not samples_csv_path.exists():
            samples_csv_path.parent.mkdir(parents=True, exist_ok=True)
            data = [
                ["sampleid", "sample_path"],
                [Data.SAMPLEID, str(tmp_path / Data.SAMPLEID)],
                [Data.SAMPLEID_2, str(tmp_path / Data.SAMPLEID_2)],
            ]
            with samples_csv_path.open(mode="w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerows(data)
        #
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
