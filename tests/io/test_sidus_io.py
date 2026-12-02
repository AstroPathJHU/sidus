"""test for project level loading functions."""

import csv

import pandas as pd
import pytest

from sidus import io
from sidus.logging.exceptions import SamplesCsvError
from sidus.testing import Data
from sidus.testing.test_io import create_xenium_sample, make_visium_project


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


class TestLoadXeniumProject:
    """`io.load_project` on a project of xenium samples, read from its samples.csv."""

    @pytest.fixture(scope="class")
    def project(self, tmp_path_factory):
        """Two default XOA outputs, which every test loads with the raster store off."""
        project = tmp_path_factory.mktemp("xenium_project")
        create_xenium_sample(project, Data.SAMPLEID)
        create_xenium_sample(project, Data.SAMPLEID_2)
        return project

    def test_csv_row_becomes_loader_keywords_when_cells_mix_kinds(self, project, tmp_path):
        """A column mixes a path and a bool, an empty cell keeps the default, JSON is a mapping."""
        samples_csv = tmp_path / "samples.csv"
        columns = {
            "sampleid": [Data.SAMPLEID, Data.SAMPLEID_2],
            "cells_boundaries": ["spatial_rna/cell_boundaries.parquet", " FALSE "],
            "cells_labels": ["true", ""],
            "labels_models_kwargs": ['{"scale_factors": [2]}', ""],
        }
        pd.DataFrame(columns).to_csv(samples_csv, index=False)
        sdata = io.load_project(
            project, samples_csv_path=samples_csv, modality="xenium", raster_store=False
        )
        images = ["sampleid_test_sample_image", "sampleid_second_sample_image"]

        assert list(sdata.images) == images
        assert list(sdata.shapes) == ["sampleid_test_sample_cells_boundaries"]
        assert list(sdata.labels) == ["sampleid_test_sample_cells_labels"]
        assert list(sdata.labels["sampleid_test_sample_cells_labels"]) == ["scale0", "scale1"]

    def test_skips_sample_marked_bad_when_isgood_column_mixes_kinds(self, project, tmp_path):
        """An ``isgood`` cell of ``0`` skips its sample in a column that also holds a bool."""
        samples_csv = tmp_path / "samples.csv"
        columns = {"sampleid": [Data.SAMPLEID, Data.SAMPLEID_2], "isgood": ["0", "true"]}
        pd.DataFrame(columns).to_csv(samples_csv, index=False)
        sdata = io.load_project(
            project, samples_csv_path=samples_csv, modality="xenium", raster_store=False
        )

        assert list(sdata.images) == ["sampleid_second_sample_image"]

    @pytest.mark.parametrize(
        ("column", "cell"),
        [("labels_models_kwargs", "{scale_factors: [2]}"), ("cells_table_kwargs_io", "[2]")],
        ids=["unparsable", "not-an-object"],
    )
    def test_raises_when_mapping_cell_not_json_object(self, project, tmp_path, column, cell):
        """A `_kwargs` or `_kwargs_io` cell that does not parse as a JSON object is refused."""
        samples_csv = tmp_path / "samples.csv"
        columns = {"sampleid": [Data.SAMPLEID], column: [cell]}
        pd.DataFrame(columns).to_csv(samples_csv, index=False)

        with pytest.raises(SamplesCsvError, match="is not a JSON object"):
            io.load_project(project, samples_csv_path=samples_csv, modality="xenium")

    def test_merged_table_lists_each_sample_region_when_merge_tables(self, project, tmp_path):
        """Two default samples' tables merge into one annotating both samples' cell boundaries."""
        samples_csv = tmp_path / "samples.csv"
        columns = {"sampleid": [Data.SAMPLEID, Data.SAMPLEID_2]}
        pd.DataFrame(columns).to_csv(samples_csv, index=False)
        sdata = io.load_project(
            project,
            samples_csv_path=samples_csv,
            modality="xenium",
            merge_tables=True,
            raster_store=False,
        )
        merged = sdata.tables["merged_rna"]
        tables = ["sampleid_test_sample_rna", "sampleid_second_sample_rna", "merged_rna"]
        regions = {
            "sampleid_test_sample_cells_boundaries",
            "sampleid_second_sample_cells_boundaries",
        }

        assert list(sdata.tables) == tables
        assert set(merged.uns["spatialdata_attrs"]["region"]) == regions
        assert merged.n_obs == 16
