"""Tests for project-level loading."""

import pandas as pd
import pytest

from sidus import io
from sidus.logging.exceptions import SamplesCsvError
from sidus.testing import Data
from sidus.testing.test_io import create_xenium_sample, make_visium_project


class TestLoadVisiumProject:
    """`io.load_project` on a project of visium samples, given as objects or a samples.csv."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        """Two visium samples under ``tmp_path`` with a sampleid-only samples.csv."""
        make_visium_project(tmp_path, sampleids=(Data.SAMPLEID, Data.SAMPLEID_2))

    def test_concatenates_samples_when_given_one_or_a_list(self, tmp_path):
        """``samples`` takes one SpatialData or a list of them and concatenates the list."""
        first = io.load_visium(Data.SAMPLEID, tmp_path / Data.SAMPLEID)
        second = io.load_visium(Data.SAMPLEID_2, tmp_path / Data.SAMPLEID_2)
        tables = ["test_sample_rna", "second_sample_rna"]

        assert list(io.load_project(samples=first).tables) == ["test_sample_rna"]
        assert list(io.load_project(samples=[first, second]).tables) == tables

    @pytest.mark.parametrize(
        ("csv", "sampleids", "samples"),
        [
            (None, None, ["test_sample", "second_sample"]),
            (None, Data.SAMPLEID, ["test_sample"]),
            ("", Data.SAMPLEID, ["test_sample"]),
        ],
        ids=["every-csv-row", "csv-rows-filtered", "sampleids-without-csv"],
    )
    def test_loads_chosen_samples_when_given_project(self, tmp_path, csv, sampleids, samples):
        """samples.csv rows load, filtered by ``sampleids``; without a csv the list loads."""
        sdata = io.load_project(
            tmp_path, samples_csv_path=csv, sampleids=sampleids, modality="visium"
        )

        assert list(sdata.tables) == [f"{sample}_rna" for sample in samples]
        assert list(sdata.images) == [f"{sample}_image" for sample in samples]
        assert list(sdata.shapes) == [f"{sample}_spots" for sample in samples]

    def test_sample_path_cell_replaces_default_when_csv_in_subfolder(self, tmp_path):
        """A ``sample_path`` cell overrides the default sample folder beside the csv."""
        samples_csv = tmp_path / "subdir" / "samples.csv"
        samples_csv.parent.mkdir()
        sample_paths = [str(tmp_path / Data.SAMPLEID), str(tmp_path / Data.SAMPLEID_2)]
        columns = {"sampleid": [Data.SAMPLEID, Data.SAMPLEID_2], "sample_path": sample_paths}
        pd.DataFrame(columns).to_csv(samples_csv, index=False)
        sdata = io.load_project(samples_csv_path=samples_csv, modality="visium")

        assert list(sdata.tables) == ["test_sample_rna", "second_sample_rna"]
        assert list(sdata.images) == ["test_sample_image", "second_sample_image"]
        assert list(sdata.shapes) == ["test_sample_spots", "second_sample_spots"]


class TestLoadXeniumProject:
    """`io.load_project` on a project of xenium samples, read from its samples.csv."""

    @pytest.fixture(scope="class")
    @classmethod
    def project(cls, tmp_path_factory):
        """Two default XOA outputs, which every test loads with the raster store off."""
        project = tmp_path_factory.mktemp("xenium_project")
        create_xenium_sample(project, Data.SAMPLEID)
        create_xenium_sample(project, Data.SAMPLEID_2)
        return project

    def test_csv_row_becomes_loader_keywords_when_cells_mix_kinds(self, project, tmp_path):
        """A column mixes a path and a bool, an empty cell keeps its default, JSON maps."""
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
        """A ``_kwargs`` or ``_kwargs_io`` cell that is not a JSON object is refused."""
        samples_csv = tmp_path / "samples.csv"
        columns = {"sampleid": [Data.SAMPLEID], column: [cell]}
        pd.DataFrame(columns).to_csv(samples_csv, index=False)

        with pytest.raises(SamplesCsvError, match="is not a JSON object"):
            io.load_project(project, samples_csv_path=samples_csv, modality="xenium")

    def test_merged_table_lists_each_sample_region_when_merge_tables(self, project, tmp_path):
        """Two default samples' tables merge into one annotating both samples' boundaries."""
        samples_csv = tmp_path / "samples.csv"
        columns = {"sampleid": [Data.SAMPLEID, Data.SAMPLEID_2]}
        pd.DataFrame(columns).to_csv(samples_csv, index=False)
        flags = {"modality": "xenium", "merge_tables": True, "raster_store": False}
        sdata = io.load_project(project, samples_csv_path=samples_csv, **flags)
        merged = sdata.tables["merged_rna"]
        tables = ["sampleid_test_sample_rna", "sampleid_second_sample_rna", "merged_rna"]
        regions = {
            "sampleid_test_sample_cells_boundaries",
            "sampleid_second_sample_cells_boundaries",
        }

        assert list(sdata.tables) == tables
        assert set(merged.uns["spatialdata_attrs"]["region"]) == regions
        assert merged.n_obs == 16
