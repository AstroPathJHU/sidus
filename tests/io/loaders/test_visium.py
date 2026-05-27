"""tests for loading visium methods."""

import pytest
from xarray import DataTree

from sidus import io


class TestLoadVisium:
    """Tests for `io.load_visium` and `io.load_project` (visium modality)."""

    def test_load_visium_sample(self, visium_sampleid, datafiles):
        """Load a Visium sample and validate basic elements."""
        sample_path = datafiles / visium_sampleid
        sdata = io.load_visium(visium_sampleid, sample_path)

        assert f"{visium_sampleid}_rna" in sdata.tables
        assert sdata[f"{visium_sampleid}_rna"].obs["spot_id"].dtype == int
        assert sdata[f"{visium_sampleid}_rna"].shape[1] == 36601

        # check images
        assert f"{visium_sampleid}_image" in sdata.images
        assert isinstance(sdata[f"{visium_sampleid}_image"], DataTree)
        assert len(sdata[f"{visium_sampleid}_image"].keys()) == 2

        # check shapes
        assert f"{visium_sampleid}_spots" in sdata.shapes
        assert sdata[f"{visium_sampleid}_spots"].shape[1] == 2
        assert (
            sdata[f"{visium_sampleid}_spots"].shape[0]
            == sdata[f"{visium_sampleid}_rna"].shape[0]
        )

    def test_load_visium_samples_arg(
        self, sampleid_pt15, sampleid_pt19, datafiles
    ):
        """`load_project` accepts single or list of samples."""
        sample_path = datafiles / sampleid_pt15
        spatialobj = io.load_visium(sampleid_pt15, sample_path)

        sample_path2 = datafiles / sampleid_pt19
        spatialobj2 = io.load_visium(
            sampleid_pt19, sample_path2, datatype="rna"
        )

        spatialproject = io.load_project(samples=spatialobj)
        assert len(spatialproject.tables) == 1

        spatialproject = io.load_project(samples=[spatialobj, spatialobj2])
        assert len(spatialproject.tables) == 2

    @pytest.mark.parametrize(
        ("kwargs", "expected_n_tables"),
        [
            pytest.param({"project_path": None}, 2, id="project_path"),
            pytest.param(
                {"project_path": None, "sampleids": "pt15"},
                1,
                id="project_path_with_sampleids",
            ),
            pytest.param(
                {
                    "project_path": None,
                    "samples_csv_path": "",
                    "sampleids": "pt15",
                },
                1,
                id="project_path_with_samples_csv_and_sampleids",
            ),
            pytest.param(
                {"samples_csv_path": "samples.csv"},
                2,
                id="samples_csv_path",
            ),
            pytest.param(
                {"project_path": None, "merge_tables": True},
                3,
                id="merge_tables",
            ),
        ],
    )
    def test_load_visium_init_project_path(
        self, datafiles, kwargs, expected_n_tables
    ):
        """`load_project` initializes correctly for common visium workflows."""
        kwargs = kwargs.copy()

        if kwargs.get("project_path") is None:
            kwargs["project_path"] = datafiles

        if kwargs.get("samples_csv_path") == "samples.csv":
            kwargs["samples_csv_path"] = datafiles / "samples.csv"

        spatialproject = io.load_project(**kwargs, modality="visium")
        assert len(spatialproject.tables) == expected_n_tables

    def test_load_visium_annotations(self, sampleid_pt15, datafiles):
        """Optional cell annotations are propagated into the RNA table obs."""
        sample_path = datafiles / sampleid_pt15
        cell_annotations_path = (
            datafiles / sampleid_pt15 / "spatial_rna" / "PathAnns.csv"
        )
        spatialobj = io.load_visium(
            sampleid_pt15,
            sample_path,
            cell_annotations=cell_annotations_path,
        )

        assert (
            "pathology_annotations"
            in spatialobj[f"{sampleid_pt15}_rna"].obs.columns
        )
