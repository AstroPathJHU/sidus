"""tests for path methods"""

from pathlib import Path

import pytest

from sidus import io

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_load_visium(sampleid_pt15, sampleid_pt19, datafiles):
    """
    Load visium sample as a single sample or as a project
    """
    #
    sample_path = datafiles / sampleid_pt15
    spatialobj = io.load_visium(sampleid_pt15, sample_path)
    #
    sample_path2 = datafiles / sampleid_pt19
    spatialobj2 = io.load_visium(sampleid_pt19, sample_path2, datatype="rna")
    # as list of one sample
    spatialproject = io.load_project(samples=spatialobj)
    assert len(spatialproject.tables) == 1
    # as list of multiple samples
    spatialproject = io.load_project(samples=[spatialobj, spatialobj2])
    assert len(spatialproject.tables) == 2
    #
    sample_name = f"{sampleid_pt15}_rna"
    assert spatialproject[sample_name].obs["spot_id"].dtype == int


@pytest.mark.datafiles(FIXTURE_DIR)
def test_load_visium_init_project_path(datafiles):
    """
    Test initialization of project with various input arguments.
    """
    # a project path only
    spatialproject = io.load_project(project_path=datafiles, modality="visium")
    assert len(spatialproject.tables) == 2
    # a project path and sampleids to load
    spatialproject = io.load_project(
        project_path=datafiles, sampleids="pt15", modality="visium"
    )
    assert len(spatialproject.tables) == 1
    # a project path, sampleids to load, and empty samples csv path
    spatialproject = io.load_project(
        project_path=datafiles,
        samples_csv_path="",
        sampleids="pt15",
        modality="visium",
    )
    assert len(spatialproject.tables) == 1
    # a samples csv file only
    spatialproject = io.load_project(
        samples_csv_path=datafiles / "samples.csv",
        modality="visium",
    )
    assert len(spatialproject.tables) == 2
    # with merge_tables as `True`
    spatialproject = io.load_project(
        project_path=datafiles,
        merge_tables=True,
        modality="visium",
    )
    assert len(spatialproject.tables) == 3
