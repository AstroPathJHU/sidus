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


@pytest.mark.datafiles(FIXTURE_DIR)
def test_load_visium_init_project_path(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    spatialproject = io.load_project(project_path=datafiles, modality="visium")
    assert len(spatialproject.tables) == 2
    #
    spatialproject = io.load_project(
        project_path=datafiles, sampleids="pt15", modality="visium"
    )
    assert len(spatialproject.tables) == 1
    #
    spatialproject = io.load_project(
        project_path=datafiles,
        samples_csv_path="",
        sampleids="pt15",
        modality="visium",
    )
    assert len(spatialproject.tables) == 1


@pytest.mark.datafiles(FIXTURE_DIR)
def test_load_visium_init_samples_path(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    spatialproject = io.load_project(
        samples_csv_path=datafiles / "samples.csv",
        datatypes="rna",
        modality="visium",
    )
    assert len(spatialproject.tables) == 2


@pytest.mark.datafiles(FIXTURE_DIR)
def test_load_visium_init_merge_samples(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    spatialproject = io.load_project(
        project_path=datafiles,
        datatypes="rna",
        merge_tables=True,
        modality="visium",
    )
    assert len(spatialproject.tables) == 3
    #
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    spatialproject = io.concat_tables(spatialproject, datatype="rna")
    assert len(spatialproject.tables) == 3


@pytest.mark.datafiles(FIXTURE_DIR)
def test_load_astropath(sampleid_astropath, datafiles):
    """
    Load with a SpatialSample or a list of SpatialSamples
    """
    #
    sample_path = datafiles / sampleid_astropath
    spatialobj = io.load_astropath(
        sampleid_astropath, sample_path, image_path=False
    )
    #
    assert len(spatialobj.tables) == 1
    assert len(spatialobj.shapes) == 1
