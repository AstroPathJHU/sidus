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


@pytest.mark.datafiles(FIXTURE_DIR)
def test_load_astropath(sampleid_astropath, datafiles):
    """
    Load an astropath sample
    """
    # make sure the slideid replaces the sampleid in the input path correctly
    # as this is what has to happen when loading as a project
    sample_path = datafiles / "1"
    spatialobj = io.load_astropath(
        1, sample_path, slideid=sampleid_astropath, image_path=False
    )
    #
    assert len(spatialobj.tables) == 0
    assert len(spatialobj.shapes) == 1
    assert len(spatialobj.points) == 0
    # also test when the path already has the slideid
    sample_path = datafiles / sampleid_astropath
    spatialobj = io.load_astropath(
        1, sample_path, slideid=sampleid_astropath, image_path=False
    )
    #
    assert len(spatialobj.shapes) == 1
    # test cells_table and cells_boundaries
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sampleid_astropath,
        image_path=False,
        cells_table_path=True,
        cells_boundaries_path=True,
    )
    #
    assert len(spatialobj.tables) == 1
    assert len(spatialobj.shapes) == 2
    assert len(spatialobj.points) == 1
