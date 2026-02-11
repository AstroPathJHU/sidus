"""tests for path methods"""

import pytest

from sidus import io
from sidus.logging.exceptions import InvalidAstroPathSampleIDError


def test_load_astropath(sampleid_astropath, datafiles):
    """
    Load an astropath sample
    """
    # make sure the slideid replaces the sampleid in the input path correctly
    # as this is what has to happen when loading as a project
    sample_path = datafiles / "1"
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sampleid_astropath,
    )
    #
    assert len(spatialobj.tables) == 0
    assert len(spatialobj.shapes) == 1
    assert len(spatialobj.points) == 0
    #
    assert spatialobj["sampleid_1_annotations"].shape == (16, 11)

    # also test when the path has the slideid
    sample_path = datafiles / sampleid_astropath
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sampleid_astropath,
    )
    #
    assert len(spatialobj.shapes) == 1
    # invalid sampleid error
    with pytest.raises(InvalidAstroPathSampleIDError):
        spatialobj = io.load_astropath(
            "thing1",
            sample_path,
            slideid=sampleid_astropath,
        )


def test_load_astropath_tables_and_shapes(sampleid_astropath, datafiles):
    """
    Load an astropath sample with tables and shapes
    """
    sample_path = datafiles / sampleid_astropath
    # test cells_table and cells_boundaries
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sampleid_astropath,
        cells_table=True,
        cells_boundaries=True,
    )
    #

    assert len(spatialobj.tables) == 1
    assert spatialobj["sampleid_1_mIF"].shape == (40020, 7)
    #
    assert len(spatialobj.shapes) == 2
    assert spatialobj["sampleid_1_annotations"].shape == (16, 11)
    assert spatialobj["sampleid_1_cells_boundaries"].shape == (40302, 4)
    #
    assert len(spatialobj.points) == 1


def test_load_astropath_no_merge(sampleid_astropath, datafiles):
    """
    Load an astropath sample
    """
    # make sure the slideid replaces the sampleid in the input path correctly
    # as this is what has to happen when loading as a project
    sample_path = datafiles / "1"
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sampleid_astropath,
        merge_config=False,
        cells_table=True,
    )
    #
    assert len(spatialobj.tables) == 0
    assert len(spatialobj.shapes) == 1
    assert spatialobj["sampleid_1_annotations"].shape == (16, 11)
    assert len(spatialobj.points) == 0
