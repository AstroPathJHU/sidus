"""tests for path methods"""

from pathlib import Path

import pytest

from sidus import io

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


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
