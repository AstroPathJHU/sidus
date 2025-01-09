# pylint: skip-file

""" my conftest """

from pathlib import Path

import pytest

from circuss import io

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.fixture
def sampleid_pt15():
    """A second sampleid to test.
    has rna and spatial airr data
    """
    return "pt15"


@pytest.mark.datafiles(FIXTURE_DIR)
@pytest.fixture(scope="session")
def sdata_pt15(sampleid_pt15, datafiles):
    """A spatial data object for pt15"""
    sample_path = datafiles / sampleid_pt15
    return io.load_circuss(sampleid_pt15, sample_path, datatype="multi")
