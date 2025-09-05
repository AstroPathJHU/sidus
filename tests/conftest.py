# pylint: skip-file

"""my conftest"""

import dask
import pytest
import shutil
from pathlib import Path


@pytest.fixture
def sampleid_pt15():
    """A visium sampleid to test.
    has rna data
    """
    return "pt15"


@pytest.fixture
def sampleid_pt19():
    """A second visium sampleid to test.
    has rna data
    """
    return "pt19"


@pytest.fixture
def sampleid_astropath():
    """An astropath sampleid to test.
    has mIF data
    """
    return "test_astrosample"


@pytest.fixture(autouse=True)
def use_sync_dask_scheduler():
    """Force Dask to use the synchronous scheduler during tests."""
    with dask.config.set(scheduler="synchronous"):
        yield


DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def datafiles(tmp_path_factory, request):
    """
    Copy the data files to a temporary directory for testing.
    """
    dst = tmp_path_factory.mktemp("data")
    shutil.copytree(DATA_DIR, dst, dirs_exist_ok=True)

    #
    def cleanup():
        shutil.rmtree(dst, ignore_errors=True)

    request.addfinalizer(cleanup)
    #
    return dst
