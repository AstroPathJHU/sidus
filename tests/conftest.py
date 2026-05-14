# pylint: skip-file
# flake8: noqa

"""my conftest"""

import shutil
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from spatialdata.transformations.transformations import Identity
from xarray import DataArray

from ._data import AxesTestData
from ._helpers_tests import create_mergeconfig_file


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


@pytest.fixture(params=["pt15", "pt19"])
def visium_sampleid(request):
    return request.param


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


def create_samples_csv(data_path):
    """A samples csv file for testing."""
    samples = pd.DataFrame(
        [
            ["pt15", "GSM5420749"],
            ["pt19", "GSM5420750"],
        ],
        columns=["sampleid", "spatial_rna_id"],
    )

    samples_path = data_path / "samples.csv"
    samples.to_csv(samples_path, index=False)


@pytest.fixture(scope="session")
def datafiles(tmp_path_factory, request):
    """
    Copy the data files to a temporary directory for testing.
    """
    dst = tmp_path_factory.mktemp("data")
    shutil.copytree(DATA_DIR, dst, dirs_exist_ok=True)
    #
    create_mergeconfig_file(dst)
    create_samples_csv(dst)

    def cleanup():
        shutil.rmtree(dst, ignore_errors=True)

    request.addfinalizer(cleanup)
    return dst


@pytest.fixture
def mock_image_properties_axes(mocker):
    axes = AxesTestData.AXES2D
    _ = mocker.patch(
        "sidus.tools.sdata_utils._images.ImageProperties.from_spatial_image",
        return_value=mocker.Mock(axes=axes),
    )

    return axes


@pytest.fixture
def image_cyx():
    data = da.zeros((3, 64, 128), dtype=np.uint16)

    return DataArray(
        data,
        dims=("c", "y", "x"),
        coords={
            "c": ["DAPI", "CD3", "CD8"],
            "y": np.arange(64),
            "x": np.arange(128),
        },
        attrs={
            "scale": {"y": 0.5, "x": 0.5},
            "unit": "micrometer",
            "transform": {"global": Identity()},
        },
        name="image",
    )


@pytest.fixture
def axes2d():
    return AxesTestData.AXES2D


@pytest.fixture
def axes3d():
    return AxesTestData.AXES3D
