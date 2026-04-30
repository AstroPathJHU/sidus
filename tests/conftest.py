# pylint: skip-file
# flake8: noqa

"""my conftest"""

import shutil
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import pytest
from xarray import DataArray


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


def create_mergeconfig_file(data_path):
    """A mergeconfig file for testing."""
    mergeconfig = pd.DataFrame(
        # fmt: off
        [
            ["16", "10", "1", "1", "DAPI", "DNA", "Nucleus", "NA", "NA", "0", "0", "0", "NA", "0000FF"],
            ["16", "10", "1", "2", "520", "PDL1", "EntireCell", "Expression", "540,570,620,690", "1", "0", "2", "NA", "7BC043"],
            ["16", "10", "1", "3", "540", "FoxP3", "Nucleus", "Lineage", "570", "1", "1", "1", "NA", "F4E76F"],
            ["16", "10", "1", "4", "570", "CD8", "Membrane", "Lineage", "540", "1", "1", "1", "Immune", "EE4035"],
            ["16", "10", "1", "5", "620", "Tumor", "EntireCell", "Lineage", "NA", "3", "3", "1", "Tumor", "F37736"],
            ["16", "10", "1", "6", "650", "PD1", "Membrane", "Expression", "540,570", "1", "0", "1", "NA", "5EC1F5"],
            ["16", "10", "1", "7", "690", "CD163", "Membrane", "Lineage", "NA", "2", "2", "1", "NA", "B361B4"],
            ["16", "10", "1", "8", "780", "ATPase/CD44/CD45", "Membrane", "Lineage", "NA", "1", "4", "1", "membrane", "FFFFFF"],
            ["16", "10", "1", "9", "AF", "NA", "Nucleus", "NA", "NA", "0", "0", "0", "NA", "000000"]
        ],
        columns=[
            "Project", "Cohort", "BatchID", "layer", "Opal", "Target", "Compartment", "TargetType", "CoexpressionStatus", "SegmentationStatus", "SegmentationHierarchy", "NumberofSegmentations", "ImageQA", "Colors"
        ]
    )
    #
    batch_path = data_path / "Batch" / "MergeConfig_01.csv"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    mergeconfig.to_csv(batch_path, index=False)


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
    axes = [
        {"name": "c", "type": "channel"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]

    patch = mocker.patch(
        "sidus.tools.sdata_utils._images.ImageProperties.from_spatial_image",
        return_value=mocker.Mock(axes=axes),
    )

    return axes


@pytest.fixture
def image_cyx():
    data = np.zeros((3, 64, 128), dtype=np.uint16)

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
        },
        name="image",
    )


@pytest.fixture
def axes2d():
    return [
        {"name": "c", "type": "channel"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]


@pytest.fixture
def axes3d():
    return [
        {"name": "c", "type": "channel"},
        {"name": "z", "type": "space", "unit": "micrometer"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]
