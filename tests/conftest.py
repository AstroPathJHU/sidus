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

from ._factories import (
    ImageConfig,
    AstroPathConfig,
    PolygonConfig,
    create_axes,
    create_image,
    create_astropath_data,
    create_polygons,
    LARGE_CELL_COUNT,
    LARGE_FIELD_COUNT,
    LARGE_REGION_COUNT,
    DEFAULT_RANDOM_SEED,
    materialize_mergeconfig_file,
)
from ._helpers_tests import _dummy_sdata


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
    create_samples_csv(dst)
    materialize_mergeconfig_file(dst)

    def cleanup():
        shutil.rmtree(dst, ignore_errors=True)

    request.addfinalizer(cleanup)
    return dst


@pytest.fixture
def mock_image_properties_axes(mocker):
    axes = create_axes()
    _ = mocker.patch(
        "sidus.tools.handlers._images.ImageProperties.from_spatial_image",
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
    return create_axes()


@pytest.fixture
def axes3d():
    return create_axes(ndim=4)


# ============================================================================
# Parametrized Image Fixtures (Single-Scale)
# ============================================================================


@pytest.fixture(
    params=[
        ImageConfig(shape=(32, 64), n_channels=1, ndim=3),
        ImageConfig(shape=(32, 64), n_channels=3, ndim=3),
        ImageConfig(shape=(32, 64), n_channels=4, ndim=3),
    ],
    ids=["small_1ch", "small_3ch", "small_4ch"],
)
def image_small(request):
    """Small 2D image (32x64) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture(
    params=[
        ImageConfig(shape=(128, 128), n_channels=1, ndim=3),
        ImageConfig(shape=(128, 128), n_channels=3, ndim=3),
        ImageConfig(shape=(128, 128), n_channels=4, ndim=3),
    ],
    ids=["medium_1ch", "medium_3ch", "medium_4ch"],
)
def image_medium(request):
    """Medium 2D image (128x128) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture(
    params=[
        ImageConfig(shape=(512, 512), n_channels=1, ndim=3),
        ImageConfig(shape=(512, 512), n_channels=3, ndim=3),
        ImageConfig(shape=(512, 512), n_channels=4, ndim=3),
    ],
    ids=["large_1ch", "large_3ch", "large_4ch"],
)
def image_large(request):
    """Large 2D image (512x512) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture(
    params=[
        ImageConfig(shape=(32, 64), n_channels=1, ndim=4),
        ImageConfig(shape=(32, 64), n_channels=3, ndim=4),
        ImageConfig(shape=(32, 64), n_channels=4, ndim=4),
    ],
    ids=["small_3d_1ch", "small_3d_3ch", "small_3d_4ch"],
)
def image_small_3d(request):
    """Small 3D image (z=64, 32x64) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture(
    params=[
        ImageConfig(shape=(512, 512), n_channels=1, ndim=4),
        ImageConfig(shape=(512, 512), n_channels=3, ndim=4),
        ImageConfig(shape=(512, 512), n_channels=4, ndim=4),
    ],
    ids=["large_3d_1ch", "large_3d_3ch", "large_3d_4ch"],
)
def image_large_3d(request):
    """Large 3D image (z=64, 512x512) with 1, 3, or 4 channels."""
    return create_image(request.param)


# ============================================================================
# Parametrized Image Fixtures (Multiscale)
# ============================================================================


@pytest.fixture(
    params=[
        ImageConfig(shape=(32, 64), n_channels=1, ndim=3, multiscale=True),
        ImageConfig(shape=(32, 64), n_channels=3, ndim=3, multiscale=True),
        ImageConfig(shape=(32, 64), n_channels=4, ndim=3, multiscale=True),
    ],
    ids=[
        "small_multiscale_1ch",
        "small_multiscale_3ch",
        "small_multiscale_4ch",
    ],
)
def image_small_multiscale(request):
    """Small multiscale 2D image (32x64) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture(
    params=[
        ImageConfig(shape=(128, 128), n_channels=1, ndim=3, multiscale=True),
        ImageConfig(shape=(128, 128), n_channels=3, ndim=3, multiscale=True),
        ImageConfig(shape=(128, 128), n_channels=4, ndim=3, multiscale=True),
    ],
    ids=[
        "medium_multiscale_1ch",
        "medium_multiscale_3ch",
        "medium_multiscale_4ch",
    ],
)
def image_medium_multiscale(request):
    """Medium multiscale 2D image (128x128) with 1, 3, or 4 channels."""
    return create_image(request.param)


# ============================================================================
# AstroPath Fixtures
# ============================================================================


@pytest.fixture
def astropath_standard():
    """Standard AstroPath sample with 5 cells, 2 fields, 2 regions."""
    config = AstroPathConfig(
        cell_count=5,
        field_count=2,
        region_count=2,
        seed=DEFAULT_RANDOM_SEED,
    )
    return create_astropath_data(config)


@pytest.fixture
def astropath_large():
    """Large AstroPath sample with 40,000 cells, 10 fields, 5 regions."""
    config = AstroPathConfig(
        cell_count=LARGE_CELL_COUNT,
        field_count=LARGE_FIELD_COUNT,
        region_count=LARGE_REGION_COUNT,
        seed=DEFAULT_RANDOM_SEED,
    )
    return create_astropath_data(config)


# ============================================================================
# Polygon Fixtures
# ============================================================================


@pytest.fixture
def polygon_small():
    """Small set of polygons (6 total)."""
    config = PolygonConfig(count=6, seed=DEFAULT_RANDOM_SEED)
    return create_polygons(config)


@pytest.fixture
def polygon_medium():
    """Medium set of polygons (30 total)."""
    config = PolygonConfig(count=30, seed=DEFAULT_RANDOM_SEED)
    return create_polygons(config)


@pytest.fixture
def polygon_large():
    """Large set of polygons (100 total)."""
    config = PolygonConfig(count=100, seed=DEFAULT_RANDOM_SEED)
    return create_polygons(config)


# ============================================================================
# High-Impact Composite Fixtures (60+ uses in test suite)
# ============================================================================


@pytest.fixture
def dummy_sdata():
    """Create a dummy SpatialData with one table, image, and shapes.

    This fixture is frequently used across the test suite for testing
    data handling, transforms, and utility functions. It includes:
    - 3-cell AnnData table with expression data
    - Polygon shapes (6 cells)
    - Proper sidus metadata attributes

    Returns:
        SpatialData object with minimal configuration.
    """

    return _dummy_sdata()


@pytest.fixture(
    params=[
        {"image": None, "with_attrs": True},
        {"image": None, "with_attrs": False},
        {"sampleid": "custom", "with_attrs": True},
    ],
    ids=["default", "no_attrs", "custom_sampleid"],
)
def dummy_sdata_parametrized(request):
    """Parametrized dummy SpatialData for testing different configurations.

    Covers common variations:
    - With/without sidus metadata attributes
    - Custom sample IDs

    Args:
        polygon_small: Pre-configured polygon fixture (6 cells).

    Returns:
        SpatialData object with specified configuration.
    """

    return _dummy_sdata(**request.param)


@pytest.fixture
def mock_sdata_image(image_medium):
    """Create a dummy SpatialData with image, table, and shapes.

    This variant includes a medium-sized image (128x128, 3 channels),
    suitable for testing image-aware operations.

    Args:
        image_medium: Pre-configured medium image fixture.

    Returns:
        SpatialData object with image, table, and shapes.
    """

    return _dummy_sdata(image=image_medium)
