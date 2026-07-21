# pylint: skip-file
"""my conftest."""

import shutil
from pathlib import Path

import dask
import geopandas as gpd
import matplotlib as mpl
from xarray import DataTree

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from shapely.geometry import Point
from spatialdata import SpatialData
from spatialdata.transformations.transformations import DataArray, Identity

from tests._factories import (
    DEFAULT_RANDOM_SEED,
    LARGE_CELL_COUNT,
    LARGE_FIELD_COUNT,
    LARGE_REGION_COUNT,
    AstroPathConfig,
    ImageConfig,
    PolygonConfig,
    create_astropath_data,
    create_axes,
    create_image,
    create_polygons,
    materialize_mergeconfig_file,
)
from tests._helpers_tests import _mock_sdata, _mock_sdata_misaligned


@pytest.fixture
def sampleid_pt15():
    """A visium sampleid to test, has rna data."""
    return "pt15"


@pytest.fixture
def sampleid_pt19():
    """A second visium sampleid to test, has rna data."""
    return "pt19"


@pytest.fixture(params=["pt15", "pt19"])
def visium_sampleid(request):
    """Parametrized fixture for visium sample IDs."""
    return request.param


@pytest.fixture
def sampleid_astropath():
    """An astropath sampleid to test, has mIF data."""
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
def datafiles(tmp_path_factory):
    """Copy the data files to a temporary directory for testing."""
    dst = tmp_path_factory.mktemp("data")
    shutil.copytree(DATA_DIR, dst, dirs_exist_ok=True)
    #
    create_samples_csv(dst)
    materialize_mergeconfig_file(dst)

    try:
        yield dst
    finally:
        shutil.rmtree(dst, ignore_errors=True)


@pytest.fixture
def mock_image_properties_axes(mocker):
    """Mock the axes property of ImageProperties.from_spatial_image."""
    axes = create_axes()
    _ = mocker.patch(
        "sidus.tools.handlers._images.ImageProperties.from_spatial_image",
        return_value=mocker.Mock(axes=axes),
    )

    return axes


@pytest.fixture
def axes2d():
    """Create standard 2D axes configuration for testing."""
    return create_axes()


@pytest.fixture
def axes3d():
    """Create standard 3D axes configuration for testing."""
    return create_axes(ndim=3)


@pytest.fixture(
    params=[
        ImageConfig(shape=(128, 128), n_channels=1, ndim=3),
        ImageConfig(shape=(128, 128), n_channels=3, ndim=3),
        ImageConfig(shape=(128, 128), n_channels=4, ndim=3),
    ],
    ids=["medium_1ch", "medium_3ch", "medium_4ch"],
)
def image_param(request) -> DataArray:
    """2D image (128x128) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture(
    params=[
        ImageConfig(shape=(32, 64), n_channels=1, ndim=4),
        ImageConfig(shape=(32, 64), n_channels=3, ndim=4),
        ImageConfig(shape=(32, 64), n_channels=4, ndim=4),
    ],
    ids=["small_3d_1ch", "small_3d_3ch", "small_3d_4ch"],
)
def image_3d_param(request) -> DataArray:
    """3D image (z=64, 32x64) with 1, 3, or 4 channels."""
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
def image_multiscale_param(request) -> DataTree:
    """Medium multiscale 2D image (128x128) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture
def image_multiscale() -> DataTree:
    """Medium multiscale 2D image (128x128) with 3 channels."""
    return create_image(
        ImageConfig(shape=(128, 128), n_channels=3, ndim=3, multiscale=True)
    )


@pytest.fixture
def points_gdf() -> gpd.GeoDataFrame:
    """Create simple point geometry data for datashader rendering tests."""
    gdf = gpd.GeoDataFrame(
        {
            "value": [1.0, 2.0, 3.0, 4.0],
            "group": ["a", "b", "a", "b"],
            "geometry": [
                Point(0.0, 0.0),
                Point(256.0, 0.0),
                Point(0.0, 256.0),
                Point(256.0, 256.0),
            ],
            "radius": [5.0, 10.0, 15.0, 20.0],
        },
        geometry="geometry",
    )
    gdf.attrs = {"transform": {"global": Identity()}}
    return gdf


@pytest.fixture
def polygon_small() -> gpd.GeoDataFrame:
    """Small set of polygons (6 total)."""
    config = PolygonConfig(count=6, seed=DEFAULT_RANDOM_SEED)
    return create_polygons(config)


@pytest.fixture
def polygon_medium() -> gpd.GeoDataFrame:
    """Medium set of polygons (30 total)."""
    config = PolygonConfig(count=30, seed=DEFAULT_RANDOM_SEED)
    return create_polygons(config)


@pytest.fixture
def polygon_large() -> gpd.GeoDataFrame:
    """Large set of polygons (100 total)."""
    config = PolygonConfig(count=100, seed=DEFAULT_RANDOM_SEED)
    return create_polygons(config)


@pytest.fixture
def mock_sdata(request) -> SpatialData:
    """Create a mock SpatialData with a table and shapes."""
    with_attrs = getattr(request, "param", True)
    return _mock_sdata(with_attrs=with_attrs)


@pytest.fixture
def mock_sdata_misaligned() -> SpatialData:
    """Create a mock SpatialData with a table and shapes."""
    return _mock_sdata_misaligned()


@pytest.fixture
def mock_image() -> DataArray:
    """Create a mock single image (3 channel)."""
    return create_image(
        ImageConfig(
            shape=(64, 128),
            n_channels=3,
            ndim=3,
            channel_names=["DAPI", "CD3", "CD8"],
        )
    )


@pytest.fixture(
    params=[
        {"sampleid": "test", "with_attrs": True},
        {"sampleid": "test", "with_attrs": False},
        {"sampleid": "custom", "with_attrs": True},
    ],
    ids=["default", "no_attrs", "custom_sampleid"],
)
def mock_sdata_param(request) -> tuple[SpatialData, dict]:
    """Parametrized dummy SpatialData for testing different configurations.

    Covers common variations:
    - With/without sidus metadata attributes
    - Custom sample IDs

    Args:
        request: Pytest request object containing parameters:
        sampleid: Custom sample ID to use in the SpatialData.
        with_attrs: Whether to include sidus metadata attributes.

    Returns:
        SpatialData object with specified configuration and
        a dictionary of the parameters used for creation.
    """
    return _mock_sdata(**request.param), request.param


@pytest.fixture
def mock_sdata_image(mock_image, request) -> SpatialData:
    """Create a mock SpatialData with a mock image, table, and shapes."""
    n_images = getattr(request, "param", 1)
    sdata = _mock_sdata(image=mock_image)
    if n_images > 1:
        for i in range(1, n_images):
            sdata.images[f"test_{i}_image"] = mock_image.copy()
    return sdata


@pytest.fixture
def mock_sdata_image_param(image_param) -> SpatialData:
    """Create a dummy SpatialData with image, table, and shapes.

    This variant includes an image (128x128, 3 channels),
    suitable for testing image-aware operations.

    Args:
        image_param: Pre-configured image fixture.

    Returns:
        SpatialData object with image, table, and shapes.
    """
    return _mock_sdata(image=image_param)


@pytest.fixture
def astropath_standard() -> SpatialData:
    """Standard AstroPath sample with 5 cells, 2 fields, 2 regions."""
    config = AstroPathConfig(
        cell_count=5,
        field_count=2,
        region_count=2,
        seed=DEFAULT_RANDOM_SEED,
    )
    return create_astropath_data(config)


@pytest.fixture
def astropath_large() -> SpatialData:
    """Large AstroPath sample with 40,000 cells, 10 fields, 5 regions."""
    config = AstroPathConfig(
        cell_count=LARGE_CELL_COUNT,
        field_count=LARGE_FIELD_COUNT,
        region_count=LARGE_REGION_COUNT,
        seed=DEFAULT_RANDOM_SEED,
    )
    return create_astropath_data(config)


@pytest.fixture(autouse=True)
def close_matplotlib_figures():
    """Automatically close Matplotlib figures before and after each test.

    prevents resource leaks.
    """
    plt.close("all")
    yield
    plt.close("all")
