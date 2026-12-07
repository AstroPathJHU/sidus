# pylint: skip-file
"""A conftest file for pytest to set up fixtures and configuration for tests.

Contains fixtures for SpatialData instances, SpatialData elements, and other
test-related utilities, as well as configuration for the test environment.
"""

import matplotlib as mpl

mpl.use("Agg")

import shutil
from dataclasses import replace
from pathlib import Path

import awkward as ak
import dask
import dask.array as da
import dask.dataframe as dd
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel
from spatialdata.transformations.transformations import DataArray
from xarray import DataTree

from sidus.testing import (
    AnnDataConfig,
    CellPolygonConfig,
    ConfigSettings,
    ImageConfig,
    PointsConfig,
    SpatialDataConfig,
    SpotPolygonConfig,
    create_anndata,
    create_image,
    create_points,
    create_polygons,
    create_sdata,
)
from sidus.testing.test_io import materialize_mergeconfig_file

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def use_sync_dask_scheduler():
    """Force Dask to use the synchronous scheduler during tests."""
    with dask.config.set(scheduler="synchronous"):
        yield


@pytest.fixture(autouse=True)
def close_matplotlib_figures():
    """Automatically close Matplotlib figures before and after each test.

    prevents resource leaks.
    """
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def sampleid_pt15():
    """A visium sampleid to test, has rna data."""
    return "pt15"


@pytest.fixture
def sampleid_pt19():
    """A second visium sampleid to test, has rna data."""
    return "pt19"


@pytest.fixture(params=["pt15", "pt19"])
def visium_sampleid(request: pytest.FixtureRequest):
    """Parametrized fixture for visium sample IDs."""
    return request.param


@pytest.fixture(scope="session")
def datafiles(tmp_path_factory):
    """Copy the data files to a temporary directory for testing."""
    dst = tmp_path_factory.mktemp("data")
    shutil.copytree(DATA_DIR, dst, dirs_exist_ok=True)
    #
    samples = pd.DataFrame(
        [["pt15", "GSM5420749"], ["pt19", "GSM5420750"]],
        columns=["sampleid", "spatial_rna_id"],
    )

    samples_path = dst / "samples.csv"
    samples.to_csv(samples_path, index=False)
    materialize_mergeconfig_file(dst)

    try:
        yield dst
    finally:
        shutil.rmtree(dst, ignore_errors=True)


@pytest.fixture
def adata(request: pytest.FixtureRequest) -> AnnData:
    """Create a labeled AnnData table for query behavior tests.

    Alongside the columns declared below, ``AnnDataConfig`` supplies defaults
    the query tests assert against directly, so they are worth stating here:

    - ``X`` is ``arange(12).reshape(4, 3)`` and there is a ``"normalized"``
      layer holding ``arange(100, 112).reshape(4, 3)``.
    - ``var_names`` are ``["var1", "var2", "var3"]`` and ``obs_names`` are
      ``["obs1" ... "obs4"]``.
    - ``uns["sidus_attrs"]["sampleid_key"]`` is ``"sampleid"``, and the sample
      is ``"test"``.

    Indirect parametrization with ``True`` stores ``X`` as a CSR matrix.
    """
    return create_anndata(
        AnnDataConfig(
            count=4,
            as_csr_matrix=getattr(request, "param", False),
            obs_cols={
                "group": ["A", "B", "A", "C"],
                "score": [1, 2, 3, 4],
                "shared": ["X", "Y", "Z", "W"],
                "score2": [0, 5, 0, 5],
                "flag": [True, False, True, False],
                "frac": [0.1, 0.2, 0.3, 0.4],
            },
            var_cols={
                "feature_type": ["rna", "protein", "rna"],
                "gene_id": ["ENSG1", "AB1", "ENSG2"],
                "shared": ["M", "N", "O"],
            },
        )
    )


@pytest.fixture
def adata_awkward() -> AnnData:
    """A labeled AnnData table carrying a ragged ``obsm['awk']`` array.

    Row lengths are ``[1, 2, 3, 0]``. Row 2 is the one that matters for ragged
    semantics: it holds ``a=5`` and ``c=9`` on *different* elements, so an
    element-wise ``a == 5 & c == 9`` is empty while reducing each side first
    would wrongly report a match. The trailing empty row exercises reductions
    over no elements. ``awk:a`` is ``[[None], [None, None], [4, 5, None], []]``.

    Those values are drawn from ``AwkArrayConfig(seed=42)``, not hardcoded, so
    changing the seed invalidates both this description and the assertions in
    ``test__query.py`` and ``test__compiler.py`` that spell the numbers out.
    """
    data = create_anndata(
        AnnDataConfig(
            count=4,
            include_awkward=True,
            obs_cols={
                "group": ["A", "B", "A", "C"],
                "score": [1, 2, 3, 4],
                "score2": [1.0, 2.0, 3.0, 4.0],
            },
            var_cols={"gene_id": ["ENSG1", "AB1", "ENSG2"]},
        )
    )
    data.obsm["regular"] = ak.Array(
        [
            [{"a": 1}, {"a": 2}],
            [{"a": 5}, {"a": 6}],
            [{"a": 4}, {"a": 0}],
            [{"a": 3}, {"a": 9}],
        ]
    )
    full = [[{"a": 1}], [{"a": 2}, {"a": 3}], [{"a": 4}, {"a": 5}, {"a": 6}], []]
    data.obsm["full"] = ak.Array(full)
    return data


@pytest.fixture
def spot_shapes() -> gpd.GeoDataFrame:
    """Create simple point geometry data for datashader rendering tests."""
    return create_polygons(
        SpotPolygonConfig(
            radius=[5.0, 10.0, 15.0, 20.0],
            cols={"value": [1.0, 2.0, 3.0, 4.0], "group": ["a", "b", "a", "b"]},
            offset=256,
            count=4,
        )
    )


@pytest.fixture
def cell_shapes() -> gpd.GeoDataFrame:
    """Small set of cell polygons (6 total).

    Has metadata columns:
        - phenotype options: "CD8", "Treg", "Tumor", "Macrophage"
        - immune: bool not "Tumor" phenotype
        - region options: "tumor", "stroma"

    Column values are randomly assigned from options, uses seed for reproducibility.
    """
    return create_polygons(CellPolygonConfig())


@pytest.fixture
def cell_shapes_10000() -> gpd.GeoDataFrame:
    """XLarge set of polygons (10000 total)."""
    return create_polygons(CellPolygonConfig(count=10000))


@pytest.fixture
def points() -> dd.DataFrame:
    """A Dask DataFrame with 100 points; see `sidus.testing.PointsConfig` for details."""
    config = PointsConfig(count=100, seed=ConfigSettings.DEFAULT_RANDOM_SEED)
    return create_points(config)


@pytest.fixture(name="image")
def fixture_image() -> DataArray:
    """A single 3 channel spatial image."""
    return create_image(
        ImageConfig(
            shape=(64, 128), n_channels=3, ndim=3, channel_names=["DAPI", "CD3", "CD8"]
        )
    )


@pytest.fixture(
    params=[(6, 8), (4, 4), (2, 3)], ids=["one-chunk", "four-chunks", "ragged-chunks"]
)
def labels(request: pytest.FixtureRequest) -> DataArray:
    """A 6x8 labels raster: a ring (1), a square across chunk edges (2), two pixels (3, 4)."""
    raster = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 2, 2, 0, 0, 0],
            [0, 0, 0, 2, 2, 0, 0, 0],
            [0, 0, 3, 0, 0, 0, 0, 4],
        ],
        dtype=np.int32,
    )
    return Labels2DModel.parse(da.from_array(raster, chunks=request.param))


@pytest.fixture(
    params=[{"n_channels": 1}, {"n_channels": 3}, {"n_channels": 4}], ids=["1ch", "3ch", "4ch"]
)
def multichannel_images_1_3_4(request: pytest.FixtureRequest) -> tuple[DataArray, int]:
    """2D image (128x128) with 1, 3, or 4 channels."""
    return create_image(ImageConfig(shape=(128, 128), ndim=3, **request.param))


@pytest.fixture(params=[{"n_channels": 3}, {"n_channels": 4}], ids=["3ch", "4ch"])
def multichannel_images_3_4(request: pytest.FixtureRequest) -> tuple[DataArray, int]:
    """2D image (128x128) with 3 or 4 channels."""
    return create_image(ImageConfig(shape=(128, 128), ndim=3, **request.param))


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
def image_multiscale_param(request: pytest.FixtureRequest) -> DataTree:
    """Medium multiscale 2D image (128x128) with 1, 3, or 4 channels."""
    return create_image(request.param)


@pytest.fixture
def image_multiscale() -> DataTree:
    """Medium multiscale 2D image (128x128) with 3 channels."""
    return create_image(ImageConfig(shape=(128, 128), n_channels=3, ndim=3, multiscale=True))


@pytest.fixture
def sdata(request) -> SpatialData:
    """A SpatialData instance with a table, shapes, and points.

    Accepts `param` from `request` as a boolean to include `sidus` attributes in the table.
    """
    with_attrs = getattr(request, "param", True)
    return create_sdata(SpatialDataConfig(table_config=AnnDataConfig(with_attrs=with_attrs)))


@pytest.fixture
def sdata_image(image: DataArray, request: pytest.FixtureRequest) -> SpatialData:
    """A SpatialData instance with a table, shapes, points, and image."""
    n_images = getattr(request, "param", 1)
    sdata = create_sdata(SpatialDataConfig(image=image))
    if n_images > 1:
        for i in range(1, n_images):
            sdata.images[f"test_{i}_image"] = image.copy()
    return sdata


@pytest.fixture
def two_sample_sdata(request: pytest.FixtureRequest) -> SpatialData:
    """Samples `pt01` and `pt02`, each with one image, 30 spots, their table and points.

    Each sample holds a 64 by 64 three-channel image `{sampleid}_image` and spots
    `{sampleid}_shapes` of radius 0.5, spot `i` near column `i % 5` and row `i // 5`, each
    covering at least one pixel. Table `{sampleid}_rna` annotates them row for row by
    `cell_id`. Accepts `param` from `request` as the `merged_samples` of a `merged_rna`
    project table, whose rows all annotate `pt01_shapes`; no project table by default.
    """
    second = SpatialDataConfig(
        sampleid="pt02",
        count=30,
        image=create_image(ImageConfig(shape=(64, 64))),
        use_high_low_res=False,
        polygon_config=SpotPolygonConfig(poly_id="cell", label="cell_id", radius=0.5),
    )
    first = replace(
        second,
        sampleid="pt01",
        image=create_image(ImageConfig(shape=(64, 64))),
        merged_samples=getattr(request, "param", ()),
        additional_samples=second,
    )
    return create_sdata(first)


@pytest.fixture
def sdata_multiscale() -> SpatialData:
    """A SpatialData instance with a multiscale image, table, shapes, and points.

    The image is 2048x2048 with scale factors (2, 2); scales of 2048/1024/512 pixels.
    """
    image = create_image(ImageConfig(shape=(2048, 2048), multiscale=True))
    return create_sdata(SpatialDataConfig(image=image))
