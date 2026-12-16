"""Query-level fixtures: the frames, tables, and join the backend and coordinator tests share."""

import awkward as ak
import numpy as np
import pytest

from sidus.testing import (
    AnnDataConfig,
    CellPolygonConfig,
    PointsConfig,
    SpatialFrameTestData,
    create_anndata,
    create_points,
    create_polygons,
)
from sidus.tools._query import col, join


@pytest.fixture
def gdf():
    """Six cell polygons indexed by ``cell_id`` with the shared literal columns."""
    return create_polygons(CellPolygonConfig(count=6, cols=SpatialFrameTestData.COLUMNS))


@pytest.fixture
def ddf():
    """Six points over two partitions with the shared literal columns and a ``cell_id`` column."""
    cols = {**SpatialFrameTestData.COLUMNS, "cell_id": SpatialFrameTestData.CELL_IDS}
    return create_points(PointsConfig(count=6, npartitions=2, cols=cols))


@pytest.fixture(params=["gdf", "ddf"], ids=["geodataframe", "dask"])
def frame(request):
    """Either frame fixture; the two carry identical shared columns in the same row order."""
    return request.getfixturevalue(request.param)


@pytest.fixture
def table():
    """The first three cells with ``cluster`` a, b, c and ``phenotype`` CD8, Tumor, Treg.

    The third cell's ``phenotype`` disagrees with the frames' ``CD8``.
    """
    return create_anndata(
        AnnDataConfig(
            count=3,
            instance_ids=SpatialFrameTestData.CELL_IDS[:3],
            obs_cols={"cluster": ["a", "b", "c"], "phenotype": ["CD8", "Tumor", "Treg"]},
        )
    )


@pytest.fixture
def spot_table():
    """Five spots grained by ``spot_id``: cells 1, 1, 2, 2, 3 with ``cluster`` b, b, a, b, a."""
    cells = SpatialFrameTestData.CELL_IDS
    return create_anndata(
        AnnDataConfig(
            count=5,
            instance_key="spot_id",
            instance_prefix="test_spot_",
            obs_cols={
                "cell_id": [cells[0], cells[0], cells[1], cells[1], cells[2]],
                "cluster": ["b", "b", "a", "b", "a"],
            },
        )
    )


@pytest.fixture
def chain_table():
    """Cells 1-4 grouped ``grp`` a, a, b, b, with receptor records and their chain indices."""
    airr = {
        "umi_count": [[1, 2], [3, 4], [5, 6], []],
        "locus": [["TRA", "TRB"], ["TRB", "TRA"], ["IGH", "IGK"], []],
    }
    arms = {
        "VJ": [[0, None], [None, None], [1, None], [None, None]],
        "VDJ": [[1, None], [0, None], [0, None], [None, None]],
    }
    chain_indices = {
        arm: ak.values_astype(ak.Array(rows), np.int64) for arm, rows in arms.items()
    }
    return create_anndata(
        AnnDataConfig(
            count=4,
            instance_ids=SpatialFrameTestData.CELL_IDS[:4],
            obs_cols={"grp": ["a", "a", "b", "b"]},
            obsm={"airr": ak.zip(airr), "chain_indices": ak.zip(chain_indices, depth_limit=1)},
        )
    )


@pytest.fixture
def cell_join(request):
    """A resolved join binding the frame's ``cell_id`` to table ``t``'s ``cell_id``.

    Accepts ``param`` from ``request`` as the join's ``how``; defaults to ``inner``.
    """
    how = getattr(request, "param", "inner")
    return join(col("cell_id"), "cell_id", col("cell_id", table_name="t"), "cell_id", how=how)
