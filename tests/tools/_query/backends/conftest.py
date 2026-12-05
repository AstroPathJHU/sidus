"""Backend specific fixtures."""

import anndata as ad
import awkward as ak
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from sidus.testing import AnnDataConfig, create_anndata


@pytest.fixture(
    params=[
        {"shape": (4, 1), "sparse": True},
        {"shape": (1, 3), "sparse": False},
    ],
    ids=["one-variable-sparse", "one-observation-dense"],
)
def degenerate_adata(request: pytest.FixtureRequest):
    """A table with one axis of length one, crossing that axis with the matrix's storage."""
    shape = request.param["shape"]
    return create_anndata(
        AnnDataConfig(
            count=shape[0],
            n_vars=shape[1],
            obs_cols=None,
            var_cols=None,
            instance_key=None,
            as_csr_matrix=request.param["sparse"],
        )
    )


@pytest.fixture(name="wide")
def fixture_wide(adata_awkward: ad.AnnData) -> ad.AnnData:
    """``adata_awkward`` with dense ``obsm`` stores ``X_pca`` (``arange(8)``) and ``X_umap``.

    Both are ``(4, 2)``; ``X_umap`` holds ``arange(100, 108)``. ``coords`` is a frame-valued
    store with columns ``u`` and ``v`` holding ``arange(200, 208)``.
    """
    adata_awkward.obsm["X_pca"] = np.arange(8).reshape(4, 2)
    adata_awkward.obsm["X_umap"] = np.arange(100, 108).reshape(4, 2)
    adata_awkward.obsm["coords"] = pd.DataFrame(
        np.arange(200, 208).reshape(4, 2), index=adata_awkward.obs_names, columns=["u", "v"]
    )
    return adata_awkward


@pytest.fixture
def two_samples(adata) -> ad.AnnData:
    """The ``adata`` table with rows 1-2 sample ``test`` on ``test_shapes``, 3-4 ``other``."""
    adata.obs["sampleid"] = pd.Categorical(["test"] * 2 + ["other"] * 2)
    adata.obs["regions"] = pd.Categorical(["test_shapes"] * 2 + ["other_shapes"] * 2)
    adata.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
    return adata


@pytest.fixture
def both_axes(wide) -> ad.AnnData:
    """``wide`` with a ``(3, 2)`` ``varm`` store ``loadings`` and two samples on ``obs``.

    ``loadings`` is ``[[0, 1], [2, 3], [4, 5]]``; rows 1-2 are sample ``test``, 3-4
    ``other``.
    """
    wide.varm["loadings"] = np.arange(6).reshape(3, 2)
    wide.obs["sampleid"] = pd.Categorical(["test"] * 2 + ["other"] * 2)
    return wide


@pytest.fixture(
    params=[
        ([1, None, 3, 1], "Int64"),
        (["A", None, "B", "A"], "string"),
        (["A", None, "B", "A"], "category"),
        ([1.0, None, 3.0, 1.0], "float"),
    ],
    ids=["nullable-integer", "nullable-string", "categorical", "float"],
)
def adata_missing(request: pytest.FixtureRequest, adata: ad.AnnData) -> ad.AnnData:
    """``adata`` with ``obs["m"]`` holding the low value on rows 0 and 3, missing on row 1."""
    values, dtype = request.param
    adata.obs["m"] = pd.array(values, dtype=dtype)
    return adata


@pytest.fixture(params=["pandas", "dask"])
def missing_frame(request):
    """Three rows of every missing-capable dtype, the middle one missing, and a full column."""
    data = pd.DataFrame(
        {
            "nullable_int": pd.array([1, None, 2], dtype="Int64"),
            "nullable_str": pd.array(["a", None, "b"], dtype="string"),
            "categorical": pd.Categorical(["a", None, "b"]),
            "float_nan": np.array([1.0, np.nan, 2.0]),
            "full": [1, 2, 3],
        }
    )
    return data if request.param == "pandas" else dd.from_pandas(data, npartitions=2)


@pytest.fixture
def unobserved() -> ad.AnnData:
    """A table whose ``cell_type`` is ``[B, T, B, T]`` under categories ``[T, NK, B]``.

    ``NK`` is never observed, and ``score`` is ``[1, 2, 3, 4]``.
    """
    cell_type = pd.Categorical(["B", "T", "B", "T"], categories=["T", "NK", "B"])
    return create_anndata(
        AnnDataConfig(count=4, obs_cols={"cell_type": cell_type, "score": [1, 2, 3, 4]})
    )


@pytest.fixture
def nan_layer(adata: ad.AnnData) -> ad.AnnData:
    """``adata`` with ``normalized`` as float, ``NaN`` on row 0 throughout and at ``103``."""
    layer = adata.layers["normalized"].astype(float)
    layer[0] = np.nan
    layer[1, 0] = np.nan
    adata.layers["normalized"] = layer
    return adata


@pytest.fixture
def nan_ragged(adata_awkward: ad.AnnData) -> ad.AnnData:
    """``adata_awkward`` with a float field ``f:v`` of ``[[1.0, NaN], [NaN], [2.0], []]``."""
    rows = [[1.0, np.nan], [np.nan], [2.0], []]
    adata_awkward.obsm["f"] = ak.Array([[{"v": v} for v in row] for row in rows])
    return adata_awkward


@pytest.fixture
def nullable_float(adata: ad.AnnData) -> ad.AnnData:
    """``adata`` with ``obs["nullable"]`` a ``Float64`` column ``[0.5, NA, 1.5, 0.5]``."""
    adata.obs["nullable"] = pd.array([0.5, None, 1.5, 0.5], dtype="Float64")
    return adata


@pytest.fixture
def float32_pair() -> ad.AnnData:
    """Two rows of group ``A`` holding ``2**24`` and ``1`` as float32 in every storage shape.

    ``obs["v"]`` is flat, ``obsm["r"]`` is ragged with field ``v``, ``X`` is dense, and the
    ``sparse`` layer is CSR; each has one variable, ``var1``. Their sum, ``2**24 + 1``, is
    not a float32.
    """
    values = np.array([2**24, 1], dtype=np.float32)
    table = create_anndata(AnnDataConfig(count=2, n_vars=1, obs_cols={"group": ["A", "A"]}))
    table.obs["v"] = values
    table.obsm["r"] = ak.values_astype(ak.Array([[{"v": 2.0**24}], [{"v": 1.0}]]), np.float32)
    table.X = values[:, None]
    table.layers["sparse"] = csr_matrix(values[:, None])
    return table


@pytest.fixture
def none_row() -> ad.AnnData:
    """Groups ``A, A, B, B`` over a ragged ``r:v`` of ``[[1, 2], None, [None, 4], []]``.

    Row 1 is missing as a whole, row 2 holds one missing record, and row 3 is empty.
    """
    table = create_anndata(AnnDataConfig(count=4, obs_cols={"group": ["A", "A", "B", "B"]}))
    rows = [[{"v": 1.0}, {"v": 2.0}], None, [{"v": None}, {"v": 4.0}], []]
    table.obsm["r"] = ak.Array(rows)
    return table
