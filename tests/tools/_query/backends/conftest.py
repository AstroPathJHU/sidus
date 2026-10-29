"""Backend specific fixtures."""

import anndata as ad
import awkward as ak
import numpy as np
import pandas as pd
import pytest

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


@pytest.fixture
def wide(adata_awkward: ad.AnnData) -> ad.AnnData:
    """``adata_awkward`` with dense ``obsm`` stores ``X_pca`` (``arange(8)``) and ``X_umap``.

    Both are ``(4, 2)``; ``X_umap`` holds ``arange(100, 108)``.
    """
    adata_awkward.obsm["X_pca"] = np.arange(8).reshape(4, 2)
    adata_awkward.obsm["X_umap"] = np.arange(100, 108).reshape(4, 2)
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
