"""Backend specific fixtures."""

import pytest

from tests._factories import AnnDataConfig, create_anndata


@pytest.fixture(
    params=[
        {"shape": (4, 1), "sparse": True},
        {"shape": (4, 1), "sparse": False},
        {"shape": (1, 3), "sparse": True},
        {"shape": (1, 3), "sparse": False},
    ],
    ids=[
        "one-variable-sparse",
        "one-variable-dense",
        "one-observation-sparse",
        "one-observation-dense",
    ],
)
def degenerate_adata(request: pytest.FixtureRequest):
    """A whole-layer read keeps both axes even when one is length one."""
    shape = request.param["shape"]
    return create_anndata(
        AnnDataConfig(
            n_cells=shape[0],
            n_vars=shape[1],
            obs_cols=None,
            var_cols=None,
            instance_key=None,
            as_csr_matrix=request.param["sparse"],
        )
    )
