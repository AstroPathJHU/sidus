"""Fixtures for the external tool tests."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from spatialdata import SpatialData

from sidus.externals import preprocess
from sidus.testing import AnnDataConfig, SpatialDataConfig, create_sdata


@pytest.fixture
def expression_sdata(request: pytest.FixtureRequest) -> SpatialData:
    """Count tables `test_rna` and `dummy` sharing one 60 by 30 `X`, and `merged_rna` of both.

    `X` holds seeded Poisson counts: three groups of 20 cells, each raising five marker genes
    from a mean of 2 to 15. `var_names` are `MT-CO1`, `RPL3`, `RPS4`, `HBB`, `HBP1`, `ABSENT`,
    then `GENE00` to `GENE23`; `ABSENT` and the last cell are zero throughout. Accepts
    `param` from `request` as a boolean to store `X` as CSR; dense by default.
    """
    sparse = getattr(request, "param", False)
    rng = np.random.default_rng(0)
    means = np.full((60, 30), 2.0)
    for group in range(3):
        means[group * 20 : (group + 1) * 20, 6 + group * 5 : 11 + group * 5] = 15.0
    counts = rng.poisson(means)
    counts[:, 5] = 0
    counts[-1] = 0
    #
    var_names = ["MT-CO1", "RPL3", "RPS4", "HBB", "HBP1", "ABSENT"]
    table_config = AnnDataConfig(
        n_vars=30,
        x=csr_matrix(counts) if sparse else counts,
        var_names=[*var_names, *(f"GENE{i:02d}" for i in range(24))],
    )
    config = SpatialDataConfig(
        count=60, table_config=table_config, merged_samples=("test", "dummy")
    )
    return create_sdata(config)


@pytest.fixture
def clustering_sdata(request: pytest.FixtureRequest) -> SpatialData:
    """Clustering-ready tables `test_rna` and `dummy` sharing one 60 by 20 `X`, and `merged_rna`.

    `X` holds log1p counts per 10,000 of seeded Poisson counts: three groups of 20 cells, group
    `g` raising `GENE{5g}` to `GENE{5g + 4}` from a mean of 2 to 15; `GENE15` to `GENE19` are
    background. `var["highly_variable"]` marks the 15 marker genes, `GENE15`, and `GENE16`.
    Each table keeps the builder's `normalized` layer beside `X`. Accepts `param` from
    `request` as a boolean to store `X` as CSR; dense by default.
    """
    sparse = getattr(request, "param", False)
    rng = np.random.default_rng(0)
    means = np.full((60, 20), 2.0)
    for group in range(3):
        means[group * 20 : (group + 1) * 20, group * 5 : (group + 1) * 5] = 15.0
    counts = rng.poisson(means)
    x = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    #
    table_config = AnnDataConfig(
        n_vars=20,
        x=csr_matrix(x) if sparse else x,
        var_names=[f"GENE{i:02d}" for i in range(20)],
    )
    config = SpatialDataConfig(
        count=60, table_config=table_config, merged_samples=("test", "dummy")
    )
    sdata = create_sdata(config)
    for table in sdata.tables.values():
        table.var["highly_variable"] = np.arange(20) < 17
    return sdata


@pytest.fixture
def filtered_expression_sdata(expression_sdata: SpatialData) -> SpatialData:
    """`expression_sdata` after `preprocess` drops the all-zero cell and housekeeping genes.

    Sample tables keep 59 cells and `merged_rna` 118, each with the 26 genes from `HBP1` on.
    """
    preprocess(expression_sdata, filter_cells_kwargs={"min_counts": 1})
    return expression_sdata
