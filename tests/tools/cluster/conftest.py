"""Fixtures for the cluster tests."""

import numpy as np
import pytest
from spatialdata import SpatialData


@pytest.fixture
def domain_sdata(request: pytest.FixtureRequest, two_sample_sdata: SpatialData) -> SpatialData:
    """`two_sample_sdata` with spatial domains planted in each table's `obsm["X_pca"]`.

    Accepts `param` from `request` as the number of domains, 2 by default. The 30 table rows
    split into that many equal runs of consecutive rows, each a band of whole spot rows: rows
    0 to 14 and 15 to 29 for two domains. `X_pca` is 30 by 10, seeded normal noise of scale
    0.5 around 3 times the domain number.
    """
    n_domains = getattr(request, "param", 2)
    rng = np.random.default_rng(0)
    centres = np.repeat(3.0 * np.arange(n_domains), 30 // n_domains)[:, None]
    for table in two_sample_sdata.tables.values():
        table.obsm["X_pca"] = rng.normal(centres, 0.5, size=(30, 10))
    return two_sample_sdata
