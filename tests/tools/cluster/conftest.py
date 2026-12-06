"""Fixtures for the cluster tests."""

import numpy as np
import pytest
from spatialdata import SpatialData


@pytest.fixture
def domain_sdata(two_sample_sdata: SpatialData) -> SpatialData:
    """`two_sample_sdata` with two spatial domains planted in each table's `obsm["X_pca"]`.

    Table rows 0 to 14 (spot rows 0 to 2) form domain 0 and rows 15 to 29 (spot rows 3 to 5)
    domain 1. `X_pca` is 30 by 10, seeded normal noise of scale 0.5 around 0 in domain 0 and
    around 3 in domain 1.
    """
    rng = np.random.default_rng(0)
    centres = np.repeat([0.0, 3.0], 15)[:, None]
    for table in two_sample_sdata.tables.values():
        table.obsm["X_pca"] = rng.normal(centres, 0.5, size=(30, 10))
    return two_sample_sdata
