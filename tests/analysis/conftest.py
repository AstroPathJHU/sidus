"""Tests for the var set metrics in `sidus.analysis.metrics`."""

import numpy as np
import pytest
from spatialdata import SpatialData

from sidus.testing import AnnDataConfig, SpatialDataConfig, create_sdata


@pytest.fixture
def sdata_vars(request: pytest.FixtureRequest) -> SpatialData:
    """Tables `a_rna`, `dummy`, and `merged_rna` (samples `a` then `b`) over four vars.

    Six cells per sample; row `r` of `X` holds `4r` to `4r + 3`, counting on across the
    merged table, and the `alt` layer holds 10, 0, 10, 0 on every row. Accepts `param` from
    `request` as the var names; `G0` to `G3` by default.
    """
    var_names = getattr(request, "param", ["G0", "G1", "G2", "G3"])
    alt = np.tile([10.0, 0.0, 10.0, 0.0], (6, 1))
    table_config = AnnDataConfig(n_vars=4, var_names=var_names, layers={"alt": alt})
    config = SpatialDataConfig(
        sampleid="a", count=6, merged_samples=("a", "b"), table_config=table_config
    )
    return create_sdata(config)
