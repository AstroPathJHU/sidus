"""Fixtures for the handler tests."""

import pytest
from spatialdata import SpatialData

from sidus.testing import SpatialDataConfig, create_sdata


@pytest.fixture
def sdata_merged() -> SpatialData:
    """The root tables beside ``merged_rna``.

    Samples ``test`` and ``other``, ``X`` as ``arange(24)``.
    """
    return create_sdata(SpatialDataConfig(merged_samples=("test", "other")))
