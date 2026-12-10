"""Fixtures for the handler tests."""

import pytest
from spatialdata import SpatialData
from xarray import DataTree

from sidus.testing import LabelsConfig, SpatialDataConfig, create_labels, create_sdata


@pytest.fixture
def sdata_merged() -> SpatialData:
    """The root tables beside ``merged_rna``.

    Samples ``test`` and ``other``, ``X`` as ``arange(24)``.
    """
    return create_sdata(SpatialDataConfig(merged_samples=("test", "other")))


@pytest.fixture
def labels_multiscale() -> DataTree:
    """A multiscale 32x32 label image holding ids 1 and 9 as blocks side by side."""
    return create_labels(LabelsConfig(shape=(32, 32), label_ids=(1, 9), multiscale=True))
