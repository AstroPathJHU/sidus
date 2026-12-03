"""Fixtures for the io tests."""

from pathlib import Path

import pytest

from sidus.testing import Data
from sidus.testing.test_io import XeniumConfig, create_xenium_sample


@pytest.fixture
def xenium_sample(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """The sample path of an XOA output written into ``tmp_path``.

    Accepts `param` from `request` as a mapping of `XeniumConfig` overrides.
    """
    overrides = getattr(request, "param", {})
    return create_xenium_sample(tmp_path, Data.SAMPLEID, XeniumConfig(**overrides))
