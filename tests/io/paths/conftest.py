""" my conftest """

import pytest


@pytest.fixture
def sample_path_pt19():
    """A second sample path to test."""
    return "X:/pt19"


@pytest.fixture
def sample_path_pt15():
    """A second sample path to test."""
    return "X:/pt15"
