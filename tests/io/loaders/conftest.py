"""Fixtures for the io loader tests."""

import pytest

from sidus.testing import create_axes


@pytest.fixture
def axes2d():
    """Create standard 2D axes configuration for testing."""
    return create_axes()
