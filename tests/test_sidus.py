"""Test the top-level sidus package."""

from importlib.metadata import version

import sidus


def test_version_matches_distribution_when_installed():
    """``sidus.__version__`` is the installed distribution's version."""
    assert sidus.__version__ == version("sidus")
