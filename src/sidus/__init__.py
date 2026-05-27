"""data visualization and stuff."""

# Patch SpatialData to add support for displacement field transforms.
# pylint: disable=unused-import
from sidus.shared import _spatialdata_patch  # noqa: F401, I001

# Import submodules
from sidus import analysis
from sidus import externals
from sidus import io
from sidus import logging
from sidus import plotting
from sidus import shared
from sidus import tools

__all__ = (
    "analysis",
    "io",
    "externals",
    "logging",
    "plotting",
    "shared",
    "tools",
)
