"""data visualization and stuff"""

# Patch SpatialData to add support for displacement field transforms.
# pylint: disable=unused-import
from sidus.shared import _spatialdata_patch  # noqa: F401

# Import submodules
from sidus import analysis
from sidus import io
from sidus import logging
from sidus import plotting
from sidus import shared
from sidus import tools
from sidus import externals

__all__ = (
    "analysis",
    "io",
    "logging",
    "plotting",
    "shared",
    "tools",
    "externals",
)
