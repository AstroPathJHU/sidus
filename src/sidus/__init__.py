"""data visualization and stuff."""

# Patch SpatialData to add support for displacement field transforms.
# pylint: disable=unused-import
from sidus.shared import _spatialdata_patch  # noqa: F401

# Import submodules
from sidus import analysis, externals, io, logging, plotting, shared, tools, utils

__all__ = (
    "analysis",
    "externals",
    "io",
    "logging",
    "plotting",
    "shared",
    "tools",
    "utils",
)
