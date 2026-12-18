"""data visualization and stuff."""

from importlib.metadata import version

# Patch SpatialData to add support for displacement field transforms.
from sidus.shared import _spatialdata_patch

# Import submodules
from sidus import analysis, externals, io, logging, plotting, shared, tools, utils

__version__ = version("sidus")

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
