"""Spatial-omics analysis and visualization of :class:`~spatialdata.SpatialData` objects.

The subpackages cover loading projects (:mod:`~.io`), selecting and querying elements
(:mod:`~.tools`), analysis (:mod:`~.analysis`, :mod:`~.externals`), and plotting
(:mod:`~.plotting`).
"""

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
