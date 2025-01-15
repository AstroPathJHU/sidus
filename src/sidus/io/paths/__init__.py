"""
Classes to build reference locations for the spatial paths.

"""

from .samplerefs import SampleSpatialPaths
from .projectrefs import ProjectSpatialPaths
from .visiumrefs import VisiumSpatialPaths
from .astropathrefs import AstroPathProjectPaths
from .astropathrefs import AstroPathMxFSpatialPaths

__all__ = (
    "SampleSpatialPaths",
    "ProjectSpatialPaths",
    "VisiumSpatialPaths",
    "AstroPathProjectPaths",
    "AstroPathMxFSpatialPaths",
)
