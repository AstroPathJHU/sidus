"""Convenience constructors for ``sidus`` element selection requests.

This subpackage supports internal normalization of user-facing sample
and SpatialData element inputs. Public plotting, analysis, and handler APIs
accept flexible selectors such as sample IDs, element labels, direct objects,
or mapping-based element configs; those inputs are normalized into element
requests and resolved internally before downstream tools access data.

Only the constructor helpers are exported here so downstream code can build
explicit element requests when needed and pass them to higher-level APIs.
"""

from sidus.tools.elements._elements import (
    element,
    images,
    labels,
    points,
    shapes,
    tables,
)

__all__ = (
    "element",
    "images",
    "labels",
    "points",
    "shapes",
    "tables",
)
