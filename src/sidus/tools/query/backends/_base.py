"""The execution seam between the query front end and storage backends.

An engine owns whatever executes a compiled plan -- an AnnData table here, a
connection for a SQL backend, a GeoDataFrame for a spatial-join backend -- and
exposes the operations :mod:`sidus.tools.query._query` is written against.
Adding a backend means implementing this protocol; the front end does not
change.

Cross-engine joins happen *above* the engines, on data keyed by join labels.
The protocol therefore returns labeled containers rather than positional
arrays: an engine's mask is indexed by its join axis, and a projection is
labeled by the plan's ``instance_key`` when one is present. A mask computed by
one engine is plain labeled data, so it can restrict another engine's
``filter_masks``/``select`` -- that is the hook a coordinator uses to join SQL
or GeoDataFrame results with AnnData results.
"""

from typing import Any, Protocol

import awkward as ak
import numpy as np
import pandas as pd

from sidus.tools.query._expr import Expr, Select


class QueryEngine(Protocol):
    """The operations the query front end needs from a backend."""

    def filter_masks(
        self,
        predicate: Expr | None,
        *,
        mask: np.ndarray | pd.Series | None = None,
        name: str = "",
    ) -> tuple[pd.Series | None, ak.Array | None]:
        """Build the flat axis mask and, when ragged, the element-level mask.

        A ``None`` predicate passes ``mask`` through, labeled by the join
        axis. ``name`` labels the predicate in error messages.
        """

    def select(
        self,
        plan: Select,
        *,
        mask: np.ndarray | pd.Series | None = None,
        ragged_mask: ak.Array | None = None,
    ) -> Any:
        """Project ``plan``'s columns, restricted by the masks."""
