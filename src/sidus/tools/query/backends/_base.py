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

from typing import Literal, Protocol

import awkward as ak
import numpy as np
import pandas as pd

from sidus.shared._constants import AnnDataCONST
from sidus.tools.query._compiler import BaseQueryCompiler
from sidus.tools.query._expr import Expr, Select


class QueryEngine[DataT, CompiledExprT](Protocol):
    """The operations the query front end needs from a backend."""

    def __init__(self, data: DataT, axis: Literal["obs", "var"] = AnnDataCONST.OBS):
        self.data = data
        self.axis = axis
        self._compiler = BaseQueryCompiler[CompiledExprT](data, axis=axis)

    def _as_select(self, expr: Expr) -> Select:
        """Extract the select expression from a general expression."""
        return Select.parse(expr)

    def select_masks(self, expr: Expr) -> pd.Series | ak.Array | np.ndarray | None:
        """Build the flat axis mask and, when ragged, the element-level mask.

        A ``None`` predicate passes ``mask`` through, labeled by the join
        axis. ``name`` labels the predicate in error messages.
        """

    def select_data(
        self, expr: Expr, mask: np.ndarray | pd.Series | ak.Array | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Project ``plan``'s columns, restricted by the masks."""

    def on_sampleid(self, expr: Expr, sampleid: str | None = None) -> Select:
        """Return ``query`` constrained to ``sampleid``, when that is wanted."""

    def compile(self, expr: Expr) -> CompiledExprT:
        """Lower ``expr`` against this engine's table into a reusable artifact."""
        return self._compiler.compile(expr)

    def execute(
        self, expr: Expr | CompiledExprT, data: DataT | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Compile ``expr`` and run it against ``data``, defaulting to this table."""
        compiled = self._compiler.compile(expr) if isinstance(expr, Expr) else expr
        return compiled(self.data if data is None else data)
