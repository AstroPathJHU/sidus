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
``select_masks``/``select_data`` -- that is the hook a coordinator uses to
join SQL or GeoDataFrame results with AnnData results.
"""

from typing import Literal, Protocol

import awkward as ak
import numpy as np
import pandas as pd

from sidus.shared._constants import AnnDataCONST
from sidus.tools.query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools.query._expr import Expr, Select

type DataGeneric = type
"""The input data from the query engine"""

type EngineExprGeneric = CompiledExpr | type
"""THe compiled expression owned by the engine vs. the compiler."""


class QueryEngine[DataGeneric: type, EngineExprGeneric: CompiledExpr | type](Protocol):
    """The operations the query front end needs from a backend.

    An engine owns the table in ``data`` and the join ``axis`` queries align
    to. It lowers a plan through its compiler into a reusable artifact
    (:meth:`compile`) and runs that artifact against ``data``
    (:meth:`execute`). Reads return labeled containers -- a mask indexed by
    the join axis, a projection labeled by the plan's ``instance_key`` -- so a
    coordinator can combine results from different engines without knowing
    how each one stores data.
    """

    data: DataGeneric
    axis: Literal["obs", "var"]
    _compiler: BaseQueryCompiler[EngineExprGeneric]

    def __init__(
        self, data: DataGeneric, axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> None:
        """Initialize the query engine with the given data and axis."""

    def select_masks(self, expr: Expr) -> pd.Series | ak.Array | np.ndarray | None:
        """Build the flat axis mask for ``expr``, and the element-level mask when ragged."""

    def select_data(
        self, expr: Expr, mask: np.ndarray | pd.Series | ak.Array | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Project ``expr``'s columns, restricted along the join axis by ``mask``."""

    def on_sampleid(self, expr: Expr, sampleid: str | None = None) -> Select:
        """Return ``expr`` as a :class:`~.Select` restricted to ``sampleid``, when given."""

    def compile(self, expr: Expr) -> EngineExprGeneric:
        """Lower ``expr`` against this engine's table into a reusable artifact."""
        return self._compiler.compile(expr)

    def execute(
        self, expr: Expr | EngineExprGeneric, data: DataGeneric | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Compile ``expr`` and run it against ``data``, defaulting to this table."""
        compiled = self._compiler.compile(expr) if isinstance(expr, Expr) else expr
        return compiled(self.data if data is None else data)
