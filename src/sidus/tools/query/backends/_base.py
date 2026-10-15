"""The execution seam between the query front end and storage backends.

An engine owns whatever executes a compiled plan -- an AnnData table here, a
connection for a SQL backend, a GeoDataFrame for a spatial-join backend -- and
exposes the operations :mod:`sidus.tools.query._query` is written against.
Adding a backend means implementing this protocol; the front end does not
change.

Cross-engine joins happen *above* the engines. An engine returns relations: a
projection comes back as what it read, with no row labels of its own. The
coordinator projects the binding key into every sub-plan it hands an engine, so
each relation carries the keys it aligns on as fields, and relations are merged
column-to-column on those projected keys. A mask from ``select_masks`` is
positional along the engine's join axis.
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
    (:meth:`execute`). Reads return relations -- a mask along the join axis, a
    projection as the bare read or a frame of the projected fields -- which a
    coordinator aligns by the keys they project, without knowing how each
    engine stores data.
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
