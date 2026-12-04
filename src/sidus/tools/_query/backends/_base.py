"""The execution seam between the query front end and storage backends.

An engine owns whatever executes a compiled plan -- an AnnData table here, a connection for
a SQL backend, a GeoDataFrame for a spatial-join backend -- and exposes the operations
:mod:`sidus.tools._query._query` is written against. Adding a backend means implementing
this protocol; the front end does not change.

Three layers divide the work a query reaches here. The engine holds the store and answers
the front end, its compiler holds every decision that needs the store's layout, and the
coordinator holds what spans two engines. The split is what keeps a backend addable -- the
front end learns one protocol, and everything a new store brings with it is private to its
compiler.

Cross-engine joins happen *above* the engines. An engine returns relations where a projection
comes back as what it read, with no row labels of its own. The coordinator projects the
binding key into every sub-plan it hands an engine, so each relation carries the keys it
aligns on as fields, and relations are merged column-to-column on those projected keys. A
mask from ``select_masks`` is positional along the join axis of the relation the plan runs on,
which has already been filtered by the query's ``where`` clause.

The coordinator aligns the relations by the keys they project, without knowing how each engine
stores data. The engine's compiler refuses a plan carrying a :class:`~.Join`, it must be resolved
by the coordinator.
"""

from typing import Any, Literal, Protocol

import awkward as ak
import numpy as np
import pandas as pd

from sidus.logging.exceptions import QueryFormRefusalError, QueryPlanTypeError
from sidus.shared._constants import AnnDataCONST
from sidus.tools._query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools._query._expr import Expr, Select
from sidus.tools._query._types import JoinType

type DataGeneric = type
"""The input data from the query engine"""

type EngineExprGeneric = CompiledExpr | type
"""THe compiled expression owned by the engine vs. the compiler."""


class QueryEngine[DataGeneric: type, EngineExprGeneric: CompiledExpr | type](Protocol):
    """The operations the query front end needs from a backend.

    An engine owns the table in ``data`` and the join ``axis`` queries align to. It lowers a
    plan through its compiler into a reusable artifact (:meth:`~.QueryEngine.compile`) and
    runs that artifact against ``data`` (:meth:`~.QueryEngine.execute`). Reads return
    relations which are either a mask along the join axis, a projection as the bare read or a
    frame of the projected fields. A coordinator aligns relations by the keys they project,
    without knowing how each engine stores data.

    A method earns its place here by being something the front end or the coordinator must
    ask of any backend, such as restricting a plan to a sample or a region, taking a mask,
    or taking data. How a plan is lowered, and every decision that needs the store's
    layout, stays in the engine's compiler, which callers reach only through this protocol.
    """

    data: DataGeneric
    axis: Literal["obs", "var"]
    _compiler: BaseQueryCompiler[EngineExprGeneric]

    def __init__(
        self, data: DataGeneric, axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> None:
        """Initialize the query engine with the given data and axis."""

    def _as_select(self, expr: Select, form: str | None = None) -> Select:
        """Return the plan ``expr``, refusing a bare node and a relational join.

        A grouped plan is refused when asked for in a named ``form``; the data form names none.
        """
        if not isinstance(expr, Select):
            raise QueryPlanTypeError(expr)
        self._compiler.refuse_join(expr)
        #
        if form is not None and expr.groupby is not None:
            keys = [key.output_label for key in expr.groupby.keys]
            raise QueryFormRefusalError(QueryFormRefusalError.GROUPED_PLAN, form, keys)
        #
        return expr

    def select_masks(self, expr: Select) -> pd.Series | ak.Array | np.ndarray | None:
        """Build the flat axis mask for the plan ``expr``, and the element mask when ragged."""

    def select_data(self, expr: Select) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Project the plan ``expr``'s columns, restricted along the join axis by its filter."""

    def on_sampleid(self, expr: Select, sampleid: str | None = None) -> Select:
        """Return the plan ``expr`` restricted to ``sampleid``, when given."""

    def on_region(self, expr: Select, region: str | None = None) -> Select:
        """Return the plan ``expr`` restricted to the ``region``, when given."""

    def compile(self, expr: Expr) -> EngineExprGeneric:
        """Lower ``expr`` against this engine's table into a reusable artifact."""
        return self._compiler.compile(expr)

    def execute(
        self, expr: Expr | EngineExprGeneric, data: DataGeneric | None = None
    ) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Compile ``expr`` and run it against ``data``, defaulting to this table."""
        compiled = self._compiler.compile(expr) if isinstance(expr, Expr) else expr
        return compiled(self.data if data is None else data)


class MergableEngine(Protocol):
    """The join-execution capability of the engine that owns the spatial frame.

    Merging sits outside :class:`~.QueryEngine` because only the engine holding the relation
    a join lands on can perform it; the coordinator requires it of its left engine, and of
    no other. See :class:`~.QueryCoordinator` for additional details on the join execution.
    """

    def merge(
        self,
        right: pd.DataFrame,
        left_on: str | tuple[str, str],
        right_on: str | tuple[str, str],
        how: JoinType | Literal["inner", "left"],
        left: Any | None = None,
    ) -> Any:
        """Merge the annotation relation ``right`` onto the frame, column-to-column.

        Args:
            right: The annotation relation: a pandas frame carrying ``right_on`` as
                column(s) beside the labels it contributes.
            left_on: The frame-side binding key, a column or the index addressed by name.
            right_on: The annotation-side binding key, column(s) of ``right``.
            how: The join policy, ``inner`` or ``left``.
            left: The frame to merge onto, ``None`` for the engine's full frame.

        Returns:
            The annotated frame, lazy when ``left`` is.
        """
