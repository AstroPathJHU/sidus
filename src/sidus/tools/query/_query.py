"""Applies query configurations to AnnData tables.

Both entry points compile their configuration once through
:class:`~sidus.tools.query.backends._anndata.AnnDataCompiler` and then execute
it. The compiled artifact reports which axis it aligns to and whether it is
ragged, so the axis bookkeeping these classes used to do by hand -- grouping
predicates by axis, deciding when to reduce a ragged mask -- is now read off
the artifact rather than reconstructed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData

from sidus.tools.query._compiler import CompiledExpr
from sidus.tools.query._query_config import Query
from sidus.tools.query.backends._anndata import AnnDataCompiler
from sidus.utils._tables import get_sampleid, get_sidus_keys

QueryInput = Query | str | Mapping[str, Any] | Sequence[Any] | None

CROSS_AXIS = (
    "Cross-axis predicate: %s resolves on the '%s' axis but the query joins on "
    "'%s'. Reduce it to the join axis with an aggregation first."
)
NO_AGGREGATOR = (
    "Predicate on %s spans both axes and would produce a two-dimensional mask. "
    "Add an aggregator ('mean', 'any', 'all') to reduce it to the '%s' axis."
)


def _axis_index(table: AnnData, axis: str) -> pd.Index:
    """Return the entity labels for ``axis``."""
    return table.obs_names if axis == "obs" else table.var_names


def _as_series(values: Any, table: AnnData, axis: str) -> pd.Series:
    """Return ``values`` as a mask labeled by the axis it aligns to."""
    if isinstance(values, pd.Series):
        return values.set_axis(_axis_index(table, axis))
    return pd.Series(np.asarray(values), index=_axis_index(table, axis))


class _CompiledQuery:
    """Shared compile-and-check behavior for the two entry points."""

    def __init__(self, table: AnnData, axis: Literal["obs", "var"] = "obs"):
        self.table = table
        self.axis = axis
        self.compiler = AnnDataCompiler(table, axis=axis)

    def _check_alignment(self, compiled: CompiledExpr, name: str) -> None:
        """Reject a predicate that cannot produce a mask on the join axis."""
        if compiled.axis is None:
            raise ValueError(NO_AGGREGATOR % (name, self.axis))
        if compiled.axis != self.axis:
            raise NotImplementedError(CROSS_AXIS % (name, compiled.axis, self.axis))


class TablesFilter(_CompiledQuery):
    """Builds axis-aligned masks from a group query.

    Args:
        table: The table to filter.
        sampleid: When the table carries a sample key and the query does not
            already constrain it, restrict to this sample.
        groups: The group query, in any shape :class:`~.Query` accepts.
        axis: The axis the resulting mask aligns to.
        **kwargs: Additional query keywords, merged into ``groups``.

    Examples:
        >>> mask, ragged = TablesFilter(
        ...     table, groups={"group": "A"}
        ... ).get_group_masks()
        >>> mask.to_numpy()
        array([ True, False,  True, False])
    """

    def __init__(
        self,
        table: AnnData,
        sampleid: str | None = None,
        groups: QueryInput = None,
        axis: Literal["obs", "var"] = "obs",
        **kwargs: Any,
    ):
        super().__init__(table, axis)
        self.sampleid = sampleid
        self.query = self._resolve_sample(Query(groups=groups, **kwargs))

    def _resolve_sample(self, query: Query) -> Query:
        """Add a sample constraint when one is wanted and not already present."""
        sample_key = get_sidus_keys(self.table)[2]
        constrained = any(column.field == sample_key for column in query.iter_query())
        if (
            self.sampleid is None
            or constrained
            or self.sampleid not in get_sampleid(self.table)
        ):
            return query
        sample_filter = {sample_key: self.sampleid}
        if query.plan.where is None:
            return Query(groups=sample_filter)
        return Query(where=query.plan.where, groups=sample_filter)

    def get_group_masks(
        self, mask: np.ndarray | pd.Series | None = None
    ) -> tuple[pd.Series | None, ak.Array | None]:
        """Return the axis mask and the ragged mask for this query.

        Args:
            mask: An existing mask to intersect with, aligned to ``axis``.

        Returns:
            A ``(mask, ragged_mask)`` pair. The first is always aligned to the
            join axis. The second is ``None`` unless the query reached into a
            ragged representation, in which case it retains the element-level
            detail the reduced mask cannot express.

        Raises:
            ValueError: If a predicate spans both axes without an aggregator.
            NotImplementedError: If a predicate resolves on the other axis.
        """
        predicate = self.query.plan.where
        if predicate is None:
            resolved = None if mask is None else _as_series(mask, self.table, self.axis)
            return resolved, None
        #
        compiled = predicate.compile(self.compiler)
        self._check_alignment(compiled, self.query.as_string() or repr(self.axis))
        #
        result = compiled(self.table)
        ragged = result if compiled.jagged else None
        flat = ak.any(result, axis=1) if compiled.jagged else result
        #
        out = _as_series(flat, self.table, self.axis)
        if mask is not None:
            out &= _as_series(mask, self.table, self.axis)
        return out, ragged


class TablesSelector(_CompiledQuery):
    """Selects data from a table for a column query.

    Args:
        table: The table to select from.
        column: The column query, in any shape :class:`~.Query` accepts.
        mask: A mask aligned to ``axis`` restricting the selection.
        awkward_mask: A ragged mask restricting ragged selections.
        axis: The axis being selected along.
        **kwargs: Additional query keywords, merged into ``column``.
    """

    EMPTY: ClassVar[str] = "Selecting from an empty query requires a layer or column."

    def __init__(
        self,
        table: AnnData,
        column: QueryInput = None,
        mask: np.ndarray | pd.Series | None = None,
        awkward_mask: ak.Array | None = None,
        axis: Literal["obs", "var"] = "obs",
        **kwargs: Any,
    ):
        super().__init__(table, axis)
        self.mask = mask
        self.awkward_mask = awkward_mask
        self.query = Query(column=column, **kwargs)

    def _restrict(self, table: AnnData) -> AnnData:
        """Return the table narrowed to the current mask."""
        if self.mask is None:
            return table
        selector = np.asarray(self.mask)
        return table[selector] if self.axis == "obs" else table[:, selector]

    def select_from_queries(self) -> pd.Series | np.ndarray | ak.Array | None:
        """Return the selected data.

        With nothing projected this falls back to the primary matrix, which is
        what a caller asking only for a layer expects.
        """
        table = self._restrict(self.table)
        columns = self.query.plan.columns
        #
        if not columns:
            return table.X
        #
        selected = []
        for node in columns:
            compiled = node.compile(self.compiler)
            values = compiled(table)
            if compiled.jagged and self.awkward_mask is not None:
                values = values[self.awkward_mask]
            selected.append(values)
        #
        if len(selected) == 1:
            return selected[0]
        return np.concatenate(selected, axis=0)
