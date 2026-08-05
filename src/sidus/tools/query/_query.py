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
from typing import Any, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData

from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools.query._compiler import CompiledExpr
from sidus.tools.query._query_config import Query
from sidus.tools.query.backends._anndata import AnnDataCompiler, _AnnDataExpr
from sidus.utils._tables import get_sampleid, get_sidus_keys

CROSS_AXIS = (
    "Cross-axis predicate: %s resolves on the '%s' axis but the query joins on "
    "'%s'. Reduce it to the join axis with an aggregation first."
)
NO_AGGREGATOR = (
    "Predicate on %s spans both axes and would produce a two-dimensional mask. "
    "Add an aggregator ('mean', 'any', 'all') to reduce it to the '%s' axis."
)


class _CompiledQuery:
    """Shared compile-and-check behavior for the two entry points."""

    def __init__(self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS):
        self.table = table
        self.axis = axis
        self.compiler = AnnDataCompiler(table, axis=axis)

    def _check_alignment(self, compiled: CompiledExpr, name: str) -> None:
        """Reject a predicate that cannot produce a mask on the join axis.

        The sole source of both errors :meth:`TablesFilter.get_group_masks`
        documents.

        Args:
            compiled: The compiled predicate to check.
            name: How to name the predicate in the error message.

        Raises:
            ValueError: If the predicate aligns to no axis, meaning it spans
                both and would produce a two-dimensional mask.
            NotImplementedError: If it aligns to the axis this query does not
                join on.
        """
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
        groups: The group query, in any shape :data:`QueryInput` allows.
        axis: The axis the resulting mask aligns to.
        **kwargs: Further clause keys -- ``where``, ``column``, ``groupby`` --
            set alongside ``groups`` on the same query, not merged into it.

    Examples:
        Filtering a table whose ``obs["group"]`` reads ``["A", "B", "A", "B"]``
        gives a mask labeled by ``obs_names``::

            >>> mask, ragged = TablesFilter(table, groups={"group": "A"}).get_group_masks()
            >>> mask.to_numpy()
            array([ True, False,  True, False])
            >>> ragged is None
            True
    """

    def __init__(
        self,
        table: AnnData,
        sampleid: str | None = None,
        groups: Query | str | Mapping[str, Any] | Sequence[Any] | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        **kwargs: Any,
    ):
        super().__init__(table, axis)
        self.sampleid = sampleid
        self.query = self._resolve_sample(Query(groups=groups, **kwargs))

    def _resolve_sample(self, query: Query) -> Query:
        """Return ``query`` constrained to ``sampleid``, when that is wanted.

        Returns the query untouched unless a ``sampleid`` was given, the table
        carries it, and the query does not already constrain the sample key.

        When it does apply, the result is rebuilt from the incoming ``where``
        plus the new sample filter -- any projection or grouping is dropped.
        That is invisible to :class:`TablesFilter`, which reads only ``where``,
        but makes this unsafe to reuse for a query whose other clauses matter.
        """
        sample_key = get_sidus_keys(self.table)[2]
        constrained = any(column.field == sample_key for column in query.iter_query())
        if (
            self.sampleid is None
            or constrained
            or self.sampleid not in get_sampleid(self.table)
        ):
            return query
        sample_filter = {sample_key: self.sampleid}
        if query.map.where is None:
            return Query(groups=sample_filter)
        return Query(where=query.map.where, groups=sample_filter)

    def _as_indexed_series(self, values: np.ndarray | pd.Series) -> pd.Series:
        """Return ``values`` as a mask labeled by the axis it aligns to."""
        indices = (
            self.table.obs_names if self.axis == AnnDataCONST.OBS else self.table.var_names
        )
        if isinstance(values, pd.Series):
            return values.set_axis(indices)
        return pd.Series(np.asarray(values), index=indices)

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
        predicate = self.query.map.where
        if predicate is None:
            resolved = None if mask is None else self._as_indexed_series(mask)
            return resolved, None
        #
        compiled = predicate.compile(self.compiler)
        self._check_alignment(compiled, self.query.as_string() or repr(self.axis))
        #
        result = compiled(self.table)
        ragged = result if compiled.is_awkfield else None
        flat = ak.any(result, axis=1) if compiled.is_awkfield else result
        #
        out = self._as_indexed_series(flat)
        if mask is not None:
            out &= self._as_indexed_series(mask)
        return out, ragged


class TablesSelector(_CompiledQuery):
    """Selects data from a table for a column query.

    Args:
        table: The table to select from.
        column: The column query, in any shape :data:`QueryInput` allows.
        mask: A mask aligned to ``axis`` restricting the selection.
        awkward_mask: A ragged mask restricting ragged selections.
        axis: The axis being selected along.
        **kwargs: Further clause keys -- ``where``, ``groups``, ``groupby`` --
            and column coordinates such as ``layer_name``, set alongside
            ``column`` on the same query, not merged into it.
    """

    def __init__(
        self,
        table: AnnData,
        column: Query | str | Mapping[str, Any] | Sequence[Any] | None = None,
        mask: np.ndarray | pd.Series | None = None,
        awkward_mask: ak.Array | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        **kwargs: Any,
    ):
        super().__init__(table, axis)
        self.mask = mask
        self.awkward_mask = awkward_mask
        self.query = Query(column=column, **kwargs)

    def _apply_mask(self, values: Any, compiled: _AnnDataExpr | None = None) -> Any:
        """Restrict ``values`` to the mask, along the axis being selected.

        Applied *after* the read rather than by narrowing the table first.
        Restricting the table builds an AnnData view, which materializes the
        whole of a layer before a single column is taken out of it, and -- more
        importantly -- re-indexes the axis that ``awkward_mask`` is aligned to.

        Args:
            values: The values read for the projection.
            compiled: The artifact that produced them, or ``None`` for the
                primary matrix, which spans both axes by definition.
        """
        if self.mask is None:
            return values
        selector = np.asarray(self.mask)
        #
        spans_both_axes = compiled is None or (
            compiled.axis is None and not compiled.is_awkfield
        )
        if spans_both_axes and np.ndim(values) > 1:
            return values[selector] if self.axis == AnnDataCONST.OBS else values[:, selector]
        return values[selector]

    def select_from_queries(self) -> pd.Series | pd.DataFrame | np.ndarray | ak.Array:
        """Return the selected data.

        Returns:
            The projected values. One projection returns whatever it read -- a
            pandas extension array for metadata, an array for a matrix column,
            an ``ak.Array`` for a ragged field. Several return a
            ``(n_entities, n_fields)`` frame, so they sit side by side rather
            than stacking. With nothing projected this falls back to the
            primary matrix, which is what a caller asking only for a layer
            expects.
        """
        if not self.query.map.columns:
            return self._apply_mask(self.table.X)
        #
        compiled = self.query.map.compile(self.compiler)
        values = compiled(self.table)
        #
        # The ragged mask selects *within* each row and leaves the outer length
        # alone; the flat mask then drops rows. Both were built against the
        # unrestricted table, so this order is the only one that lines up.
        if compiled.is_awkfield and self.awkward_mask is not None:
            values = values[self.awkward_mask]
        return self._apply_mask(values, compiled)
