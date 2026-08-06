"""Front ends applying user query configurations to AnnData tables.

Both entry points normalize raw user grammar into a :class:`Query` and apply
the sidus-domain rewrites -- constraining a query to a sample -- before
delegating to the backend engine
(:class:`~sidus.tools.query.backends._anndata.AnnDataEngine`). Compilation,
alignment checking, and execution mechanics live on the engine; nothing here
touches storage.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData

from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools.query._query_config import Query
from sidus.tools.query.backends._anndata import AnnDataEngine
from sidus.tools.query.backends._base import QueryEngine
from sidus.utils._tables import get_sampleid, get_sidus_keys


class _QueryFrontEnd:
    """Shared construction: one backend engine per ``(table, axis)`` pair."""

    def __init__(self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS):
        self.table = table
        self.axis = axis
        # Annotated as the seam, not the concrete engine: the front end may
        # only use what every backend provides.
        self.engine: QueryEngine = AnnDataEngine(table, axis=axis)


class TablesFilter(_QueryFrontEnd):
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
        carries it, and the query does not already constrain the sample key. A
        table with no sample column at all reads as not carrying it.

        When it does apply, the result is rebuilt from the incoming ``where``
        plus the new sample filter -- any projection or grouping is dropped.
        That is invisible to :class:`TablesFilter`, which reads only ``where``,
        but makes this unsafe to reuse for a query whose other clauses matter.
        """
        sample_key = get_sidus_keys(self.table)[2]
        constrained = any(column.field == sample_key for column in query.iter_query())
        carried = get_sampleid(self.table) or ()
        if self.sampleid is None or constrained or self.sampleid not in carried:
            return query
        sample_filter = {sample_key: self.sampleid}
        if query.map.where is None:
            return Query(groups=sample_filter)
        return Query(where=query.map.where, groups=sample_filter)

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
            CompileError: If a predicate spans both axes without an
                aggregator, or resolves on the axis this query does not
                join on.
        """
        predicate = self.query.map.where
        return self.engine.filter_masks(
            predicate,
            mask=mask,
            name="" if predicate is None else self.query.as_string() or repr(self.axis),
        )


class TablesSelector(_QueryFrontEnd):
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
        return self.engine.select(
            self.query.map, mask=self.mask, ragged_mask=self.awkward_mask
        )
