"""User-facing query configuration.

:class:`Query` wraps a :class:`~sidus.tools.query._expr.Select` map with the
provenance the element-resolution machinery depends on, and accepts the loose
input shapes users write. :class:`QueryNormalizer` splits a flat keyword
configuration into its query part and everything else.

The map itself is the IR; nothing here evaluates it.
"""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, ClassVar, Literal, Self
from uuid import UUID, uuid4

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator
from pydantic_core.core_schema import ValidatorFunctionWrapHandler

from sidus.shared._constants import DCONST, AnnDataCONST, QueryCONST
from sidus.tools.query._expr import Column, Expr, Join, Select, ValueExpression, Where
from sidus.tools.query._types import LogicalOperator
from sidus.tools.query.backends._anndata import AnnDataEngine
from sidus.tools.query.backends._base import QueryEngine


class Query(BaseModel):
    """One immutable, normalized table query.

    Wraps a :class:`~sidus.tools.query._expr.Select` map. Two queries with
    equal maps compare equal but keep distinct ``source_token`` values, so the
    resolver can tell "the same config reused" from "two configs that happen to
    match".

    Examples:
        >>> Query(column="phenotype", where={"response": ["CR", "PR"]}).fields
        ('phenotype',)
        >>> Query("phenotype").map.where.is_noop()
        True
    """

    QUERY_KEYS: ClassVar[tuple[str, ...]] = (
        QueryCONST.MAP,
        *QueryCONST.CLAUSE_KEYS,
        *sorted(Select.CONFIG_KEYS - {DCONST.DTYPE}),
    )

    MIXED_INPUT_ERROR: ClassVar[str] = (
        "Query accepts either one positional configuration or keyword arguments, not both."
    )

    map: Select = Field(default_factory=Select)
    _engine: type[QueryEngine] = PrivateAttr(default=AnnDataEngine)
    _source_token: UUID = PrivateAttr(default_factory=uuid4)

    # Unhashable on purpose: ``__eq__`` ignores ``_source_token``, so two
    # equal-but-distinct sources would collide in a set or dict and the
    # resolver's whole point is telling those apart. Columns stay hashable,
    # which is what ``with_column`` keys its replacement map on.
    __hash__ = None

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    def __init__(self, config: Any = None, /, **kwargs: Any) -> None:
        """Build from one positional configuration or from keywords.

        Args:
            config: A whole configuration in any shape
                :meth:`~sidus.tools.query._expr.Select.parse` accepts, plus an
                existing :class:`Query`. Positional-only, and mutually
                exclusive with ``**kwargs``. The form exists because callers
                pass an existing query, map, predicate, or field name straight
                through -- ``Query(existing)``.
            **kwargs: Clause keys and column coordinates, as a flat mapping.

        Raises:
            TypeError: If both ``config`` and keywords are given. Merging them
                has no obvious meaning, and silently preferring one would
                discard the other.
        """
        if config is None:
            super().__init__(**kwargs)
            return
        if kwargs:
            raise TypeError(self.MIXED_INPUT_ERROR)
        #
        super().__init__(**self._build_map(config))
        if isinstance(config, Query):
            self._source_token = config.source_token

    @model_validator(mode="before")
    @classmethod
    def _build_map(cls, data: Any) -> Any:
        """Accept a map, another query, a loose config, or a bare predicate.

        Called by the constructor as well, so the positional and keyword forms
        cannot drift apart. Any clause may itself be given as a whole query --
        ``column=Query(field="gene")`` -- and narrowing those is the only part
        of the grammar the map cannot read for itself, the IR knowing nothing
        about this class.
        """
        if isinstance(data, Query):
            return {QueryCONST.MAP: data.map}
        if not isinstance(data, Mapping):
            return {QueryCONST.MAP: Select.parse(data)}
        #
        config = {
            key: value.map if isinstance(value, Query) else value
            for key, value in data.items()
        }
        return config if QueryCONST.MAP in config else {QueryCONST.MAP: Select.parse(config)}

    @model_validator(mode="wrap")
    @classmethod
    def _retain_source_token(cls, data: Any, handler: ValidatorFunctionWrapHandler) -> Self:
        """Carry provenance through revalidation of an existing query."""
        query_config: Self = handler(data)
        if isinstance(data, cls):
            # pylint: disable=protected-access
            query_config._source_token = data.source_token
        return query_config

    def __eq__(self, other: object) -> bool:
        """Compare maps, ignoring provenance.

        Two independently supplied configs are equal when they say the same
        thing, but remain distinct *sources*. Pydantic's generated ``__eq__``
        compares private attributes too, which would make every query unequal
        to every other.

        Returns:
            Whether the maps are equal, or ``NotImplemented`` for a non-query,
            so Python falls back to the other operand's comparison.
        """
        if not isinstance(other, Query):
            return NotImplemented
        return self.map == other.map

    def __len__(self) -> int:
        """Return the number of columns this query references."""
        return len(tuple(self.iter_query()))

    def __bool__(self) -> bool:
        """Whether this query constrains or projects anything.

        Each clause is tested on its own rather than chained through ``or``:
        a filter is a predicate, and predicates raise on truth-testing, so the
        chained form failed for every query that filters without projecting.
        """
        return bool(self.map.column) or self.map.where is not None or bool(self.map.groupby)

    @property
    def source_token(self) -> UUID:
        """The private identity of the user-supplied query source."""
        return self._source_token

    @property
    def fields(self) -> tuple[str, ...]:
        """Field names of the projected columns, in order."""
        return tuple(
            field
            for column in self.map.column
            for field in (getattr(column, QueryCONST.FIELD, None),)
            if field
        )

    def iter_query(self, attr: str | None = None) -> Iterator[Column]:
        """Yield every column this query references.

        Covers columns reached through predicates and grouping as well as the
        projection, so a table is judged against every field the query touches
        rather than only the ones it projects.

        Args:
            attr: When given, yield only columns carrying that attribute.

        Yields:
            Each referenced :class:`~sidus.tools.query._expr.Column`, in
            depth-first order. A column referenced twice is yielded twice.
        """
        yield from self.map.iter_clauses(attr=attr)

    def _replace_columns(
        self, node: Expr | tuple | Any, replacements: Mapping[Column, Column]
    ) -> Any:
        """Rebuild ``node`` with every column swapped for its replacement.

        Args:
            node: Any expression, tuple of them, or leaf value. Non-expression
                leaves are returned untouched, so this can walk a node's whole
                field set without knowing which fields hold children.
            replacements: The old-to-new column mapping. A column absent from it is
                kept as-is.

        Returns:
            The rebuilt node, or ``node`` itself when nothing beneath it changed.
        """
        if isinstance(node, Column):
            return replacements.get(node, node)
        if isinstance(node, tuple):
            return tuple(self._replace_columns(item, replacements) for item in node)
        if not isinstance(node, Expr):
            return node
        #
        updates = {}
        for name in type(node).model_fields:
            value = getattr(node, name, None)
            rebuilt = self._replace_columns(value, replacements)
            if rebuilt is not value:
                updates[name] = rebuilt
        return node.model_copy(update=updates) if updates else node

    def with_columns(self, columns: Iterable[Column] | None = None, **changes: Any) -> Self:
        """Return a copy with ``changes`` applied to columns.

        Used to bind an otherwise generic query to one resolved element, as in
        ``query.with_columns(table_name="sample_a_cells")``.

        Args:
            columns: The columns to rebind, defaulting to every column this
                query references. A subset is how one field is bound to a table
                while another stays on the element that holds it directly.
            **changes: Field values to set on each rebound column.

        Returns:
            A new query with the rebound columns; this one is unchanged. The
            copy keeps this query's ``source_token``, because binding a query
            to a resolved element is the same user-supplied source rather than
            a new one, and attachment is tracked by that token.
        """
        targets = self.map.iter_columns() if columns is None else columns
        replacements = {column: column.model_copy(update=changes) for column in targets}
        #
        out = Query(map=self._replace_columns(self.map, replacements))
        # pylint: disable-next=protected-access
        out._source_token = self._source_token
        return out

    def as_string(self) -> str:
        """Return a compact human-readable form, for error messages."""
        return ", ".join(
            str(column.model_dump(exclude_none=True, exclude={QueryCONST.KIND}))
            for column in self.iter_query()
            if column.field
        )

    def masks_from_query(
        self,
        table: AnnData,
        sampleid: str | None = None,
        where: str | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        **kwargs: Any,
    ) -> np.ndarray | pd.Series | ak.Array | None:
        """Builds axis-aligned masks from a where query.

        Args:
            table: The table to filter.
            sampleid: When the table carries a sample key and the query does not
                already constrain it, restrict to this sample.
            where: A single where name to filter on, passed with kwargs to
                build a Where predicate. This is a convenience for the common
                case of filtering.
            axis: The axis the resulting mask aligns to.
            **kwargs: Further clause keys -- ``where``, ``column``, ``groupby`` --
                set alongside ``where`` on the same query, not merged into it.

        Examples:
            Filtering a table whose ``obs["group"]`` reads ``["A", "B", "A", "B"]``
            gives a mask labeled by ``obs_names``::

                >>> mask = TablesFilter(table, where={"group": "A"}).masks_from_query()
                >>> mask
                array([ True, False,  True, False])
        """
        _engine = self._engine(table, axis=axis)
        query_kwargs = dict(kwargs)
        if query_kwargs or where is not None:
            query_kwargs.update(name=where)
        #
        new = Where(query_kwargs) if query_kwargs else None
        updates = Join.safe_join(LogicalOperator.AND, (self.map.where, new))
        out_query = self.map.model_copy(update={"where": updates})
        #
        input_query = _engine.on_sampleid(out_query, sampleid)
        return _engine.select_masks(input_query)

    def data_from_query(
        self,
        table: AnnData,
        column: str | None = None,
        mask: np.ndarray | pd.Series | ak.Array | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        **kwargs,
    ) -> np.ndarray | pd.Series | ak.Array | None:
        """Selects data from a table for a column query.

        Args:
            table: The table to select from.
            column: The column query, in any shape :data:`QueryInput` allows.
            mask: A mask aligned to ``axis`` restricting the selection.
            axis: The axis being selected along.
            **kwargs: Additional keys for the added column query.

        Returns:
            The projected values. One projection returns whatever it read -- a
            pandas extension array for metadata, an array for a matrix column,
            an ``ak.Array`` for a ragged field. Several return a
            ``(n_entities, n_fields)`` frame, so they sit side by side rather
            than stacking. With nothing projected this falls back to the
            primary matrix, which is what a caller asking only for a layer
            expects.
        """
        if column is not None or kwargs:
            column_query = ValueExpression.from_entry(column, **kwargs)
            out_select = self.map.model_copy(
                update={"column": (column_query, *self.map.column)}
            )
        else:
            out_select = self.map
        _engine = self._engine(table, axis=axis)
        return _engine.select_data(out_select, mask=mask)

    def execute(
        self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> np.ndarray | pd.Series | ak.Array | None:
        """Executes the query on the given table.

        Args:
            table: The table to execute the query on.
            axis: The axis to execute the query on.

        Returns:
            The result of the query.
        """
        return self._engine(table, axis=axis).execute(self.map, table)


class QueryNormalizer(BaseModel):
    """Splits a flat configuration into its query and its other settings.

    Element requests carry query keys and element-addressing keys in one flat
    mapping. This separates them without losing either, so ``base_config`` can
    be merged across precedence levels while the query stays intact.

    Examples:
        >>> QueryNormalizer(column="phenotype", table="cells").base_config
        {'table': 'cells'}
        >>> QueryNormalizer(column="phenotype", table="cells").query.fields
        ('phenotype',)
    """

    OUTER_TYPE_ERROR: ClassVar[str] = (
        "'base_config' must be None or a mapping of configuration keys; got %s."
    )

    query: Query = Field(default_factory=Query)
    base_config: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _split_config(cls, data: Any) -> Any:
        """Partition query keys from the surrounding configuration.

        Raises:
            TypeError: If a ``base_config`` key is present but is not a
                mapping, which would otherwise be flattened into nonsense.
        """
        if isinstance(data, QueryNormalizer) or not isinstance(data, Mapping):
            return data
        #
        config = dict(data)
        nested = config.pop(QueryCONST.BASE_CONFIG, None) or {}
        if not isinstance(nested, Mapping):
            raise TypeError(cls.OUTER_TYPE_ERROR % type(nested).__name__)
        config.update(nested)
        #
        if QueryCONST.QUERY in config:
            return {
                QueryCONST.QUERY: config.pop(QueryCONST.QUERY),
                QueryCONST.BASE_CONFIG: config,
            }
        #
        query_config = {
            key: config.pop(key) for key in list(config) if key in Query.QUERY_KEYS
        }
        return {QueryCONST.QUERY: Query(**query_config), QueryCONST.BASE_CONFIG: config}
