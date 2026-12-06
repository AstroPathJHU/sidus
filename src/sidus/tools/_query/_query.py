"""User-facing query configuration.

:class:`~.Query` wraps a :class:`~.Select` root with the provenance the
element-resolution machinery depends on, and accepts the loose input shapes
users write. :class:`~.QueryNormalizer` splits a flat keyword configuration
into its query part and everything else.

The root itself is the IR; nothing here evaluates it.
"""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, ClassVar, Literal, Self
from uuid import UUID, uuid4

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    RootModel,
    model_serializer,
    model_validator,
)

from sidus.shared._constants import DCONST, AnnDataCONST, QueryCONST
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    Join,
    Logical,
    Projection,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools._query._parser import _ParseQueryInput
from sidus.tools._query._types import _SelectClauseT
from sidus.tools._query._utils import walk_filtered
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._base import QueryEngine


class Query(RootModel[Select]):
    """One immutable, normalized table query.

    Wraps a :class:`~.Select` root. Two queries with equal roots compare equal but
    keep distinct ``source_token`` values, so the resolver can tell
    "the same config reused" from "two configs that happen to match".

    Examples:
        >>> Query(column="phenotype", where={"response": ["CR", "PR"]}).fields
        ('phenotype',)
    """

    QUERY_KEYS: ClassVar[tuple[str, ...]] = (
        QueryCONST.MAP,
        *QueryCONST.CLAUSE_KEYS,
        QueryCONST.HOW,
        *sorted(_ParseQueryInput.CONFIG_KEYS - {DCONST.DTYPE, DCONST.LAYER_NAME}),
    )

    DATA_CLAUSES: ClassVar[tuple[_SelectClauseT, ...]] = (
        _SelectClauseT.COLUMN,
        _SelectClauseT.WHERE,
        _SelectClauseT.GROUPBY,
    )
    """The clauses :meth:`~.Query.walk_query` covers by default; the join is excluded."""

    MIXED_INPUT_ERROR: ClassVar[str] = (
        "Query accepts either one positional configuration or keyword arguments, not both."
    )

    _engine: type[QueryEngine] = PrivateAttr(default=AnnDataEngine)
    _source_token: UUID = PrivateAttr(default_factory=uuid4)

    # Unhashable on purpose: ``__eq__`` ignores ``_source_token``, so two
    # equal-but-distinct sources would collide in a set or dict and the
    # resolver's whole point is telling those apart. Columns stay hashable,
    # which is what ``with_column`` keys its replacement root on.
    __hash__ = None

    model_config = ConfigDict(frozen=True)

    @property
    def map(self) -> Select:
        """Return the underlying select root."""
        return self.root

    @property
    def join(self) -> Join | None:
        """The relational join clause, or ``None`` for a plan that reads one relation."""
        return self.root.join

    @model_validator(mode="before")
    @classmethod
    def _build_root(cls, data: Any) -> Any:
        """Accept a root, another query, a loose config, or a bare predicate.

        Any clause may itself be given as a whole query, ``column=Query(field="gene")``,
        and narrowing those is the only part of the grammar the root cannot read for
        itself, the IR knowing nothing about this class.
        """
        if isinstance(data, Query):
            return data.root
        if isinstance(data, Select):
            return data
        if not isinstance(data, Mapping):
            return _ParseQueryInput.parse_inputs(column_fields=data)
        #
        config = {
            key: value.root if isinstance(value, Query) else value
            for key, value in data.items()
        }
        #
        root = config.pop("root", None)
        if root is not None:
            if config:
                raise TypeError(cls.MIXED_INPUT_ERROR)
            return root
        select, column, where, groupby, join, how = (
            config.pop(QueryCONST.SELECT, None),
            config.pop(_SelectClauseT.COLUMN, None),
            config.pop(_SelectClauseT.WHERE, None),
            config.pop(_SelectClauseT.GROUPBY, None),
            config.pop(_SelectClauseT.JOIN, None),
            config.pop(QueryCONST.HOW, None),
        )
        select_update = _ParseQueryInput.parse_inputs(
            column=column,
            where=where,
            groupby=groupby,
            column_fields=config,
            join=join,
            how=how,
        )
        if select is None:
            return select_update
        return _ParseQueryInput.merge(select, select_update)

    @model_validator(mode="wrap")
    @classmethod
    def _retain_source_token(cls, data: Any, handler: ModelWrapValidatorHandler) -> Self:
        """Carry provenance through revalidation of an existing query."""
        query_config: Self = handler(data)
        if isinstance(data, cls):
            query_config._source_token = data.source_token  # pylint: disable=protected-access
        return query_config

    @model_serializer()
    def serialize_model(self) -> dict[str, Any]:
        """Serialize and return with the root node intact.

        Dumps the root under a ``"root"`` key, so the result round-trips
        through validation.
        """
        return {"root": self.root.model_dump()}

    def __eq__(self, other: object) -> bool:
        """Compare roots, ignoring provenance.

        Two independently supplied configs are equal when they say the same
        thing, but remain distinct *sources*. Pydantic's generated ``__eq__``
        compares private attributes too (see ``_source_token``).

        Returns:
            Whether the roots are equal, or ``NotImplemented`` for a non-query,
            so Python falls back to the other operand's comparison.
        """
        if not isinstance(other, Query):
            return NotImplemented
        return self.root == other.root

    def __len__(self) -> int:
        """Return the number of columns this query references."""
        return len(tuple(self.walk_query(expr_type=Column)))

    def __bool__(self) -> bool:
        """Whether this query constrains or projects anything.

        Each clause is tested on its own rather than chained through ``or``: a filter is a
        predicate, and predicates raise on truth-testing. A relational join counts because
        a policy-only join must reach the resolver to be rejected there rather than vanish.
        """
        return (
            bool(self.root.column)
            or self.root.where is not None
            or self.root.groupby is not None
            or self.root.join is not None
        )

    @property
    def source_token(self) -> UUID:
        """The private identity of the user-supplied query source."""
        return self._source_token

    @property
    def labels(self) -> tuple[str, ...]:
        """Output label of the projected columns, in order.

        The column-clause case of :meth:`~.Query.get_labels`. Projections
        naming nothing -- a whole layer -- are omitted.

        Examples:
            >>> Query(column=["a", "b"]).labels
            ('a', 'b')
            >>> Query(column=Alias(expression=Column(field="a"), label="x")).labels
            ('x',)
        """
        return self.get_labels(_SelectClauseT.COLUMN)

    @classmethod
    def _clause_labels(cls, expr: Expr | None) -> Iterator[str]:
        """Yield the output label of each expression under ``expr``, in order.

        A logical node flattens into its operands and a grouping into its keys; a where
        or a reduction defers to the column it wraps.
        """
        if expr is None:
            return
        if isinstance(expr, Logical):
            for operand in expr.operands:
                yield from cls._clause_labels(operand)
        elif isinstance(expr, GroupBy):
            for key in expr.keys:
                yield from cls._clause_labels(key)
        elif isinstance(expr, Alias):
            yield expr.label
        elif isinstance(expr, (Where, Agg)):
            yield from cls._clause_labels(expr.column)
        elif (label := getattr(expr, QueryCONST.FIELD, None)) is not None:
            yield label

    def get_labels(
        self, clause_type: _SelectClauseT | str = _SelectClauseT.COLUMN
    ) -> tuple[str, ...]:
        """Output label of each expression in one clause, in order.

        An :class:`~.Alias` projects under its ``label``; a reduction or a
        comparison contributes the field of the column beneath it, so a bare
        aggregation or a where-predicate still surfaces something to display.
        An expression naming nothing -- a whole-layer read -- is omitted. A
        where clause is flattened across its logical nodes, in declaration order,
        and the right side of a comparison never contributes, since that is
        what is compared against, not what is named.

        Args:
            clause_type: Which :class:`~.Select` clause to read -- ``"column"``,
                ``"where"``, or ``"groupby"``.

        Returns:
            The output label of each expression in the clause, in order.

        Examples:
            >>> Query(column="a", where={"b": 1}).get_labels("where")
            ('b',)
            >>> Query(column=Alias(expression=Column(field="a"), label="x")).get_labels()
            ('x',)
        """
        clause_type = _SelectClauseT(clause_type)
        clause = getattr(self.root, clause_type, None)
        entries = clause if isinstance(clause, tuple) else (clause,)
        return tuple(label for entry in entries for label in self._clause_labels(entry))

    @property
    def fields(self) -> tuple[str, ...]:
        """The input field name of every column referenced in the column clause.

        Aliased and reduced projections contribute their inner columns, so an
        alias or a reduction still surfaces the field it reads. See
        :attr:`~.Query.labels` for the output names instead.

        Examples:
            >>> Query(column=["a", "b"]).fields
            ('a', 'b')
            >>> Query(column=Alias(expression=Column(field="a"), label="x")).fields
            ('a',)
        """
        return tuple(c.field for c in self.walk_query(_SelectClauseT.COLUMN, expr_type=Column))

    def walk_query(
        self,
        clause_type: _SelectClauseT | str | None = None,
        expr_type: type | None = None,
        attr: str | None = None,
    ) -> Iterator[Column | Alias | Agg | Where | Logical]:
        """Yield expressions this query references.

        With no ``clause_type`` the data clauses -- projection, filter, grouping -- are
        walked, which is what a table is judged against; the relational ``join`` is walked
        only when named, because its key Columns are alignment metadata rather than columns
        the query reads. Filtering applies within the walk, so a column nested inside an
        :class:`~.Alias` or :class:`~.Agg` is yielded too.

        Args:
            clause_type: The type of clause to filter by, or None to yield
                all data clauses (column, where, groupby).
            expr_type: The type of expression to filter by, or None to yield
                all expressions.
            attr: When given, yield only elements carrying that attribute.

        Yields:
            Each referenced clause or expression, in depth-first order.
        """
        clauses = self.DATA_CLAUSES if clause_type is None else (_SelectClauseT(clause_type),)
        for name in clauses:
            clause = getattr(self.root, name, None)
            if clause is None:
                continue
            entries = clause if isinstance(clause, tuple) else (clause,)
            for entry in entries:
                yield from walk_filtered(entry, expr_type=expr_type, attr=attr)

    def _replace_columns(
        self, node: Expr | tuple | Any, replacements: Mapping[Column, Column]
    ) -> Any:
        """Rebuild the input ``node`` with columns swapped for their replacements.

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

        Examples:
            >>> out = Query(column="a").with_columns(table_name="t")
            >>> out.fields
            ('a',)
            >>> out.map.column[0].table_name
            't'
        """
        targets = self.walk_query(expr_type=Column) if columns is None else columns
        replacements = {column: column.model_copy(update=changes) for column in targets}
        #
        out = Query(self._replace_columns(self.root, replacements))
        # pylint: disable-next=protected-access
        out._source_token = self._source_token
        return out

    def with_join(self, join: Join | None) -> Self:
        """Return a copy carrying ``join`` as its relational clause.

        Used by the resolver to bind the synthesized or validated key mapping onto a query.

        Args:
            join: The join to carry, or ``None`` to drop the relation.

        Returns:
            A new query with the join set; this one is unchanged. The copy keeps this query's
            ``source_token`` -- binding a relation to a resolved element is the same
            user-supplied source rather than a new one.

        Examples:
            >>> out = Query(column="a").with_join(Join(how="left"))
            >>> out.join.how
            <JoinType.LEFT: 'left'>
        """
        out = Query(self.root.model_copy(update={"join": join}))
        # pylint: disable-next=protected-access
        out._source_token = self._source_token
        return out

    def as_string(self) -> str:
        """Return a compact human-readable form, for error messages.

        Examples:
            >>> Query(column="phenotype").as_string()
            "{'field': 'phenotype'}"
        """
        return ", ".join(
            str(column.model_dump(exclude_none=True, exclude={QueryCONST.KIND}))
            for column in self.walk_query(expr_type=Column)
            if column.field
        )

    def masks_from_query(
        self,
        table: AnnData,
        sampleid: str | None = None,
        where: str | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        *,
        layer_name: str | None = None,
        **kwargs,
    ) -> np.ndarray | pd.Series | ak.Array | None:
        """Builds axis-aligned masks from a where query.

        Args:
            table: The table to filter.
            sampleid: When the table carries a sample key and the query does not
                already constrain it, restrict to this sample.
            where: A single field name to filter on, folded with ``**kwargs``
                into one added :class:`~.Where` that is AND-joined onto this
                query's existing filter. A convenience for the common case of
                filtering by one field without building a predicate by hand.
            axis: The axis the resulting mask aligns to.
            layer_name: The layer every column naming none reads from.
            **kwargs: Further fields for the added predicate -- ``value``,
                ``operator``, an ``agg`` reduction, or column field inputs
                such as ``table_key`` locating ``where`` in the table.

        Returns:
            The boolean mask aligned to ``axis`` -- a NumPy array, a pandas
            ``Series``, or an ``ak.Array`` for a ragged predicate -- or
            ``None`` when the query has no filter.
        """
        _engine = self._engine(table, axis=axis)
        query_kwargs = dict(kwargs)
        if query_kwargs or where is not None:
            query_kwargs.update(name=where)
        #
        updates = Logical.safe_join(
            (
                self.root.where,
                Where.model_validate(query_kwargs) if query_kwargs else None,
            )
        )
        #
        plan = self._on_layer(self.root.model_copy(update={"where": updates}), layer_name)
        return _engine.select_masks(_engine.on_sampleid(plan, sampleid))

    def _with_column(self, column: str | Projection | None = None, **kwargs: Any) -> Select:
        """Return the plan with a call-time ``column`` projected ahead of its own projections.

        The plan is rebuilt, so its shape is checked again: beside a grouping the column
        must be a key or a reduction.
        """
        if column is not None or kwargs:
            column_query = ValueExpression.as_projection(column, **kwargs)
            return Select.model_validate(
                {
                    **dict(self.root),
                    "column": (column_query, *self.root.column),
                }
            )
        return self.root

    @staticmethod
    def _on_layer(plan: Select, layer_name: str | None) -> Select:
        """Return ``plan`` with every column that names no layer reading ``layer_name``."""
        if layer_name is None:
            return plan
        #
        query = Query(plan)
        unbound = [
            column
            for column in query.walk_query(expr_type=Column)
            if column.layer_name is None
        ]
        return query.with_columns(unbound, layer_name=layer_name).root

    def data_from_query(
        self,
        table: AnnData,
        sampleid: str | None = None,
        column: str | Projection | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        *,
        layer_name: str | None = None,
        **kwargs,
    ) -> np.ndarray | pd.Series | pd.DataFrame | ak.Array | None:
        """Selects data from a table for a column query.

        Args:
            table: The table to select from.
            sampleid: When the table carries a sample key and the query does not
                already constrain it, restrict to this sample.
            column: The column to project, as a field name or a built
                projection -- a :class:`~.Column`, an :class:`~.Agg`, or an
                :class:`~.Alias`.
            axis: The axis being selected along.
            layer_name: The layer every column naming none reads from.
            **kwargs: Additional keys for the added column query.

        Returns:
            The projected values. One projection returns whatever it read -- a
            pandas extension array for metadata, an array for a matrix column,
            an ``ak.Array`` for a ragged field. Several return a
            ``(n_entities, n_fields)`` frame, so they sit side by side rather
            than stacking. With nothing projected and no grouping this falls back
            to ``layer_name``, or to the primary matrix when no layer is given.
        """
        out_select = self._with_column(column, **kwargs)
        if not out_select.column and out_select.groupby is None and layer_name is not None:
            out_select = self._with_column(layer_name=layer_name)
        out_select = self._on_layer(out_select, layer_name)
        _engine = self._engine(table, axis=axis)
        return _engine.select_data(_engine.on_sampleid(out_select, sampleid))

    def table_from_query(
        self,
        table: AnnData,
        sampleid: str | None = None,
        column: str | Projection | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        *,
        layer_name: str | None = None,
        **kwargs: Any,
    ) -> AnnData:
        """Selects a copy of the table subset by this query.

        Args:
            table: The table to subset.
            sampleid: When the table carries a sample key and the query does not
                already constrain it, restrict to this sample.
            column: The column to project, as a field name or a built
                projection -- a :class:`~.Column`, an :class:`~.Agg`, or an
                :class:`~.Alias`.
            axis: The axis the filter selects rows along.
            layer_name: The layer every column naming none reads from.
            **kwargs: Additional keys for the added column query.

        Returns:
            A copy of ``table`` holding the rows the filter keeps on ``axis``, narrowed
            to the projected fields; see :meth:`~.AnnDataEngine.select_table`.
        """
        out_select = self._on_layer(self._with_column(column, **kwargs), layer_name)
        _engine = self._engine(table, axis=axis)
        return _engine.select_table(_engine.on_sampleid(out_select, sampleid))

    def execute(
        self, table: AnnData, axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> np.ndarray | pd.Series | pd.DataFrame | ak.Array | None:
        """Runs the query against a table.

        Compiles ``root`` against a fresh engine built for ``table`` on
        ``axis``, then runs the compiled plan against ``table``.

        Args:
            table: The table to execute the query on.
            axis: The axis to execute the query on.

        Returns:
            Whatever the plan produces -- a boolean mask, a values frame, or
            a scalar -- depending on the root's clauses.
        """
        return self._engine(table, axis=axis).execute(self.root, table)


class QueryNormalizer(BaseModel):
    """Splits a flat configuration into its query and its other settings.

    Element requests carry query keys and element-addressing keys in one flat
    mapping. This separates them without losing either, so ``base_config`` can
    be merged across precedence levels while the query stays intact.
    """

    OUTER_TYPE_ERROR: ClassVar[str] = (
        "'base_config' must be None or a mapping of configuration keys; got %s."
    )

    MIXED_QUERY_ERROR: ClassVar[str] = (
        "'query' cannot be combined with the query keys %s; give the whole query once, "
        "either as 'query' or as clause keywords."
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
                mapping, which would otherwise be flattened into nonsense, or if
                ``query`` is combined with any key in :attr:`~.Query.QUERY_KEYS`.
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
            query_value = config.pop(QueryCONST.QUERY)
            overlap = sorted(key for key in config if key in Query.QUERY_KEYS)
            if overlap:
                raise TypeError(cls.MIXED_QUERY_ERROR % overlap)
            return {
                QueryCONST.QUERY: query_value,
                QueryCONST.BASE_CONFIG: config,
            }
        #
        query_config = {
            key: config.pop(key) for key in list(config) if key in Query.QUERY_KEYS
        }
        return {QueryCONST.QUERY: Query(query_config), QueryCONST.BASE_CONFIG: config}
