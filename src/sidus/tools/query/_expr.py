"""Backend-neutral expression IR (Intermediate Representation) for the query module.

This module defines the query expression tree only. It knows nothing about how
an expression is evaluated -- that is a backend's job (see
:mod:`sidus.tools.query.backends`). Keeping it free of storage dependencies is
what allows a second backend, such as a SQL compiler, to consume the same tree.

Nodes carry a ``kind`` discriminator so a tree round-trips through
``model_dump()`` / ``model_validate()`` with its concrete node types
intact (a plan has to be serializable to be handed to a database).

The raw grammar users write, a string, a mapping, or a list of those,
is normalized here by :meth:`Select.parse_where`, :meth:`Select.parse_columns`
and :meth:`Select.parse_groupby`. They build ``Select`` fields, so the
clause is *which method called*. The shape of the input is decided once,
in :func:`_walk`; what an input becomes is the clause's decision (see
:class:`~._Filter` or :class:`~._Projection`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from numbers import Number
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    Self,
    TypeVar,
)

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sidus.logging.exceptions._base_exceptions import OperationInputError, SidusTypeError
from sidus.shared._constants import QueryCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.utils._utils import _is_seq

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from sidus.tools.query._compiler import Compiler

T = TypeVar("T")


class Entry(NamedTuple):
    """One ``field -> config`` pair with the keys shared.

    The two possible namings of a column, the key or a ``field`` inside the
    config, are kept apart until :meth:`~.Column._accept_entry` has compared
    them. A mapping cannot hold both at once, so merging first is what would
    let one silently overwrite the other.
    """

    field: str | None = None
    config: Mapping[str, Any] = {}
    context: Mapping[str, Any] = {}


class Expr(BaseModel):
    """Base class for query expressions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @classmethod
    def config_keys(cls) -> frozenset[str]:
        """Keys that configure this node, excluding the ``kind`` discriminator."""
        return frozenset(cls.model_fields) - {QueryCONST.KIND}

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this expression using the given compiler.

        Raises:
            NotImplementedError: Always. Every concrete node overrides this to
                dispatch to the compiler method for its type.
        """
        raise NotImplementedError

    def alias(self, name: str) -> Alias:
        """Return this expression bound to an output ``name``."""
        return Alias(expression=self, name=name)

    def walk(self) -> Iterator[Expr]:
        """Yield this expression and every sub-expression, depth-first.

        Yields:
            This expression first, then each descendant.
        """
        yield self
        for name in type(self).model_fields:
            value = getattr(self, name, None)
            children = value if isinstance(value, tuple) else (value,)
            for child in children:
                if isinstance(child, Expr):
                    yield from child.walk()

    def iter_columns(self) -> Iterator[Column]:
        """Yield every column this expression references, depth-first.

        Yields:
            Each :class:`~.Column` in the tree, in depth-first order. A column
            referenced twice is yielded twice.
        """
        return (node for node in self.walk() if isinstance(node, Column))


class ValueExpression(Expr):  # pylint: disable=abstract-method
    """An expression that evaluates to a value, so it may be projected.

    The mirror of :class:`~.PredicateExpression`: these two bases state
    what each node does (e.g., :class:`~.Agg`, which inherits both,
    has a value to select and a mask to filter on).

    Being the base of everything projectable, the constructors below decide
    which member a configuration describes.
    """

    @classmethod
    def from_column(
        cls, column: Column, reduction: str | AggregateOperator | Agg | None = None
    ) -> ValueExpression:
        """Return ``column``, reduced by ``reduction`` when one is given.

        An already-built :class:`~.Agg` passes through; callers holding the
        reduction do not have to take it apart to supply it.
        """
        if isinstance(reduction, Agg):
            return reduction
        if reduction is None:
            return column
        return Agg(column=column, operator=AggregateOperator(reduction))

    @classmethod
    def from_entry(cls, entry: Entry) -> ValueExpression:
        """Build the projection one raw ``field -> config`` entry describes."""
        return cls.from_column(
            Column.model_validate(entry), {**entry.context, **entry.config}.get(QueryCONST.AGG)
        )


class Alias(ValueExpression):
    """An expression bound to an output name."""

    expression: Expression
    name: str
    kind: Literal["alias"] = QueryCONST.ALIAS

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this alias using the given compiler."""
        return compiler.compile_alias(self)


class Column(ValueExpression):
    """A reference to a column of data.

    The fields describe *where* the data lives in the abstract; resolving that
    description against a concrete store is a backend concern.
    """

    FIELD_CONFLICT: ClassVar[str] = (
        "Query for '%s' received both a named '%s' and an alias with different "
        "values: '%s' and '%s'."
    )
    MISSING_KEY_MSG: ClassVar[str] = (
        "Malformed lookup for: field: '%s', var_column: '%s', layer_name: '%s', "
        "table_key: '%s'. Setting all 'None' is only valid as a reference to the "
        "raw data representation, which should be specified as a 'layers' table_key."
    )

    field: str | None = None
    var_column: str | None = None
    layer_name: str | None = None
    table_key: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    namespace: str | None = None

    kind: Literal["column"] = QueryCONST.COLUMN
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _accept_entry(cls, data: Any) -> Any:
        """Accept a parsed :class:`Entry` beside an ordinary field mapping.

        This is the single seam every raw ``field -> config`` entry passes
        through, whether it becomes a projection or the left side of a
        comparison. Keeping the check here rather than in each caller is what
        stops one position from validating a contradictory ``field`` while the
        other silently discards it.

        Raises:
            ValueError: If the entry's config carries a ``field`` key that
                disagrees with the entry's own field name.
        """
        if not isinstance(data, Entry):
            return data
        #
        merged = {**data.context, **data.config}
        field = data.field
        named = merged.pop(QueryCONST.FIELD, None)
        if named is not None and named != field:
            raise ValueError(cls.FIELD_CONFLICT % (field, QueryCONST.FIELD, field, named))
        #
        keys = cls.config_keys()
        return {key: value for key, value in merged.items() if key in keys} | {
            QueryCONST.FIELD: field
        }

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this column expression using the given compiler."""
        return compiler.compile_column(self)

    @property
    def column_key(self) -> str | None:
        """Return the key that uniquely identifies this column in a store.

        The representation of a column key is not backend-specific, i.e. the
        semantic representation that resolves the column target should be the
        same across different backends. The 'VAR', 'OBS', 'LAYERS' and 'X' data
        labeling must have consistent meaning across backends, so that a column
        query always represents the same underlying data, regardless of the
        backend used to resolve it.
        """
        if self.var_column is not None and (
            self.table_key is None or AnnDataCONST.VAR in self.table_key
        ):
            return self.var_column
        #
        if self.field is None and (
            self.table_key is None
            or all(v not in self.table_key for v in (AnnDataCONST.VAR, AnnDataCONST.OBS))
        ):
            if self.table_key is None or AnnDataCONST.LAYERS in self.table_key:
                return None if self.layer_name == AnnDataCONST.X else self.layer_name
            if self.layer_name is not None:
                return self.layer_name
        #
        if self.field is not None:
            return self.field
        #
        raise ValueError(
            self.MISSING_KEY_MSG
            % (self.field, self.var_column, self.layer_name, self.table_key)
        )


class PredicateExpression(Expr):  # pylint: disable=abstract-method
    """An expression that evaluates to a boolean mask.

    An intermediate base -- concrete predicates below supply ``compile``.
    """

    INVALID_BOOL: ClassVar[str] = "Use &, |, and ~ with predicates."

    def __and__(self, other: PredicateExpression) -> Join:
        """Return an AND of this predicate and ``other``."""
        return Join(operator=LogicalOperator.AND, operands=(self, other))

    def __or__(self, other: PredicateExpression) -> Join:
        """Return an OR of this predicate and ``other``."""
        return Join(operator=LogicalOperator.OR, operands=(self, other))

    def __invert__(self) -> Join:
        """Return the negation of this predicate."""
        return Join(operator=LogicalOperator.NOT, operands=(self,))

    def __bool__(self) -> bool:
        """Reject truth-testing, which would silently discard the predicate.

        A predicate describes a comparison to run later, so ``and``/``or``/
        ``not`` cannot evaluate it -- Python would coerce it to a plain
        ``True`` and drop the operand.

        Raises:
            TypeError: Always, directing the caller to ``&``, ``|`` and ``~``.
        """
        raise TypeError(self.INVALID_BOOL)


class ColumnClause(Expr):  # pylint: disable=abstract-method
    """A clause that applies to a single column.

    An intermediate base -- concrete clauses below supply ``compile``.
    """

    # Widened from ``Column`` so a reduced value can be compared to a literal:
    # ``mean(X) > 5`` is a comparison whose left side is an aggregation, and
    # reducing after comparing would answer a different question.
    column: Projection | None = None
    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)


class Where(ColumnClause, PredicateExpression):
    """A comparison between a column and a literal value.

    The left side is a value-producing expression, a column, an aggregation
    of one, or an alias. The right side is always a literal. Column-to-column
    comparisons remain an additive change: a :class:`~.Join` node can join
    :data:`~.Predicate` later without altering this class.
    """

    NUMERICAL_OPS: ClassVar[set[Operator]] = {
        Operator.GT,
        Operator.LT,
        Operator.GE,
        Operator.LE,
        Operator.BITWISE_AND,
        Operator.BITWISE_OR,
    }

    value: Any = None
    operator: Operator = Operator.EQ
    kind: Literal["where"] = QueryCONST.WHERE

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this comparison using the given compiler."""
        return compiler.compile_where(self)

    def is_noop(self) -> bool:
        """Return whether this predicate leaves the query unconstrained.

        ``None`` and the ``"*"`` wildcard both mean "do not filter on this".
        The string check is load-bearing: an array-valued operand compares
        elementwise, and the result of that has no truth value.

        Returns:
            ``True`` if the effective value is ``None`` or the wildcard.
        """
        return self.value is None or (
            isinstance(self.value, str) and self.value == QueryCONST.ANY
        )

    @classmethod
    def _resolve_operator(
        cls, operator: str | Operator | None, value: Any
    ) -> tuple[Operator, Any]:
        """Coerces the operator/value pair when not explicitly given.

        A bare sequence implies ``in``; ``in`` with a scalar wraps it; ``eq``
        with a one-item sequence unwraps it.
        """
        if operator is None and _is_seq(value):
            return Operator.IN, value
        #
        operator = Operator.EQ if operator is None else Operator(operator)
        is_noop = value is None or (isinstance(value, str) and value == QueryCONST.ANY)
        if operator in (Operator.IN, Operator.NOT_IN) and not is_noop and not _is_seq(value):
            return operator, [value]
        if operator in (Operator.EQ, Operator.NE) and _is_seq(value) and len(value) == 1:
            return operator, value[0]
        return operator, value

    @model_validator(mode="before")
    @classmethod
    def _normalize_where(cls, data: Any) -> Any:
        """Canonicalize the operator and value before field validation."""
        if not isinstance(data, Mapping):
            return data
        #
        out = dict(data)
        operator, value = cls._resolve_operator(
            out.get(QueryCONST.OPERATOR), out.get(QueryCONST.VALUE)
        )
        out.update(value=value, operator=operator)
        return out

    @staticmethod
    def _is_between_invalid(operator: Operator, value: Sequence[Number]) -> bool:
        """Return whether the value is invalid for a BETWEEN operator."""
        return operator == Operator.BETWEEN and (
            not _is_seq(value)
            or len(value) != QueryCONST.N_BETWEEN
            or not all(isinstance(v, Number) for v in value)
        )

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """Validate the value against the operator's arity and type.

        Raises:
            OperationInputError: If the value does not fit the operator -- a
                sequence for ``eq``/``ne``, a non-number for a numerical
                operator, or anything but a two-number sequence for ``between``.
        """
        if self.is_noop():
            return self
        #
        if (
            (self.operator in (Operator.EQ, Operator.NE) and _is_seq(self.value))
            or (self.operator in Where.NUMERICAL_OPS and not isinstance(self.value, Number))
            or (self._is_between_invalid(self.operator, self.value))
        ):
            raise OperationInputError(self.operator, self.value)
        #
        return self


class Agg(ValueExpression, PredicateExpression):
    """A reduction over an expression.

    ``ANY``/``ALL`` over a ragged predicate are the explicit ragged-to-flat
    boundary -- they are predicates themselves, which is why this inherits
    :class:`PredicateExpression`. ``MEAN`` over a column reduces to a scalar,
    which is why it also inherits :class:`ValueExpression`. A backend decides
    which of those a given operand produces.
    """

    column: Expression | None = None
    operator: AggregateOperator
    kind: Literal["agg"] = QueryCONST.AGG

    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this aggregation using the given compiler."""
        return compiler.compile_agg(self)


class Join(PredicateExpression):
    """A boolean combination of predicates."""

    MIN_OR: ClassVar[int] = 2
    NOT_ERROR: ClassVar[str] = "'not' requires exactly one operand"
    MIN_ERROR: ClassVar[str] = "'%s' requires at least two operands"

    operands: tuple[Predicate, ...]
    operator: LogicalOperator = LogicalOperator.AND
    kind: Literal["join"] = QueryCONST.JOIN

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this boolean expression using the given compiler."""
        return compiler.compile_join(self)

    @field_validator(QueryCONST.OPERATOR, mode="before")
    @classmethod
    def _normalize_join(cls, operator: Any) -> LogicalOperator:
        """Normalize the logical join operator."""
        return LogicalOperator.AND if operator is None else LogicalOperator(operator)

    @model_validator(mode="after")
    def _validate_operands(self) -> Self:
        """Reject arities the logical operator cannot express.

        Raises:
            ValueError: If ``not`` was given other than one operand, or ``and``
                or ``or`` fewer than two.
        """
        if self.operator == LogicalOperator.NOT and len(self.operands) != 1:
            raise ValueError(self.NOT_ERROR)

        if (
            self.operator in {LogicalOperator.AND, LogicalOperator.OR}
            and len(self.operands) < self.MIN_OR
        ):
            msg = self.MIN_ERROR % self.operator
            raise ValueError(msg)

        return self


INPUT_TYPE_ERROR = (
    "Query expression",
    "a string, mapping, or list/tuple of strings or mappings",
)
NODE_INPUT_ERROR = "A %s expression cannot be used as a %s."


class _Filter:
    """Predicate clauses are entries that compare, mappings AND, lists alternatives OR."""

    EMPTY: ClassVar[Any] = None
    _CLAUSE_TYPE: ClassVar[str] = "filter"

    @classmethod
    def build(
        cls,
        field: str | None = None,
        config: Mapping[str, Any] = MappingProxyType({}),
        context: Mapping[str, Any] = MappingProxyType({}),
    ) -> Where:
        """Build one comparison."""
        return where(Entry(field, (config or {}), (context or {})))

    @classmethod
    def accept(cls, node: Expr) -> Predicate:
        """Place a built node, reading a bare column as an unconstrained filter."""
        if isinstance(node, Column):
            return Where(column=node, value=None)
        if not isinstance(node, PredicateExpression):
            raise TypeError(NODE_INPUT_ERROR % (node.kind, cls._CLAUSE_TYPE))
        return node

    @classmethod
    def entry(cls, field: str, value: Any, context: Mapping[str, Any]) -> Predicate:
        """Expand one entry, whose value may configure, compare, or already be built."""
        if isinstance(value, PredicateExpression):
            return value
        if isinstance(value, Expr):
            raise TypeError(NODE_INPUT_ERROR % (value.kind, cls._CLAUSE_TYPE))
        config = value if isinstance(value, Mapping) else {QueryCONST.VALUE: value}
        return cls.build(field, config, context)

    @classmethod
    def combine(cls, operator: LogicalOperator, operands: tuple[Any, ...]) -> Predicate | None:
        """Join the operands, collapsing the degenerate arities."""
        return join(operator, operands)

    @classmethod
    def from_select(cls, plan: Select) -> Predicate | None:
        """Take the plan's filter."""
        return plan.where


class _Projection:
    """Projection clauses are entries that address a column, results concatenate."""

    EMPTY: ClassVar[Any] = ()
    _CLAUSE_TYPE: ClassVar[str] = "projection"

    @classmethod
    def build(
        cls,
        field: str | None = None,
        config: Mapping[str, Any] = MappingProxyType({}),
        context: Mapping[str, Any] = MappingProxyType({}),
    ) -> tuple[Projection, ...]:
        """Build one projected column or reduction."""
        return (ValueExpression.from_entry(Entry(field, (config or {}), (context or {}))),)

    @classmethod
    def accept(cls, node: Expr) -> tuple[Projection, ...]:
        """Place a built node as a one-item projection list."""
        if not isinstance(node, ValueExpression):
            raise TypeError(NODE_INPUT_ERROR % (node.kind, cls._CLAUSE_TYPE))
        return (node,)

    @classmethod
    def entry(
        cls, field: str, value: Any, context: Mapping[str, Any]
    ) -> tuple[Projection, ...]:
        """Expand one entry, whose value configures the column rather than filtering it."""
        if isinstance(value, Expr):
            return cls.accept(value)
        if value is not None and not isinstance(value, Mapping):
            raise SidusTypeError(*INPUT_TYPE_ERROR, value)
        #
        return cls.build(field, value, context)

    @classmethod
    def combine(
        cls, _operator: LogicalOperator, operands: tuple[Any, ...]
    ) -> tuple[Projection, ...]:
        """Concatenate in order; a projection list has no boolean structure."""
        return tuple(node for group in operands for node in group)

    @classmethod
    def from_select(cls, plan: Select) -> tuple[Projection, ...]:
        """Take the plan's projection list."""
        return plan.columns


class _Grouping(_Projection):
    """Grouping clauses address columns, but group them rather than projecting them."""

    _CLAUSE_TYPE: ClassVar[str] = "grouping"

    @classmethod
    def from_select(cls, plan: Select) -> tuple[Column, ...]:
        """Take the plan's grouping columns."""
        return plan.groupby


class Select(Expr):
    """The relational root; a projection, an optional filter, and grouping.

    Also the entry point for the raw grammar users write. The ``parse``
    methods below build this node and its fields, which is why they live here
    rather than on the user-facing facade: the clause is *which method you
    call*, so none of them needs to be told which part of a plan it is filling.
    """

    EMPTY: ClassVar[Any] = object()

    CONFIG_KEYS: ClassVar[tuple[str, ...]] = (
        Column.config_keys() | (Where.config_keys() - {QueryCONST.COLUMN}) | {QueryCONST.AGG}
    )
    """Raised when the input is not one of the three allowed raw grammar input shapes."""

    columns: tuple[Projection, ...] = ()
    where: Predicate | None = None
    groupby: tuple[Column, ...] = ()
    kind: Literal["select"] = QueryCONST.SELECT

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this selection using the given compiler."""
        return compiler.compile_select(self)

    @classmethod
    def parse(cls, obj: Any) -> Select:
        """Build a whole plan from raw input.

        Reads the clause keys in
        :data:`~sidus.shared._constants.dataconst.QueryCONST.CLAUSE_KEYS`, then
        treats whatever is left as describing one column inline --
        ``{"field": "gene", "table_key": "var"}``. ``groups`` is a second
        filter, AND-ed into ``where``, because element requests and plotting
        entry points supply the two separately.

        Args:
            obj: An already-built :class:`Select`, a mapping of clause keys, or
                any shape :meth:`parse_where` accepts.

        Returns:
            The plan. An already-built :class:`Select` is returned unchanged.

        Examples:
            >>> plan = Select.parse({"column": "phenotype", "groups": {"a": 1}})
            >>> plan.columns[0].field
            'phenotype'
        """
        if isinstance(obj, Select):
            return obj
        #
        if not isinstance(obj, Mapping):
            # A bare field name, predicate, or sequence of them.
            return cls(where=cls._parse_where(obj))
        #
        config = dict(obj)
        raw_columns = config.pop(QueryCONST.COLUMN, None)
        if raw_columns is None:
            raw_columns = config.pop(QueryCONST.COLUMNS, None)
        #
        columns = cls._parse_columns(raw_columns)
        groupby = cls._parse_groupby(config.pop(QueryCONST.GROUPBY, None))
        select_where = cls._parse_where(config.pop(QueryCONST.WHERE, None))
        groups = cls._parse_where(config.pop(QueryCONST.GROUPS, None))
        #
        if select_where is not None and groups is not None:
            select_where = select_where & groups
        elif groups is not None:
            select_where = groups
        #
        # Whatever is left describes a single column inline.
        if config and not columns:
            columns = cls._parse_columns(config)
        #
        return cls(columns=columns, where=select_where, groupby=groupby)

    @classmethod
    def _parse_where(cls, obj: Any) -> Predicate | None:
        """Build a filter from raw input."""
        return cls._walk(obj, _Filter)

    @classmethod
    def _parse_columns(cls, obj: Any) -> tuple[Projection, ...]:
        """Build a projection list from raw input."""
        return cls._walk(obj, _Projection)

    @classmethod
    def _parse_groupby(cls, obj: Any) -> tuple[Column, ...]:
        """Build a grouping list from raw input, similar to :meth:`~.parse_columns`."""
        return cls._walk(obj, _Grouping)

    @classmethod
    def _logical_group(
        cls, obj: Mapping[str, Any], clause: type[_Filter | _Projection]
    ) -> Any:
        """Read a single-key mapping as an ``and``/``or``/``not``/``xor`` grouping.

        A single logical key is always read as a grouping, so a column literally
        named ``and`` must be assigned to a ``field`` key.
        """
        if len(obj) != 1:
            return cls.EMPTY
        #
        ((key, content),) = obj.items()
        operator = LogicalOperator.islogical(key)
        if operator is None:
            return cls.EMPTY
        #
        if operator == LogicalOperator.NOT:
            return clause.combine(operator, (cls._walk(content, clause),))
        #
        items = content if _is_seq(content) else [content]
        return clause.combine(operator, tuple(cls._walk(item, clause) for item in items))

    @classmethod
    def _walk_mapping(cls, obj: Mapping[str, Any], clause: type[_Filter | _Projection]) -> Any:
        """Normalize a non-empty mapping, which is the ambiguous case.

        A mapping either groups predicates, configures one node, or names several
        fields. The three are told apart by their keys. A lone logical key groups and
        keys drawn entirely from predicate fields configure. Anything else
        names a field and uses the rest of the mapping as its context.
        """
        grouped = cls._logical_group(obj, clause)
        if grouped is not cls.EMPTY:
            return grouped
        # An explicit ``field`` names the column outright.
        if QueryCONST.FIELD in obj:
            return clause.build(obj[QueryCONST.FIELD], obj)
        #
        context = {key: value for key, value in obj.items() if key in cls.CONFIG_KEYS}
        named = {key: value for key, value in obj.items() if key not in context}
        if not named:
            return clause.build(config=context)
        #
        return clause.combine(
            LogicalOperator.AND,
            tuple(clause.entry(field, value, context) for field, value in named.items()),
        )

    @classmethod
    def _walk(cls, obj: Any, clause: type[_Filter | _Projection]) -> Any:
        """Normalize raw input into the nodes one clause position accepts.

        Every branch keys on the *shape* of the input; what a shape becomes is the
        clause's decision, which is what lets both positions share one traversal.

        Args:
            obj: The raw input, in any shape :meth:`Select.parse_where` documents.
            clause: The position reading it -- :class:`_Filter`,
                :class:`_Projection` or :class:`_Grouping`.

        Returns:
            Whatever that position builds: a predicate or ``None`` for a filter, a
            tuple of projections otherwise.

        Raises:
            TypeError: If the input is not a string, mapping, sequence, or built
                expression.
        """
        if obj is None:
            return clause.EMPTY
        if isinstance(obj, str):
            return clause.build(obj)
        if isinstance(obj, Select):
            return clause.from_select(obj)
        if isinstance(obj, Expr):
            return clause.accept(obj)
        if _is_seq(obj):
            return clause.combine(
                LogicalOperator.OR, tuple(cls._walk(item, clause) for item in obj)
            )
        if not isinstance(obj, Mapping):
            raise SidusTypeError(*INPUT_TYPE_ERROR, obj)
        #
        return cls._walk_mapping(obj, clause) if obj else clause.EMPTY


Predicate = Annotated[Where | Join | Agg, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a bool mask, can be used as a filter or the left side of a comparison."""

Projection = Annotated[Column | Agg | Alias, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a value or a projection of the data."""

Expression = Annotated[
    Column | Alias | Where | Join | Agg | Select, Field(discriminator=QueryCONST.KIND)
]
"""Any expression in a query plan, whether it produces a value or a mask."""

for _model in (Alias, Join, Where, Agg, Select):
    _model.model_rebuild()


def col(
    field: str | None = None,
    var_column: str | None = None,
    layer_name: str | None = None,
    table_key: str | None = None,
    table_name: str | None = None,
    dtype: str | None = None,
    instance_key: str | tuple[str, str] | None = None,
    namespace: str | None = None,
) -> Column:
    """Create a column expression.

    The parameter order matches :class:`Column`'s field order, so a positional
    call and a ``Column(...)`` call address the same things.

    Args:
        field: The name the column addresses, or ``None`` for a column named
            only by its other coordinates, such as a whole layer.
        var_column: The ``var`` column that identifies ``field``, when the
            feature is named by something other than its index.
        layer_name: The layer to read values from instead of the primary matrix.
        table_key: The container holding the field -- ``"obs"``, ``"var"``,
            ``"obsm"`` and so on. Resolved from the table when omitted.
        table_name: The table the column resolves against.
        dtype: The dtype to read the values as.
        instance_key: The column, or pair of columns, joining this table to the
            element it annotates.
        namespace: A backend specific namespace for the column to resolve against.

    Returns:
        The column expression.
    """
    return Column(
        field=field,
        layer_name=layer_name,
        var_column=var_column,
        table_key=table_key,
        table_name=table_name,
        dtype=dtype,
        instance_key=instance_key,
        namespace=namespace,
    )


def where(
    field: str | Entry | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    **kwargs: Any,
) -> Where:
    """Create a comparison expression.

    Args:
        field: The field to compare, or an :class:`Entry` carrying the field
            name alongside the keys shared. An ``Entry``
            supplies its own ``value`` and ``operator``, and the arguments of
            those names become the fallbacks.
        value: The literal to compare against. ``None`` and ``"*"`` leave the
            comparison unconstrained.
        operator: The comparison, defaulting to ``eq`` -- or to ``isin`` when
            ``value`` is a sequence.
        **kwargs: Column coordinates, passed to :func:`col`. Ignored when
            ``field`` is an :class:`Entry`, which carries its own.

    Returns:
        The comparison.
    """
    entry = field if isinstance(field, Entry) else Entry(field, kwargs)
    settings = {**entry.context, **entry.config}
    #
    return Where(
        column=ValueExpression.from_entry(entry),
        operator=settings.get(QueryCONST.OPERATOR, operator),
        value=settings.get(QueryCONST.VALUE, value),
    )


def agg(field: str | None, operator: str | AggregateOperator, **kwargs: Any) -> Agg:
    """Create an aggregation expression.

    Args:
        field: The field to reduce, or ``None`` to reduce whatever the other
            coordinates address, such as a whole layer.
        operator: The reduction -- ``all``, ``any`` or ``mean``.
        **kwargs: Column coordinates, passed to :func:`col`.

    Returns:
        The reduction.
    """
    return Agg(column=col(field=field, **kwargs), operator=operator)


def join(operator: LogicalOperator, operands: tuple[Predicate, ...]) -> Predicate | None:
    """Combine operands, collapsing the degenerate cases.

    A one-operand AND or OR is just that operand, and building one would fail
    the arity check on :class:`Join`.

    Args:
        operator: The logical operator combining them.
        operands: The predicates. ``None`` entries are dropped, so a caller can
            pass the results of parsing without filtering first.

    Returns:
        The join, the lone surviving operand, or ``None`` when nothing survives.
    """
    operands = tuple(operand for operand in operands if operand is not None)
    if not operands:
        return None
    if len(operands) == 1 and operator != LogicalOperator.NOT:
        return operands[0]
    return Join(operator=operator, operands=operands)


def and_(*operands: Predicate) -> Join:
    """Create an AND join expression."""
    return Join(operator=LogicalOperator.AND, operands=operands)


def or_(*operands: Predicate) -> Join:
    """Create an OR join expression."""
    return Join(operator=LogicalOperator.OR, operands=operands)


def not_(operand: Predicate) -> Join:
    """Create a NOT join expression."""
    return Join(operator=LogicalOperator.NOT, operands=(operand,))


def select(
    field: str | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    agg: str | AggregateOperator | Agg | None = None,  # pylint: disable=redefined-outer-name
    groupby: tuple[Column, ...] = (),
    **kwargs: Any,
) -> Select:
    """Create a selection expression over one column.

    Args:
        field: The field to project.
        value: The literal to filter on, or an already-built predicate to use
            as the filter outright. A built predicate carries its own operator,
            so ``operator`` is ignored in that case.
        operator: The comparison against ``value``. Ignored when ``value`` is a
            built predicate.
        agg: A reduction to apply. When given it becomes the projected column
            rather than a separate field -- ``SELECT mean(x)`` rather than
            ``SELECT x`` plus an aggregation flag.
        groupby: The columns to group by.
        **kwargs: Column coordinates, passed to :func:`col`.

    Returns:
        The plan.
    """
    column = col(field=field, **kwargs)
    #
    # Any prebuilt predicate passes through -- a Join is as valid a filter as a
    # Where, and wrapping one in ``Where(value=<Join>)`` would be nonsense.
    if value is None or isinstance(value, PredicateExpression):
        select_where = value
    else:
        select_where = Where(column=column, operator=operator, value=value)
    #
    return Select(
        columns=(ValueExpression.from_column(column, agg),),
        where=select_where,
        groupby=groupby,
    )
