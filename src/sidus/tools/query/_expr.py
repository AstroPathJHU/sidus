"""Backend-neutral expression IR (Intermediate Representation) for the query module.

This module defines the query expression tree only. It knows nothing about how
an expression is evaluated -- that is a backend's job (see
:mod:`sidus.tools.query.backends`). Keeping it free of storage dependencies is
what allows a second backend, such as a SQL compiler, to consume the same tree.

Nodes carry a ``kind`` discriminator so a tree round-trips through
``model_dump()`` / ``model_validate()`` with its concrete node types
intact (a plan has to be serializable to be handed to a database). The same
discriminator is what a compiler dispatches on -- the IR owns no compilation
(see :mod:`sidus.tools.query._compiler`).

The raw grammar users write, a string, a mapping, or a list of those,
is normalized here by :meth:`Select.parse`. This builds ``Select`` fields, so the
clause is attached to the appropriate ``Select`` location in a ``Select`` instance.
The shape of the input is decided once.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from enum import StrEnum
from numbers import Number
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sidus.logging.exceptions._base_exceptions import (
    OperationInputError,
    SidusTypeError,
    SidusValueError,
)
from sidus.shared._constants import QueryCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.utils._utils import _is_seq


class Expr(BaseModel):
    """Base class for query expressions."""

    kind: str
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_by_alias=True,
        validate_by_name=True,
    )

    @classmethod
    def config_keys(cls) -> frozenset[str]:
        """Keys that configure this node, excluding the ``kind`` discriminator."""
        return frozenset(cls.model_fields)

    def alias(self, name: str) -> Alias:
        """Return this expression bound to an output ``name``."""
        return Alias(expression=self, name=name)

    def walk(self) -> Iterator[Expr]:
        """Yield this expression and every sub-expression, depth-first.

        Yields:
            This expression first, then each descendant.
        """
        yield self
        for name in type(self).model_fields:  # pylint: disable=not-an-iterable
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


class ValueExpression(Expr):
    """An expression that evaluates to a value, so it may be projected.

    The mirror of :class:`~.PredicateExpression`: these two bases state
    what each node does (e.g., :class:`~.Agg`, which inherits both,
    has a value to select and a mask to filter on).

    Being the base of everything projectable, the constructors below decide
    which member a configuration describes.
    """

    @classmethod
    def from_entry(
        cls,
        column: str | Column | None,
        reduction: str | AggregateOperator | Agg | None = None,
        **kwargs,
    ) -> ValueExpression:
        """Build the projection one raw ``field -> config`` entry describes."""
        #
        if reduction is None:
            reduction = kwargs.pop(QueryCONST.AGG, None)
        if isinstance(reduction, Agg):
            return reduction
        #
        if not isinstance(column, Column):
            kwargs.update(name=column)
            column = Column.model_validate(kwargs)
        #
        if reduction is None:
            return column
        return Agg(column=column, operator=AggregateOperator(reduction))


class Alias(ValueExpression):
    """An expression bound to an output name."""

    expression: Expression
    name: str
    kind: Literal["alias"] = QueryCONST.ALIAS


class Column(ValueExpression):
    """A reference to a column of data.

    The fields describe *where* the data lives in the abstract; resolving that
    description against a concrete store is a backend concern.
    """

    FIELD_CONFLICT: ClassVar[str] = (
        "Query received both a named '%s' and an alias with different values: '%s' and '%s'."
    )
    MISSING_KEY_MSG: ClassVar[str] = (
        "Malformed lookup for: field: '%s', var_column: '%s', layer_name: '%s', "
        "table_key: '%s'. Setting all 'None' is only valid as a reference to the "
        "raw data representation, which should be specified as a 'layers' table_key."
    )

    field: str | None = Field(default=None, validation_alias="name")
    var_column: str | None = None
    layer_name: str | None = None
    table_key: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    namespace: str | None = None

    kind: Literal["column"] = QueryCONST.COLUMN

    @model_validator(mode="before")
    @classmethod
    def _validate_mapping(cls, data: Any) -> Any:
        """Validate an ordinary field mapping.

        Raises:
            ValidationError: If the ``name`` and ``field`` keys disagree.
        """
        if not isinstance(data, dict):
            return data
        #
        merged = dict(data)
        #
        name = merged.pop("name", None)
        field = merged.pop(QueryCONST.FIELD, None)
        #
        if field is not None and name is not None:
            if field != name:
                base_error = (QueryCONST.FIELD, field, name)
                raise SidusValueError(cls.FIELD_CONFLICT, base_error)
            merged.update(field=field)
        else:
            merged.update(field=field or name)
        #
        return merged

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
        # pylint: disable=unsupported-membership-test
        if self.var_column is not None and (
            self.table_key is None or AnnDataCONST.VAR in self.table_key
        ):
            return self.var_column
        #
        if self.field is None and (
            self.table_key is None or all(v not in self.table_key for v in AnnDataCONST.AXES)
        ):
            if self.table_key is None or AnnDataCONST.LAYERS in self.table_key:
                return None if self.layer_name == AnnDataCONST.X else self.layer_name
            if self.layer_name is not None:
                return self.layer_name
        #
        if self.field is not None:
            return self.field
        #
        err_params = (self.field, self.var_column, self.layer_name, self.table_key)
        raise SidusValueError(self.MISSING_KEY_MSG, err_params)


class PredicateExpression(Expr):
    """An expression that evaluates to a boolean mask.

    An intermediate base; compilation should be dispatched on
    ``kind`` by the compiler.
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


class _ColumnClause(Expr):
    """An abstract base clause for any clause with a column in the query."""

    OVERLAPPING_FIELDS: ClassVar[str] = (
        "Cannot specify a field in both a 'column' mapping and in "
        "the flattened fields for clauses. Got column:'%r' and flattened "
        "fields: %r"
    )

    column: Expression | None = None

    @classmethod
    def _get_column(cls, out: dict[str, Any]) -> dict[str, Any]:
        """Extract the column or aggregation from the output dictionary.

        Returns:
            A dictionary with the column or aggregation data in the column field and
            the rest of the data in the output dictionary at the normal
            level.
        """
        reduction = out.pop(QueryCONST.AGG, None)
        column = out.pop(QueryCONST.COLUMN, {})
        if isinstance(column, str):
            column = {QueryCONST.FIELD: column}
        column = dict(column)
        #
        if isinstance(reduction, Agg):
            return reduction
        #
        column_data = {k: v for k, v in out.items() if k not in cls.model_fields}
        #
        if isinstance(column, str):
            column = {QueryCONST.FIELD: column}
        overlap = [k for k in column_data if k in column]
        if overlap:
            raise SidusValueError(cls.OVERLAPPING_FIELDS, (column, column_data))
        column.update(**column_data)
        column.setdefault(QueryCONST.KIND, QueryCONST.COLUMN)
        #
        if reduction is None:
            return column
        return Agg(column=column, operator=AggregateOperator(reduction))

    @classmethod
    def _resolve_column(cls, out: dict[str, Any]) -> dict[str, Any]:
        """Extract the column from the output dictionary.

        Pushes the column data from the output dictionary to the column
        dictionary, ensuring that no keys are duplicated between the two.

        Returns:
            A dictionary with the column data in the column field and
            the rest of the data in the output dictionary at the normal
            level.

        Raises:
            SidusValueError: If there are overlapping keys between the
                column and the flattened fields.
        """
        column = cls._get_column(out)
        #
        out = {k: v for k, v in out.items() if k in cls.model_fields}
        out.update(column=column)
        #
        return out


class Where(_ColumnClause, PredicateExpression):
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
    column: Projection | None = None
    value: Any = None
    operator: Operator = Operator.EQ
    kind: Literal["where"] = QueryCONST.WHERE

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
    def _resolve_operator(cls, out: dict[str, Any]) -> tuple[Operator, Any]:
        """Coerces the operator/value pair when not explicitly given.

        A bare sequence implies ``in``; ``in`` with a scalar wraps it; ``eq``
        with a one-item sequence unwraps it.
        """
        operator = out.pop(QueryCONST.OPERATOR, None)
        value = out.pop(QueryCONST.VALUE, None)
        #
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
        operator, value = cls._resolve_operator(out)
        out = cls._resolve_column(out)
        out.update(operator=operator, value=value)
        #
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


class Agg(ValueExpression, PredicateExpression, _ColumnClause):
    """A reduction over an expression.

    ``ANY``/``ALL`` over a ragged predicate are the explicit ragged-to-flat
    boundary -- they are predicates themselves, which is why this inherits
    :class:`~.PredicateExpression`. ``MEAN`` over a column reduces to a scalar,
    which is why it also inherits :class:`~.ValueExpression`. A backend decides
    which of those a given operand produces.
    """

    column: Expression | None = None
    operator: AggregateOperator
    kind: Literal["agg"] = QueryCONST.AGG

    @model_validator(mode="before")
    @classmethod
    def _canonicalize_agg(cls, data: Any) -> Any:
        """Canonicalize the aggregate expression."""
        if not isinstance(data, Mapping):
            return data
        return cls._resolve_column(dict(data))


class Join(PredicateExpression):
    """A boolean combination of predicates."""

    MIN_OR: ClassVar[int] = 2
    NOT_ERROR: ClassVar[str] = "'not' requires exactly one operand"
    MIN_ERROR: ClassVar[str] = "'%s' requires at least two operands"

    operands: tuple[Predicate, ...]
    operator: LogicalOperator = LogicalOperator.AND
    kind: Literal["join"] = QueryCONST.JOIN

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

    @classmethod
    def safe_join(
        cls, operator: LogicalOperator, operands: tuple[Predicate, ...]
    ) -> Predicate | None:
        """Safely join the operands, collapsing the degenerate arities."""
        operands = tuple(operand for operand in operands if operand is not None)
        if not operands:
            return None
        if len(operands) == 1 and operator != LogicalOperator.NOT:
            return operands[0]
        return cls(operator=operator, operands=operands)


INPUT_TYPE_ERROR = (
    "Query expression",
    "a string, mapping, or list/tuple of strings or mappings",
)
NODE_INPUT_ERROR = (
    "A %s expression cannot be used as a %s type clause. "
    "Column filter and where clauses (merged as where clauses) must evaluate to a "
    "boolean mask, and column clauses must evaluate to a value."
)


class _ClauseT(StrEnum):
    """The types of clauses in a query."""

    SELECT = "select"
    WHERE = "where"
    GROUPBY = "groupby"
    ORDERBY = "orderby"
    COLUMN = "column"


class _ParseSelect:
    """Parse a select clause."""

    def __init__(self, clause: _ClauseT) -> None:
        """Initialize the parser.

        Args:
            clause: The clause type to fill.
        """
        self.clause = clause

    @property
    def value(self) -> str:
        return self.clause.value

    def accept(self, node: Expr) -> Predicate | tuple[Projection, ...]:
        """Accept a built node, or raise if it is the wrong type.

        Args:
            node: The node to accept.
        """
        if self.clause != _ClauseT.WHERE:
            if not isinstance(node, ValueExpression):
                raise TypeError(NODE_INPUT_ERROR % (node.kind, self.value))
            return (node,)
        #
        if isinstance(node, Column):
            return Where(column=node, value=None)
        if not isinstance(node, PredicateExpression):
            raise TypeError(NODE_INPUT_ERROR % (node.kind, self.value))
        return node

    def build(
        self,
        field: str | None = None,
        config: Mapping[str, Any] = MappingProxyType({}),
    ) -> Predicate | tuple[Projection, ...]:
        """Build one node from a field and its configuration.

        Args:
            field: The field name, or ``None`` if the configuration is a bare node.
            config: The configuration for the node, which may be empty.
        """
        expr = (
            Where(name=field, **config)
            if self.clause == _ClauseT.WHERE
            else ValueExpression.from_entry(field, **config)
        )
        return self.accept(expr)

    def entry(self, field: str, value: Any = None) -> Predicate | tuple[Projection, ...]:
        """Expand one entry, whose value may configure, compare, or already be built.

        Args:
            field: The field name.
            value: The configuration for the node, which may be empty.
        """
        if isinstance(value, Expr):
            return self.accept(value)
        #
        if isinstance(field, Expr) and value is None:
            return self.accept(field)
        #
        if self.clause == _ClauseT.WHERE:
            if field in Select.CONFIG_KEYS:
                if isinstance(value, str | int | float | bool) or value is None:
                    return self.build(None, {field: value})
                raise SidusTypeError(*INPUT_TYPE_ERROR, value)
            value = value if isinstance(value, Mapping) else {QueryCONST.VALUE: value}
        #
        if value is not None and not isinstance(value, Mapping):
            raise SidusTypeError(*INPUT_TYPE_ERROR, value)
        #
        return self.build(field, value or {})

    def combine(
        self, operator: LogicalOperator, operands: tuple[Any, ...]
    ) -> Predicate | tuple[Projection, ...]:
        """Join the operands, collapsing the degenerate arities."""
        return (
            Join.safe_join(operator, operands)
            if self.clause == _ClauseT.WHERE
            else tuple(node for group in operands for node in group)
        )


class Select(Expr):
    """The relational root; a projection, an optional filter, and grouping.

    Also the entry point for the raw grammar users write. The ``parse``
    methods below build this node and its fields, which is why they live here
    rather than on the user-facing facade: the clause is *which method you
    call*, so none of them needs to be told which part of a plan it is filling.
    """

    EMPTY: ClassVar[Any] = object()

    CONFIG_KEYS: ClassVar[frozenset[str]] = (
        Column.config_keys() | (Where.config_keys() - {QueryCONST.COLUMN}) | {QueryCONST.AGG}
    )
    """The set of valid configuration input keys for a :class:`~.Select`."""

    column: tuple[Projection, ...] = ()
    where: Predicate | None = None
    groupby: tuple[Column, ...] = ()
    kind: Literal["select"] = QueryCONST.SELECT

    def iter_clauses(self, attr: str | None = None) -> Iterator[Column]:
        """Yield every column the select statement references.

        Covers a column or columns reached through predicates and grouping as well as the
        projection, so a table is judged against every field the query touches
        rather than only the ones it projects.

        Args:
            attr: When given, yield only columns carrying that attribute.

        Yields:
            Each referenced :class:`~sidus.tools.query._expr.Column`, in
            depth-first order. A column referenced twice is yielded twice.
        """
        for column in self.iter_columns():
            if attr is None or getattr(column, attr, None) is not None:
                yield column

    @classmethod
    def parse(cls, obj: Any) -> Select:
        """Build a whole plan from raw input.

        Reads the clause keys in
        :data:`~.QueryCONST.CLAUSE_KEYS`, then
        treats whatever is left as describing one column inline --
        ``{"field": "gene", "table_key": "var"}``. ``groups`` is a second
        filter, AND-ed into ``where``, because element requests and plotting
        entry points supply the two separately.

        Args:
            obj: An already-built :class:`~.Select`, a mapping of clause keys, or
                any shape :meth:`parse_where` accepts.

        Returns:
            The plan. An already-built :class:`~.Select` is returned unchanged.

        Examples:
            >>> plan = Select.parse({"column": "phenotype", "groups": {"a": 1}})
            >>> plan.column[0].field
            'phenotype'
        """
        if isinstance(obj, Select):
            return obj
        #
        if not isinstance(obj, Mapping):
            # A bare field name, predicate, or sequence of them.
            return cls(where=cls._walk(_ClauseT.WHERE, obj))
        config = dict(obj)
        #
        select_where = cls._walk(_ClauseT.WHERE, config.pop(QueryCONST.WHERE, None))
        groupby = cls._walk(_ClauseT.GROUPBY, config.pop(QueryCONST.GROUPBY, None))
        #
        raw_columns = config.pop(QueryCONST.COLUMN, None)
        columns_ = config if raw_columns is None and config else raw_columns
        columns = cls._walk(_ClauseT.COLUMN, columns_)
        #
        return cls(column=columns or (), where=select_where, groupby=groupby or ())

    @classmethod
    def _walk_mapping(
        cls, parser: _ParseSelect, key: str, content: Any
    ) -> Predicate | tuple[Projection, ...]:
        """Normalize a non-empty mapping, from user input raw grammar to clause nodes.

        The walk is recursive, so a mapping may contain other mappings, sequences,
        or built nodes. This is dispatched for each key/value pair in a mapping,
        and the key is checked for a logical operator. If it is one, the value is
        processed as a logical expression otherwise it is treated as a named field.
        """
        operator = LogicalOperator.islogical(key)
        if operator is None:
            return parser.entry(key, content)
        if operator == LogicalOperator.NOT:
            return parser.combine(operator, (cls._walk(parser, content),))
        items = content if _is_seq(content) else [content]
        return parser.combine(operator, tuple(cls._walk(parser, item) for item in items))

    @classmethod
    def _walk(
        cls, clause: _ClauseT | _ParseSelect, obj: Any
    ) -> Predicate | tuple[Projection, ...]:
        """Normalize raw input into the nodes one clause type accepts.

        Args:
            clause: The clause type to fill.
            obj: The raw input, in any shape :meth:`Select.parse_where` documents.

        Returns:
            Either a :class:`~.Predicate` for a filter clause, or a tuple of
            :class:`~.Projection` for a projection clause.

        Raises:
            TypeError: If the input is not a string, mapping, sequence, or built
                expression.
        """
        if obj is None or (not isinstance(obj, Expr) and not obj):
            return None
        #
        if isinstance(obj, cls):
            return getattr(obj, clause.value)
        #
        parser = clause if isinstance(clause, _ParseSelect) else _ParseSelect(clause)
        #
        if isinstance(obj, str | Expr):
            return parser.entry(obj)
        if _is_seq(obj):
            return parser.combine(
                LogicalOperator.OR, tuple(cls._walk(parser, item) for item in obj)
            )
        #
        if not isinstance(obj, Mapping):
            raise SidusTypeError(*INPUT_TYPE_ERROR, obj)
        #
        if any(key in cls.CONFIG_KEYS for key in obj):
            return parser.build(config=obj)
        return parser.combine(
            LogicalOperator.AND,
            tuple(cls._walk_mapping(parser, field, value) for field, value in obj.items()),
        )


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
