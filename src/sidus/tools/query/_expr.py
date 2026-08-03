"""Backend-neutral expression IR for the query module.

This module defines the query expression tree only. It knows nothing about how
an expression is evaluated -- that is a backend's job (see
:mod:`sidus.tools.query.backends`). Keeping it free of storage dependencies is
what allows a second backend, such as a SQL compiler, to consume the same tree.

The boundary is enforced by ``tests/tools/query/test__boundaries.py``: this
module may only import from the standard library, ``pydantic``, and the
backend-neutral ``sidus`` modules listed there.

Nodes carry a ``kind`` discriminator so a tree round-trips through
``model_dump()`` / ``model_validate()`` with its concrete node types intact --
a plan has to be serializable to be handed to a database.

The loose grammar users write -- "a string, a mapping, or a list of those" --
is normalized here too, by :meth:`Select.parse_where`,
:meth:`Select.parse_columns` and :meth:`Select.parse_groupby`. They build
``Select``'s own fields, so the clause is *which method you call* rather than
an argument threaded through the traversal. The shape of the input is decided
once, in :func:`_walk`; what a shape *becomes* is the clause's decision, made
in :class:`_Filter` or :class:`_Projection`. Splitting it that way is what
keeps a case from being handled in one position and forgotten in the other.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from numbers import Number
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

from sidus.logging.exceptions._base_exceptions import OperationInputError
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from sidus.tools.query._compiler import Compiler

T = TypeVar("T")


def _is_seq(value: Any) -> bool:
    """Return ``True`` for list-like values, excluding strings and mappings.

    Deliberately narrower than :func:`sidus.utils._utils._is_seq`, which also
    excludes ``xarray.DataTree``. That exclusion is irrelevant here -- a
    ``DataTree`` is not a comparison operand -- and importing it would pull
    ``spatialdata`` (and therefore ``anndata``) into the IR.
    """
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray | Mapping
    )


class Expr(BaseModel):
    """Base class for query expressions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @classmethod
    def config_keys(cls) -> frozenset[str]:
        """Keys that configure this node, excluding the ``kind`` discriminator.

        A classmethod rather than a property because every caller asks off the
        class -- ``Column.config_keys()`` -- while parsing loose input, before
        any instance exists.
        """
        return frozenset(cls.model_fields) - {"kind"}

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this expression using the given compiler."""
        raise NotImplementedError

    def alias(self, name: str) -> Alias:
        """Return this expression bound to an output ``name``."""
        return Alias(expression=self, name=name)

    def walk(self) -> Iterator[Expr]:
        """Yield this expression and every sub-expression, depth-first.

        Generic over the field declarations rather than per-node, so a new node
        type is traversable without also being added here.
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

        Not named ``columns`` because :class:`Select` declares a field by that
        name for its projection list.
        """
        return (node for node in self.walk() if isinstance(node, Column))


class ValueExpression(Expr):  # pylint: disable=abstract-method
    """An expression that evaluates to a value, so it may be projected.

    The mirror of :class:`PredicateExpression`: together the two bases state
    which position each node is legal in, so ``isinstance`` checks in the parse
    layer cannot drift from the :data:`Projection` and :data:`Predicate` unions.
    :class:`Agg` inherits both -- a reduction is a value to select and a mask to
    filter on.

    Being the base of everything projectable, this is also where one gets
    built: the constructors below decide which member a configuration
    describes, so no caller has to branch on it.
    """

    #: The configuration key naming a reduction. Not a model field on any node
    #: -- the reduction it names *becomes* the node rather than sitting on one.
    AGG: ClassVar[str] = "agg"

    @classmethod
    def from_column(
        cls, column: Column, reduction: str | AggregateOperator | Agg | None = None
    ) -> ValueExpression:
        """Return ``column``, reduced by ``reduction`` when one is given.

        An already-built :class:`Agg` passes through, so a caller holding the
        reduction it wants does not have to take it apart to supply one.
        """
        if isinstance(reduction, Agg):
            return reduction
        if reduction is None:
            return column
        return Agg(column=column, operator=AggregateOperator(reduction))

    @classmethod
    def from_entry(cls, entry: Entry) -> ValueExpression:
        """Build the projection one loose ``field -> config`` entry describes."""
        return cls.from_column(Column.model_validate(entry), entry.merged.get(cls.AGG))


class Alias(ValueExpression):
    """An expression bound to an output name."""

    expression: Expression
    name: str
    kind: Literal["alias"] = "alias"

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this alias using the given compiler."""
        return compiler.compile_alias(self)


class Entry(NamedTuple):
    """One ``field -> config`` pair with the keys shared by its siblings.

    The two possible namings of a column -- the key, and a ``field`` inside the
    config -- are kept apart until :meth:`Column._accept_entry` has compared
    them. A mapping cannot hold both at once, so merging first is what would
    let one silently overwrite the other.
    """

    field: str | None = None
    config: Mapping[str, Any] = {}
    context: Mapping[str, Any] = {}

    @property
    def merged(self) -> dict[str, Any]:
        """The entry's own keys layered over its shared context."""
        return {**self.context, **self.config}


class Column(ValueExpression):
    """A reference to a column of data.

    The fields describe *where* the data lives in the abstract; resolving that
    description against a concrete store is a backend concern.
    """

    FIELD: ClassVar[str] = "field"
    COLUMN: ClassVar[str] = "column"
    FIELD_CONFLICT: ClassVar[str] = (
        "Query for '%s' received both a named '%s' and an alias with different "
        "values: '%s' and '%s'."
    )

    field: str | None = None
    namespace: str | None = None
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    table_key: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None

    kind: Literal["column"] = "column"
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _accept_entry(cls, data: Any) -> Any:
        """Accept a parsed :class:`Entry` beside an ordinary field mapping.

        This is the single seam every loose ``field -> config`` entry passes
        through, whether it becomes a projection or the left side of a
        comparison. Keeping the check here rather than in each caller is what
        stops one position from validating a contradictory ``field`` while the
        other silently discards it.
        """
        if not isinstance(data, Entry):
            return data
        #
        merged = data.merged
        named = merged.pop(cls.FIELD, None)
        if named is not None and named != data.field:
            raise ValueError(cls.FIELD_CONFLICT % (data.field, cls.FIELD, data.field, named))
        #
        keys = cls.config_keys()
        return {key: value for key, value in merged.items() if key in keys} | {
            cls.FIELD: data.field
        }

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this column expression using the given compiler."""
        return compiler.compile_column(self)

    # Tracked debt -- remove with the downstream migration.
    #
    # The real implementations live in ``backends._anndata``. These thin methods
    # exist only so ``_request_set``, ``_elements`` and ``Query.is_table_valid``
    # keep working while they still call them as methods on a column. The
    # function-body import is what keeps ``anndata`` out of this module's import
    # graph, and ``test__boundaries.py`` asserts these two remain the *only*
    # delegations of this kind, so the exemption cannot quietly spread.
    def is_awkfield(self, table_key: Any = None) -> bool:
        """Whether this column addresses a ragged (awkward) obsm field."""
        # pylint: disable=import-outside-toplevel  # see note above
        from sidus.tools.query.backends._anndata import (  # noqa: PLC0415
            is_awkfield,
        )

        return is_awkfield(self, table_key)

    def get_query_keys(
        self, table: Any, element_id: str | None = None, *, strict: bool = False
    ) -> Any:
        """Resolve the AnnData source location containing this column's field."""
        # pylint: disable=import-outside-toplevel  # see note above
        from sidus.tools.query.backends._anndata import (  # noqa: PLC0415
            get_query_keys,
        )

        return get_query_keys(self, table, element_id, strict=strict)


class PredicateExpression(Expr):  # pylint: disable=abstract-method
    """An expression that evaluates to a boolean mask.

    An intermediate base -- concrete predicates below supply ``compile``.
    """

    OPERATOR: ClassVar[str] = "operator"
    INVALID_BOOL: ClassVar[str] = "Use &, |, and ~ with predicates."

    def __and__(self, other: PredicateExpression) -> Join:
        return Join(operator=LogicalOperator.AND, operands=(self, other))

    def __or__(self, other: PredicateExpression) -> Join:
        return Join(operator=LogicalOperator.OR, operands=(self, other))

    def __invert__(self) -> Join:
        return Join(operator=LogicalOperator.NOT, operands=(self,))

    def __bool__(self) -> bool:
        raise TypeError(self.INVALID_BOOL)


class Join(PredicateExpression):
    """A boolean combination of predicates."""

    MIN_OR: ClassVar[int] = 2
    NOT_ERROR: ClassVar[str] = "'not' requires exactly one operand"
    MIN_ERROR: ClassVar[str] = "'%s' requires at least two operands"

    operands: tuple[Predicate, ...]
    operator: LogicalOperator = LogicalOperator.AND
    kind: Literal["join"] = "join"

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this boolean expression using the given compiler."""
        return compiler.compile_join(self)

    @field_validator(PredicateExpression.OPERATOR, mode="before")
    @classmethod
    def _normalize_join(cls, operator: Any) -> LogicalOperator:
        """Normalize the logical join operator."""
        return LogicalOperator.AND if operator is None else LogicalOperator(operator)

    @model_validator(mode="after")
    def validate_operands(self) -> Self:
        """Reject arities the logical operator cannot express."""
        if self.operator == LogicalOperator.NOT and len(self.operands) != 1:
            raise ValueError(self.NOT_ERROR)

        if (
            self.operator in {LogicalOperator.AND, LogicalOperator.OR}
            and len(self.operands) < self.MIN_OR
        ):
            msg = self.MIN_ERROR % self.operator
            raise ValueError(msg)

        return self


class ColumnClause(Expr):  # pylint: disable=abstract-method
    """A clause that applies to a single column.

    An intermediate base -- concrete clauses below supply ``compile``.
    """

    COLUMN: ClassVar[str] = "column"

    # Widened from ``Column`` so a reduced value can be compared to a literal:
    # ``mean(X) > 5`` is a comparison whose left side is an aggregation, and
    # reducing after comparing would answer a different question.
    column: Projection | None = None
    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)


class Where(ColumnClause, PredicateExpression):
    """A comparison between a column and a literal value.

    The left side is a value-producing expression -- a column, an aggregation
    of one, or an alias. The right side is always a literal. Column-to-column
    comparisons remain an additive change: a ``BinaryOp`` node can join
    :data:`Predicate` later without altering this class.
    """

    VALUE: ClassVar[str] = "value"
    ANY: ClassVar[str] = "*"
    N_BETWEEN: ClassVar[int] = 2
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
    kind: Literal["where"] = "where"

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this comparison using the given compiler."""
        return compiler.compile_where(self)

    @classmethod
    def is_noop_value(cls, value: Any) -> bool:
        """Return whether ``value`` leaves a predicate unconstrained.

        ``None`` and the ``"*"`` wildcard both mean "do not filter on this".
        The string check is load-bearing: an array-valued operand compares
        elementwise, and the result of that has no truth value.
        """
        return value is None or (isinstance(value, str) and value == cls.ANY)

    def is_noop(self, value: Any | None = None) -> bool:
        """Return whether this predicate leaves the query unconstrained."""
        return self.is_noop_value(self.value if value is None else value)

    @classmethod
    def _resolve_operator(
        cls, operator: str | Operator | None, value: Any
    ) -> tuple[Operator, Any]:
        """Canonicalize the operator/value pair.

        A bare sequence implies ``IN``; ``IN`` with a scalar wraps it; ``EQ``
        with a one-item sequence unwraps it.
        """
        if operator is None and _is_seq(value):
            return Operator.IN, value
        #
        operator = Operator.EQ if operator is None else Operator(operator)
        if (
            operator in (Operator.IN, Operator.NOT_IN)
            and not cls.is_noop_value(value)
            and not _is_seq(value)
        ):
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
            out.get(PredicateExpression.OPERATOR), out.get(Where.VALUE)
        )
        out.update(value=value, operator=operator)
        return out

    @staticmethod
    def _is_between_invalid(operator: Operator, value: Sequence[Number]) -> bool:
        """Return whether the value is invalid for a BETWEEN operator."""
        return operator == Operator.BETWEEN and (
            not _is_seq(value)
            or len(value) != Where.N_BETWEEN
            or not all(isinstance(v, Number) for v in value)
        )

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """Validate the value against the operator's arity and type."""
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
    kind: Literal["agg"] = "agg"

    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this aggregation using the given compiler."""
        return compiler.compile_agg(self)


class Select(Expr):
    """The relational root: a projection, an optional filter, and grouping.

    Also the entry point for the loose grammar users write. The ``parse``
    methods below build this node and its fields, which is why they live here
    rather than on the user-facing facade: the clause is *which method you
    call*, so none of them needs to be told which part of a plan it is filling.
    """

    #: Clause names the loose keyword form accepts. Two are spellings rather
    #: than fields: ``column`` for ``columns``, and ``groups`` for a second
    #: filter. Stated here so callers splitting a flat configuration ask this
    #: node what belongs to it instead of re-listing the vocabulary.
    CLAUSE_KEYS: ClassVar[tuple[str, ...]] = (
        "column",
        "columns",
        "where",
        "groups",
        "groupby",
    )

    columns: tuple[Projection, ...] = ()
    where: Predicate | None = None
    groupby: tuple[Column, ...] = ()
    kind: Literal["select"] = "select"

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this selection using the given compiler."""
        return compiler.compile_select(self)

    @classmethod
    def parse(cls, obj: Any) -> Select:
        """Build a whole plan from loose input.

        Reads the clause keys in :data:`CLAUSE_KEYS`, then treats whatever is
        left as describing one column inline -- ``{"field": "gene",
        "table_key": "var"}``. ``groups`` is a second filter, AND-ed into
        ``where``, because element requests and plotting entry points supply
        the two separately.

        Examples:
            >>> Select.parse({"column": "phenotype", "groups": {"a": 1}}).columns
            (Column(field='phenotype', ...),)
            >>> Select.parse("phenotype").where.is_noop()
            True
        """
        if isinstance(obj, Select):
            return obj
        if not isinstance(obj, Mapping):
            # A bare field name, predicate, or sequence of them.
            return cls(where=cls.parse_where(obj))
        #
        config = dict(obj)
        raw_columns = config.pop("column", None)
        if raw_columns is None:
            raw_columns = config.pop("columns", None)
        #
        columns = cls.parse_columns(raw_columns)
        groupby = cls.parse_groupby(config.pop("groupby", None))
        select_where = cls.parse_where(config.pop("where", None))
        groups = cls.parse_where(config.pop("groups", None))
        #
        if select_where is not None and groups is not None:
            select_where = select_where & groups
        elif groups is not None:
            select_where = groups
        #
        # Whatever is left describes a single column inline.
        if config and not columns:
            columns = cls.parse_columns(config)
        #
        return cls(columns=columns, where=select_where, groupby=groupby)

    @classmethod
    def parse_where(cls, obj: Any) -> Predicate | None:
        """Build a filter from loose input.

        Args:
            obj: ``None``, a field name, a built predicate, a mapping of field
                names to values or configuration mappings, a flat
                ``{"field": ..., "value": ...}`` mapping, an
                ``{"and"|"or"|"not"|"xor": ...}`` grouping, or a sequence of
                any of those. Sequences combine with OR; sibling keys in one
                mapping combine with AND.

        Returns:
            The predicate, or ``None`` when the input constrains nothing.

        Raises:
            TypeError: If an entry is not a string, mapping, or sequence.
            ValueError: If a nested ``field`` contradicts the key naming it.

        Examples:
            >>> Select.parse_where("phenotype").is_noop()
            True
            >>> Select.parse_where({"phenotype": ["CD8", "Treg"]}).operator
            <Operator.IN: 'isin'>
            >>> Select.parse_where([{"a": 1}, {"b": 2}]).operator
            <LogicalOperator.OR: 'or'>
        """
        return _walk(obj, _Filter)

    @classmethod
    def parse_columns(cls, obj: Any) -> tuple[Projection, ...]:
        """Build a projection list from loose input.

        Accepts the same shapes as :meth:`parse_where`, but reads each entry as
        addressing a column rather than constraining one -- ``{"gene": {...}}``
        configures ``gene`` instead of filtering it.

        Returns:
            The projections, empty when the input names nothing.

        Examples:
            >>> Select.parse_columns("phenotype")
            (Column(field='phenotype', ...),)
            >>> Select.parse_columns(None)
            ()
        """
        return _walk(obj, _Projection)

    @classmethod
    def parse_groupby(cls, obj: Any) -> tuple[Column, ...]:
        """Build a grouping list from loose input.

        Reads entries exactly as :meth:`parse_columns` does; the two differ
        only in which clause they take from an already-built plan.
        """
        return _walk(obj, _Grouping)


#: Anything that evaluates to a boolean mask.
Predicate = Annotated[Where | Join | Agg, Field(discriminator="kind")]

#: Anything that can appear in a projection list.
Projection = Annotated[Column | Agg | Alias, Field(discriminator="kind")]

#: Every node in the tree.
Expression = Annotated[
    Column | Alias | Where | Join | Agg | Select, Field(discriminator="kind")
]

for _model in (Alias, Join, Where, Agg, Select):
    _model.model_rebuild()

#: Keys a loose mapping may use to configure a node rather than name a field.
CONFIG_KEYS = (
    Column.config_keys() | (Where.config_keys() - {Column.COLUMN}) | {ValueExpression.AGG}
)

TYPE_ERROR = (
    "Query entries must be a string, mapping, or list/tuple of strings or mappings; got %s."
)


class _Clause:
    """What a filter and a projection share when reading loose input.

    Only the common behaviour lives here; :class:`_Filter` and
    :class:`_Projection` supply the rest. Every branch of :func:`_walk` is
    written once and defers the positional decisions to one of them, so a shape
    cannot be handled in one position and quietly forgotten in the other.
    """

    #: What this position yields when the input names nothing.
    EMPTY: ClassVar[Any] = None

    #: The base shared by every node legal in this position.
    ACCEPTS: ClassVar[type[Expr]] = Expr

    #: Returned by :func:`_logical_group` for a mapping that is not a grouping,
    #: which a bare ``None`` cannot express -- a grouping is allowed to
    #: constrain nothing. One object shared by both positions, so the identity
    #: check holds whichever clause produced it.
    NOT_A_GROUP: ClassVar[Any] = object()

    @classmethod
    def accept(cls, node: Expr) -> Any:
        """Place an already-built node, rejecting one this position cannot use."""
        if not isinstance(node, cls.ACCEPTS):
            raise TypeError(TYPE_ERROR % type(node).__name__)
        return node


class _Filter(_Clause):
    """Predicate position: entries compare, siblings AND, alternatives OR."""

    EMPTY: ClassVar[Any] = None
    ACCEPTS: ClassVar[type[Expr]] = PredicateExpression

    @classmethod
    def build(cls, field=None, config=None, context=None) -> Where:
        """Build one comparison."""
        return where(Entry(field, config or {}, context or {}))

    @classmethod
    def accept(cls, node: Expr) -> Predicate:
        """Place a built node, reading a bare column as an unconstrained filter."""
        if isinstance(node, Column):
            # A bare column names a field without constraining it.
            return Where(column=node, value=None)
        return super().accept(node)

    @classmethod
    def entry(cls, field: str, value: Any, context: Mapping[str, Any]) -> Predicate:
        """Expand one entry, whose value may configure, compare, or already be built."""
        # Checked before the rejection below because an ``Agg`` is a predicate
        # in its own right, while a bare ``Column`` or ``Alias`` is not.
        if isinstance(value, PredicateExpression):
            return value
        if isinstance(value, Expr):
            raise TypeError(TYPE_ERROR % type(value).__name__)
        #
        config = value if isinstance(value, Mapping) else {Where.VALUE: value}
        return cls.build(field, config, context)

    @classmethod
    def combine(cls, operator: LogicalOperator, operands: tuple[Any, ...]) -> Predicate | None:
        """Join the operands, collapsing the degenerate arities."""
        return join(operator, operands)

    @classmethod
    def from_select(cls, plan: Select) -> Predicate | None:
        """Take the plan's filter."""
        return plan.where


class _Projection(_Clause):
    """Projection position: entries address a column, results concatenate."""

    EMPTY: ClassVar[Any] = ()
    ACCEPTS: ClassVar[type[Expr]] = ValueExpression

    @classmethod
    def build(cls, field=None, config=None, context=None) -> tuple[Projection, ...]:
        """Build one projected column or reduction."""
        return (ValueExpression.from_entry(Entry(field, config or {}, context or {})),)

    @classmethod
    def accept(cls, node: Expr) -> tuple[Projection, ...]:
        """Place a built node as a one-item projection list."""
        return (super().accept(node),)

    @classmethod
    def entry(
        cls, field: str, value: Any, context: Mapping[str, Any]
    ) -> tuple[Projection, ...]:
        """Expand one entry, whose value configures the column rather than filtering it."""
        if isinstance(value, Expr):
            return cls.accept(value)
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(TYPE_ERROR % type(value).__name__)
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
    """Grouping position: addresses columns exactly as a projection does.

    Separate only so a plan handed to ``groupby=`` contributes its grouping
    rather than its projection.
    """

    @classmethod
    def from_select(cls, plan: Select) -> tuple[Column, ...]:
        """Take the plan's grouping columns."""
        return plan.groupby


def _logical_group(obj: Mapping[str, Any], clause: type[_Filter | _Projection]) -> Any:
    """Read a single-key mapping as an ``and``/``or``/``not``/``xor`` grouping.

    A single logical key is always read as a grouping, so a column literally
    named ``and`` must be addressed through the flat ``{"field": "and"}`` form.
    """
    if len(obj) != 1:
        return clause.NOT_A_GROUP
    #
    ((key, content),) = obj.items()
    operator = LogicalOperator.islogical(key)
    if operator is None:
        return clause.NOT_A_GROUP
    #
    # ``not`` inverts its content as a whole, so a sequence beneath it is one
    # alternation to negate rather than several operands to reject apart.
    if operator == LogicalOperator.NOT:
        return clause.combine(operator, (_walk(content, clause),))
    #
    items = content if _is_seq(content) else [content]
    return clause.combine(operator, tuple(_walk(item, clause) for item in items))


def _walk_mapping(obj: Mapping[str, Any], clause: type[_Filter | _Projection]) -> Any:
    """Normalize a non-empty mapping, which is the ambiguous case.

    A mapping either groups predicates, configures one node, or names several
    fields. The three are told apart by their keys: a lone logical key groups,
    keys drawn entirely from :data:`CONFIG_KEYS` configure, and anything else
    names a field and takes the configuration keys beside it as shared context.
    """
    grouped = _logical_group(obj, clause)
    if grouped is not clause.NOT_A_GROUP:
        return grouped
    #
    # An explicit ``field`` names the column outright -- the escape hatch for a
    # field whose name collides with a configuration key.
    if Column.FIELD in obj:
        return clause.build(obj[Column.FIELD], obj)
    #
    context = {key: value for key, value in obj.items() if key in CONFIG_KEYS}
    named = {key: value for key, value in obj.items() if key not in context}
    if not named:
        return clause.build(config=context)
    #
    return clause.combine(
        LogicalOperator.AND,
        tuple(clause.entry(field, value, context) for field, value in named.items()),
    )


def _walk(obj: Any, clause: type[_Filter | _Projection]) -> Any:
    """Normalize loose input into the nodes one clause position accepts.

    Every branch keys on the *shape* of the input; what a shape becomes is the
    clause's decision, which is what lets both positions share one traversal.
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
        return clause.combine(LogicalOperator.OR, tuple(_walk(item, clause) for item in obj))
    if not isinstance(obj, Mapping):
        raise TypeError(TYPE_ERROR % type(obj).__name__)
    #
    return _walk_mapping(obj, clause) if obj else clause.EMPTY


def col(
    field: str | None = None,
    layer_name: str | None = None,
    var_column: str | None = None,
    table_name: str | None = None,
    table_key: str | None = None,
    dtype: str | None = None,
    instance_key: str | tuple[str, str] | None = None,
    namespace: str | None = None,
) -> Column:
    """Create a column expression."""
    return Column(
        field=field,
        layer_name=layer_name,
        var_column=var_column,
        table_name=table_name,
        table_key=table_key,
        dtype=dtype,
        instance_key=instance_key,
        namespace=namespace,
    )


def where(
    field: str | Entry | None = None,
    value: Any = None,
    operator: str | None = None,
    **kwargs,
) -> Where:
    """Create a comparison expression.

    ``field`` may be an :class:`Entry` carrying the field name alongside the
    keys shared with its siblings, in which case it supplies its own ``value``
    and ``operator`` and the arguments of those names are the fallbacks.
    """
    entry = field if isinstance(field, Entry) else Entry(field, kwargs)
    settings = entry.merged
    #
    return Where(
        column=ValueExpression.from_entry(entry),
        operator=settings.get(PredicateExpression.OPERATOR, operator),
        value=settings.get(Where.VALUE, value),
    )


def agg(field: str | None, operator: str, **kwargs) -> Agg:
    """Create an aggregation expression."""
    return Agg(column=col(field=field, **kwargs), operator=operator)


def join(operator: LogicalOperator, operands: tuple[Predicate, ...]) -> Predicate | None:
    """Combine operands, collapsing the degenerate cases.

    A one-operand AND or OR is just that operand, and building one would fail
    the arity check on :class:`~sidus.tools.query._expr.Join`.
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
    value: Any | Where = None,
    operator: str | Operator | None = None,
    agg: str | AggregateOperator | Agg | None = None,  # pylint: disable=redefined-outer-name
    groupby: tuple[Column, ...] = (),
    **kwargs,
) -> Select:
    """Create a selection expression over one column.

    The aggregation, when given, becomes the projected column rather than a
    separate field -- ``SELECT mean(x)`` rather than ``SELECT x`` plus an
    aggregation flag.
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
