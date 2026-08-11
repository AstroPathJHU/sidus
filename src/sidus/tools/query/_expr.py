"""Backend-neutral expression IR (Intermediate Representation) for the query module.

This module defines the query expression tree. It knows nothing about how
an expression is evaluated, that is performed in the :mod:`~.backends`. The IR
should remain free of storage dependencies to allow a second backend, such as
an SQL compiler, to consume the same tree.

Nodes carry a ``kind`` discriminator so a tree round-trips through
``model_dump()`` / ``model_validate()`` with its concrete node types
intact. The discriminator is what a compiler dispatches on. Compilation is
performed by a compiler, see :mod:`~._compiler`.

The nodes are the vocabulary for queries. :class:`~._ParseQueryInput` normalizes
raw query input (referred to as "raw grammar") into these nodes. This allows
users to write queries using the programmatic constructors in :mod:`~.dsl` or as basic
strings, mappings, or lists. The nodes themselves only contain the
normalization each node owes itself. For example, :class:`~.Where` canonicalizes its
operator and value, then folds a flattened configuration
into a :class:`~.Column`, and :meth:`~.Select` moves a column-level
condition out of the projection and into the filter.

Every node is frozen and forbids unknown keys, so a validated tree is a value:
it can be shared and compared for equality without a defensive copy, and a
misspelled key is an error rather than a silently ignored one.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from numbers import Number
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticUndefinedType

from sidus.logging.exceptions._base_exceptions import OperationInputError, SidusValueError
from sidus.shared._constants import QueryCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.shared._enums import BaseStrEnum
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.utils._utils import _is_seq


class Expr(BaseModel):
    """Base class for query expressions.

    Every node in a plan is an ``Expr``: frozen, forbidding unknown keys, and
    accepting either a field's own name or its validation alias. Subclasses add
    a ``kind`` discriminator, which is what reconstructs the concrete node on
    the far side of a serialization boundary and what a compiler dispatches on.

    This base owns only what holds for any node -- naming it
    (:meth:`~.Expr.alias`), walking it (:meth:`~.Expr.walk` and
    :meth:`~.Expr.iter_columns`).
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_by_alias=True,
        validate_by_name=True,
    )

    def alias(self, name: str) -> Alias:
        """Return this expression bound to an output ``name``.

        Args:
            name: The name the expression is projected under.

        Returns:
            An :class:`~.Alias` wrapping this expression.
        """
        return Alias(expression=self, name=name)

    def walk(self) -> Iterator[Expr]:
        """Yield this expression and every sub-expression, depth-first.

        A node is yielded before its children, and a field holding a tuple of
        expressions is traversed in order, so a whole plan is reachable from its
        root. Fields holding anything other than an expression -- a literal
        value, an operator, the discriminator -- are skipped.

        Yields:
            This expression first, then each descendant.
        """
        yield self
        for name in list(type(self).model_fields):  # pylint: disable=not-an-iterable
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

    The mirror of :class:`~.PredicateExpression`: the two bases state what a
    node *does*, so a node may be both -- :class:`~.Agg` has a value to select
    and a mask to filter on.

    Being the base of everything projectable, it also owns
    :meth:`~.ValueExpression.from_entry`, which decides which of its subclasses
    a single raw entry describes.
    """

    @classmethod
    def from_entry(
        cls,
        column: str | Projection | None = None,
        reduction: str | AggregateOperator | Agg | None = None,
        **kwargs,
    ) -> Projection:
        """Build the projection one raw ``field -> config`` entry describes.

        One entry may name a bare column, a column plus the coordinates that
        locate it, or a reduction over either. The rules, in order: a reduction
        given as a built :class:`~.Agg` is returned unchanged; an already-built
        value expression given as ``column`` is used as-is, and the remaining
        keywords are dropped; otherwise the keywords become the column's
        coordinates and ``column`` supplies its name.

        Args:
            column: The column's name, or an already-built value expression --
                a :class:`~.Column`, an :class:`~.Agg`, or an
                :class:`~.Alias`.
            reduction: The reduction to apply, as an
                :class:`~.AggregateOperator`, one of its values, or an
                already-built :class:`~.Agg`. Falls back to the ``agg`` keyword
                when not given, which is the spelling the raw grammar uses.
            **kwargs: The remaining column coordinates -- ``table_key``,
                ``layer_name``, and the rest of :class:`~.Column`'s fields.

        Returns:
            An :class:`~.Agg` when a reduction was given, otherwise a
            :class:`~.Column`, or the value expression that was passed in.

        Examples:
            >>> ValueExpression.from_entry("gene").field
            'gene'
            >>> ValueExpression.from_entry("gene", table_key="var").table_key
            'var'
            >>> ValueExpression.from_entry("gene", "mean").operator
            <AggregateOperator.MEAN: 'mean'>
            >>> ValueExpression.from_entry("gene", agg="any").operator
            <AggregateOperator.ANY: 'any'>
        """
        if reduction is None:
            reduction = kwargs.pop(QueryCONST.AGG, None)
        if isinstance(reduction, Agg):
            return reduction
        #
        if not isinstance(column, cls):
            kwargs.update(name=column)
            column = Column.model_validate(kwargs)
        #
        if reduction is None:
            return column
        return Agg(column=column, operator=AggregateOperator(reduction))


class _ClauseT(BaseStrEnum):
    """The types of clauses in a query.

    These are the different 'kinds' of clauses that can appear in a query.
    The :class:`~._SelectClauseT` enum is used to represent the different
    types of clauses as they appear in a select statement.
    """

    SELECT = "select"
    WHERE = "where"
    COLUMN = "column"
    ALIAS = "alias"
    AGG = "agg"
    JOIN = "join"


class _SelectClauseT(BaseStrEnum):
    """The types of clauses in a select statement.

    The values double as the :class:`~.Select` field each clause fills, so a
    parser can route a clause by its member alone. ``SELECT`` and ``ORDERBY``
    are reserved for future clauses.
    """

    SELECT = "select"
    WHERE = "where"
    COLUMN = "column"
    GROUPBY = "groupby"
    ORDERBY = "orderby"


class Alias(ValueExpression):
    """An expression bound to an output name.

    An alias supplies the output name a projection is read under, which lets
    two reductions over the same column sit side by side. The wrapped
    expression may be any member of :data:`~.Expression`, so a predicate is
    nameable alongside a value.

    Args:
        expression: The expression being named.
        name: The output name to project it under.
        kind: The node discriminator, ``"alias"``.
    """

    expression: Expression
    name: str
    kind: Literal[_ClauseT.ALIAS] = _ClauseT.ALIAS


class Column(ValueExpression):
    """A reference to a column of data.

    The fields describe *where* the data lives in the abstract; resolving that
    description against a concrete store is a backend concern. Pair a column
    with a :class:`~.Where` to constrain it.

    ``field`` also validates from the alias ``name``, which is the spelling the
    raw grammar uses when an entry is keyed by the field it addresses. Giving
    both is accepted while they agree.

    Args:
        field: The name the column addresses, or ``None`` for a column named
            only by its other fields, such as a whole layer.
        var_column: The ``var`` column that identifies ``field``, when the
            feature is named by something other than its index.
        obs_column: The ``obs`` column that identifies ``field``, when the
            feature is named by something other than its index.
        layer_name: The layer to read values from instead of the primary matrix.
        table_key: The container holding the field -- ``"obs"``, ``"var"``,
            ``"obsm"`` and so on. Resolved from the table when omitted.
        table_name: The table the column resolves against.
        dtype: The table's :term:`datatype_key` to require, matched via
            :func:`~.get_sidus_keys`; used to determine whether the column applies to
            a table if given.
        instance_key: The column, or pair of columns, joining this table to the
            element it annotates.
        namespace: A backend-specific namespace for the column to resolve
            against.
        kind: The node discriminator, ``"column"``.
    """

    FIELD_CONFLICT: ClassVar[str] = (
        "Query received both a named '%s' and an alias with different values: '%s' and '%s'."
    )
    """Message raised when the ``name`` alias and ``field`` disagree."""

    MISSING_KEY_MSG: ClassVar[str] = (
        "Malformed lookup for: field: '%s', id_column: '%s', layer_name: '%s', "
        "table_key: '%s'. Setting all 'None' is only valid as a reference to the "
        "raw data representation, which should be specified as a 'layers' table_key."
    )
    """Message raised when the coordinates address nothing resolvable."""

    field: str | None = Field(default=None, validation_alias="name")
    id_column: str | None = Field(
        default=None, validation_alias=AliasChoices("var_column", "obs_column")
    )
    layer_name: str | None = None
    table_key: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    namespace: str | None = None

    kind: Literal[_ClauseT.COLUMN] = _ClauseT.COLUMN

    @model_validator(mode="before")
    @classmethod
    def _validate_mapping(cls, data: Any) -> Any:
        """Fold the ``name`` alias into ``field`` before field validation.

        Mappings only; anything else -- an already-built column, for instance --
        passes straight through.

        Raises:
            ValidationError: If the ``name`` and ``field`` keys disagree. The
                underlying raise is a ``SidusValueError``, which pydantic wraps
                because it derives from ``ValueError``.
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

        The coordinates are read in order. A ``id_column`` wins while the
        column is addressed at ``var`` or at no container, because it renames
        what ``field`` addresses. A column holding only a ``layer_name`` is a
        whole layer and names itself by that layer, while the primary matrix
        resolves to ``None`` so a backend reads ``A.X``. Everything else
        resolves to ``field``.

        Returns:
            The ``var`` column, the layer name, or the field, whichever the
            coordinates elect, and ``None`` for the primary matrix.

        Raises:
            SidusValueError: If the coordinates address nothing, naming
                ``field``, ``id_column``, ``layer_name`` and ``table_key`` in
                the message.

        Examples:
            >>> Column(field="ENSG1", var_column="gene_id").column_key
            'gene_id'
            >>> Column(field="score", table_key="obs").column_key
            'score'
            >>> Column(layer_name="raw", table_key="layers").column_key
            'raw'
            >>> Column(layer_name="X", table_key="layers").column_key is None
            True
        """
        # pylint: disable=unsupported-membership-test
        if self.id_column is not None and (
            self.table_key is None or any(v in self.table_key for v in AnnDataCONST.AXES)
        ):
            return self.id_column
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
        err_params = (self.field, self.id_column, self.layer_name, self.table_key)
        raise SidusValueError(self.MISSING_KEY_MSG, err_params)


class PredicateExpression(Expr):
    """An expression that evaluates to a boolean mask.

    The mirror of :class:`~.ValueExpression`: the two bases state what a node
    *does*, so a node may be both. An intermediate base only -- compilation
    should be dispatched on ``kind`` by the compiler.
    """

    INVALID_BOOL: ClassVar[str] = "Use &, |, and ~ with predicates."
    """Message raised when a predicate is truth-tested."""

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
    """A clause that owns a column, and the flat configuration that builds one.

    :class:`~.Where` and :class:`~.Agg` both take a column beside their own
    fields, and both accept that column nested (``{"column": {...}}``) or
    flattened alongside them (``{"field": "gene", "table_key": "var"}``).
    Folding the flat form into a nested :class:`~.Column` happens once, here, so
    both clauses read it the same way.
    """

    OVERLAPPING_FIELDS: ClassVar[str] = (
        "Cannot specify a field in both a 'column' mapping and in "
        "the flattened fields for clauses. Got column:%r and flattened "
        "fields:%r"
    )
    """Message raised when a coordinate is given both nested and flattened."""

    column: Expression | None = None

    @classmethod
    def _get_column(cls, out: dict[str, Any]) -> dict[str, Any] | Agg:
        """Fold this clause's flattened column fields into one column mapping.

        Every key that is not one of the clause's own fields is a column
        coordinate. A ``column`` given as a string is read as its field name.

        Args:
            out: The clause's raw input mapping. ``agg`` and ``column`` are
                popped from it, so the caller sees only its own remaining keys.

        Returns:
            The column mapping, ready to validate, or an :class:`~.Agg` -- the
            one passed in as ``agg``, or one built around this column when
            ``agg`` names a reduction.

        Raises:
            SidusValueError: If the same coordinate is given both inside the
                ``column`` mapping and flattened beside it.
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
        column_data = {k: v for k, v in out.items() if k not in list(cls.model_fields)}
        #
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
        """Extract the column from the input clause dictionary.

        Args:
            out: The clause's raw input mapping.

        Returns:
            The clause's own keys, with ``column`` holding the folded column
            mapping or the :class:`~.Agg` that replaced it.
        """
        column = cls._get_column(out)
        out = {k: v for k, v in out.items() if k in list(cls.model_fields)}
        out.update(column=column)
        return out


class Where(_ColumnClause, PredicateExpression):
    """A comparison between a column and a literal value.

    The left side is a value-producing expression, a column, an aggregation
    of one, or an alias. The right side is always a literal. Column-to-column
    comparisons remain an additive change: a :class:`~.Join` node can join
    :data:`~.Predicate` later without altering this class.

    The operator and value are canonicalized on construction, so one comparison
    written three ways validates to one node: a bare sequence implies ``isin``,
    ``isin`` with a scalar wraps it, and ``eq`` with a one-item sequence unwraps
    it. A no-op is exempt from all of that, and from the arity checks, because
    it constrains nothing. The column may be given nested or flattened beside
    these fields.

    Args:
        column: The value expression being compared.
        value: The literal to compare against. ``None`` and the ``"*"``
            wildcard both mean "do not filter on this".
        operator: The comparison to apply, defaulting to ``eq`` -- or to
            ``isin`` when ``value`` is a sequence and no operator was given.
        kind: The node discriminator, ``"where"``.

    Examples:
        >>> Where(value=["CD8"]).operator
        <Operator.IN: 'isin'>
        >>> Where(value="CD8", operator="in").value
        ['CD8']
        >>> Where(value=["CD8"], operator="eq").value
        'CD8'
        >>> Where(value="*", operator="in").value
        '*'
    """

    NUMERICAL_OPS: ClassVar[set[Operator]] = {
        Operator.GT,
        Operator.LT,
        Operator.GE,
        Operator.LE,
        Operator.BITWISE_AND,
        Operator.BITWISE_OR,
    }
    """Operators whose value must be a single number.

    ``between`` takes a sequence of exactly two numbers.
    """
    SINGULAR_OPS: ClassVar[set[Operator]] = {Operator.EQ, Operator.NE} | NUMERICAL_OPS
    """Operators that require a single value.

    This includes equality and inequality operators, as well as numerical operators.
    """
    SEQUENCE_OPS: ClassVar[set[Operator]] = {Operator.IN, Operator.NOT_IN}

    column: Projection | None = None
    value: Any = None
    operator: Operator = Operator.EQ
    kind: Literal[_ClauseT.WHERE] = _ClauseT.WHERE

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
        """Coerce the operator and value pair when it is not explicitly given.

        A bare sequence implies ``isin``; ``isin``/``not_in`` with a scalar wraps
        it; ``eq``/``ne`` with a one-item sequence unwraps it. A no-op value is
        carried through as it was given, so the ``"*"`` wildcard keeps meaning
        "do not filter on this". This runs on the raw mapping before validation,
        so the no-op test is inlined here.

        Args:
            out: The clause's raw input mapping. ``operator`` and ``value`` are
                popped from it.

        Returns:
            The resolved operator and the value it should carry.
        """
        operator = out.pop(QueryCONST.OPERATOR, None)
        value = out.pop(QueryCONST.VALUE, None)
        #
        if operator is None and _is_seq(value):
            return Operator.IN, value
        #
        operator = Operator.EQ if operator is None else Operator(operator)
        is_noop = value is None or (isinstance(value, str) and value == QueryCONST.ANY)
        if operator in cls.SEQUENCE_OPS and not is_noop and not _is_seq(value):
            return operator, [value]
        if operator in cls.SINGULAR_OPS and _is_seq(value) and len(value) == 1:
            return operator, value[0]
        return operator, value

    @model_validator(mode="before")
    @classmethod
    def _normalize_where(cls, data: Any) -> Any:
        """Canonicalize the operator and value before field validation.

        Mappings only; an already-built node passes straight through.
        """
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
    def _is_between_invalid(operator: Operator, value: Any) -> bool:
        """Return whether the value is invalid for a BETWEEN operator.

        Args:
            operator: The comparison being applied.
            value: The literal it was given.

        Returns:
            ``True`` if the operator is ``between`` and the value is not a
            sequence of exactly two numbers.
        """
        return operator == Operator.BETWEEN and (
            not _is_seq(value)
            or len(value) != QueryCONST.N_BETWEEN
            or not all(isinstance(v, Number) for v in value)
        )

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """Validate the value against the operator's arity and type.

        A no-op is exempt: it constrains nothing, so there is no shape to check.

        Raises:
            ValidationError: If the value does not fit the operator -- a
                sequence for ``eq``/``ne``, a non-number for a numerical
                operator, or anything but a two-number sequence for ``between``.
                The underlying raise is an ``OperationInputError``, which
                pydantic wraps because it derives from ``ValueError``.
        """
        if self.is_noop():
            return self
        #
        if (
            (self.operator in Where.SINGULAR_OPS and _is_seq(self.value))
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

    Args:
        column: The expression being reduced. May be given nested or flattened
            beside these fields.
        operator: The reduction to apply.
        kind: The node discriminator, ``"agg"``.
    """

    column: Expression | None = None
    operator: AggregateOperator
    kind: Literal[_ClauseT.AGG] = _ClauseT.AGG

    @model_validator(mode="before")
    @classmethod
    def _canonicalize_agg(cls, data: Any) -> Any:
        """Fold a flattened column configuration into ``column``.

        Mappings only; an already-built node passes straight through.
        """
        if not isinstance(data, Mapping):
            return data
        return cls._resolve_column(dict(data))


class Join(PredicateExpression):
    """A boolean combination of predicates.

    The tree is explicit, so ``a & b & c`` nests joins and a backend is free to
    fold them. Arity belongs to the operator and is checked at construction, so
    a malformed grouping fails while the plan is built: ``not`` takes exactly
    one operand, and ``and``/``or`` take at least two.

    A caller assembling a clause from an unknown number of predicates should use
    :meth:`~.Join.safe_join`, which absorbs the arities this class refuses.

    Args:
        operands: The predicates being combined, in order.
        operator: The connective, defaulting to ``and``. ``None`` is read as
            ``and`` as well.
        kind: The node discriminator, ``"join"``.
    """

    MIN_OR: ClassVar[int] = 2
    """The fewest operands ``and`` and ``or`` accept."""

    NOT_ERROR: ClassVar[str] = "'not' requires exactly one operand"
    MIN_ERROR: ClassVar[str] = "'%s' requires at least two operands"

    operands: tuple[Predicate, ...]
    operator: LogicalOperator = LogicalOperator.AND
    kind: Literal[_ClauseT.JOIN] = _ClauseT.JOIN

    @field_validator(QueryCONST.OPERATOR, mode="before")
    @classmethod
    def _normalize_join(cls, operator: Any) -> LogicalOperator:
        """Normalize the logical join operator.

        Args:
            operator: A member, one of its values or aliases, or ``None``.

        Returns:
            The matching member, or ``and`` when ``operator`` is ``None``.
        """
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
        cls,
        operands: Predicate | Sequence[Predicate | None] | None,
        operator: LogicalOperator | str = LogicalOperator.AND,
    ) -> Predicate | None:
        """Join the operands, collapsing the arities a :class:`~.Join` refuses.

        A caller assembling a filter learns how many predicates survive only as
        it goes -- a no-op branch may drop out, or a mapping may turn out to
        hold a single entry. This absorbs those cases: an empty set of operands
        gives ``None``, and a single operand is returned as itself. ``not`` is
        unary, so it always yields a join.

        Args:
            operands: The predicates to combine. A bare predicate is accepted as
                well as a tuple or list, and ``None`` entries are dropped.
            operator: The connective, as a member or one of its values or
                aliases.

        Returns:
            The join, the single surviving operand, or ``None`` when none
            survive.

        Examples:
            >>> Join.safe_join(()) is None
            True
            >>> only = Where(field="a", value=1)
            >>> Join.safe_join((only,)) is only
            True
            >>> Join.safe_join((only, None)) is only
            True
            >>> Join.safe_join((only,), "not").operator
            <LogicalOperator.NOT: 'not'>
        """
        operands = operands if isinstance(operands, tuple | list) else (operands,)
        #
        operands = tuple(operand for operand in operands if operand is not None)
        if not operands:
            return None
        if len(operands) == 1 and LogicalOperator(operator) != LogicalOperator.NOT:
            return operands[0]
        return cls(operator=operator, operands=operands)


class Select(Expr):
    """The relational root; a projection, an optional filter, and grouping.

    These three clauses are the whole of a plan, and everything a query touches
    is reachable from here, which is what :meth:`~.Select.iter_clauses` relies
    on when a table is judged against a query.

    :class:`~._ParseQueryInput` normalizes raw grammar into these clauses, and
    :mod:`~.dsl` builds them programmatically. The normalization this node owns
    is the column split: an entry may both name a column and constrain it, and
    :meth:`~.Select.parse` moves the constraint into the filter so the
    projection holds columns.

    A plan revalidates instances it is handed and may be built from an object's
    attributes, so a plan coming back from another layer is re-checked.

    Args:
        column: The projected expressions, in order.
        where: The filter, or ``None`` for an unfiltered plan.
        groupby: The columns to group by. A grouping column may not carry a
            condition.
        kind: The node discriminator, ``"select"``.
    """

    NODE_INPUT_ERROR: ClassVar[str] = (
        "A '%s' expression cannot be used as a '%s' type clause. Got %s."
    )
    """Message template for an expression that cannot fill its clause."""

    INPUT_TYPE_ERROR: ClassVar[tuple[str, str]] = (
        "Query expression",
        "a string, mapping, or list/tuple of strings or mappings",
    )

    CONFIG_KEYS: ClassVar[frozenset[str]] = (
        frozenset(Column.model_fields)
        | (frozenset(Where.model_fields) - {QueryCONST.COLUMN})
        | {QueryCONST.AGG}
    )
    """The set of valid configuration input keys for a :class:`~.Select`.

    A column's fields, a comparison's own fields, and ``agg``. The ``column``
    key is excluded because it introduces a clause. The parser reads this to
    tell a mapping that *configures* one column from a mapping that *names* columns.
    """

    column: tuple[Projection, ...] = ()
    where: Predicate | None = None
    groupby: tuple[Column, ...] = ()
    kind: Literal[_ClauseT.SELECT] = _ClauseT.SELECT

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @classmethod
    def _columns_from_where(
        cls, clause: _SelectClauseT, data: dict[str, Any]
    ) -> tuple[Any, ...]:
        """Split the columns out of a clause that arrived as comparisons.

        A projection or a grouping may arrive as :class:`~.Where` nodes, because
        one entry -- ``{"phenotype": "CD8"}`` -- both names a column and
        constrains it. The column is what the clause keeps; the constraint
        belongs to the filter. For a projection the surviving constraints are
        AND-ed into the plan's ``where``. A grouping raises on a surviving
        constraint, since it has nowhere to carry one. Unconstrained
        comparisons reduce to their columns in both clauses.

        Args:
            clause: The clause being filled, which decides what happens to a
                surviving constraint.
            data: The plan's raw input mapping, updated in place with the merged
                filter when a projection carried one.

        Returns:
            The clause's columns as a tuple, or the input unchanged when it is
            not made of comparisons.

        Raises:
            ValidationError: If a grouping entry carries a real constraint and
                evaluates to a where clause. Raises a ``SidusValueError`` which
                is propagated as a ``ValidationError`` by ``pydantic``.
        """
        obj = data.get(clause)
        if isinstance(obj, list):
            return tuple(obj)
        if obj is None or (not isinstance(obj, Expr) and not obj):
            return ()
        obj = obj if isinstance(obj, tuple) else (obj,)
        #
        columns = tuple(col.column if isinstance(col, Where) else col for col in obj)
        not_noop = tuple(col for col in obj if isinstance(col, Where) and not col.is_noop())
        #
        if clause == _SelectClauseT.GROUPBY and not_noop:
            base = (_SelectClauseT.WHERE, clause, not_noop)
            raise SidusValueError(Select.NODE_INPUT_ERROR, base)
        #
        if clause == _SelectClauseT.COLUMN and not_noop:
            select_where = data.get(_SelectClauseT.WHERE)
            select_where = Join.safe_join((select_where, Join.safe_join(not_noop)))
            data.update(where=select_where)
        #
        return columns

    @model_validator(mode="before")
    @classmethod
    def parse(cls, obj: Any) -> Any:
        """Normalize a plan's raw input before field validation.

        A column or a grouping given as a comparison is split, the column
        staying in its clause and the constraint moving into ``where``. Strings,
        nested mappings and logical groupings reach this already normalized by
        :class:`~._ParseQueryInput`.

        Args:
            obj: The plan's raw input. A mapping is normalized; pydantic's
                undefined sentinel becomes an empty plan; anything else is
                handed on for ordinary field validation to judge.

        Returns:
            The mapping with ``column`` and ``groupby`` reduced to columns and
            ``where`` carrying any constraint they held.

        Raises:
            SidusTypeError: If a grouping entry carries a real constraint.
        """
        if isinstance(obj, PydanticUndefinedType):
            return {}
        if not isinstance(obj, Mapping):
            return obj
        data = dict(obj)
        #
        groupby = cls._columns_from_where(_SelectClauseT.GROUPBY, data)
        columns = cls._columns_from_where(_SelectClauseT.COLUMN, data)
        data.update(column=columns, groupby=groupby)
        #
        return data

    def iter_clauses(self, attr: str | None = None) -> Iterator[Column]:
        """Yield every column the select statement references.

        Covers columns reached through predicates and grouping as well as the
        projection, so a table is judged against every field the query touches.

        Args:
            attr: When given, yield only columns carrying that attribute.

        Yields:
            Each referenced :class:`~.Column`, in depth-first order. A column
            referenced twice is yielded twice.
        """
        for column in self.iter_columns():
            if attr is None or getattr(column, attr, None) is not None:
                yield column


Predicate = Annotated[Where | Join | Agg, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a bool mask, can be used as a filter or the left side of a comparison."""

Projection = Annotated[Column | Agg | Alias, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a value or a projection of the data."""

Expression = Annotated[
    Column | Alias | Where | Join | Agg, Field(discriminator=QueryCONST.KIND)
]
"""Any expression a clause can own, whether it produces a value or a mask."""

for _model in (Alias, Join, Where, Agg, Select):
    _model.model_rebuild()
