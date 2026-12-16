"""Backend-neutral expression IR (Intermediate Representation) for the query module.

This module defines the query expression tree. It knows nothing about how an expression is
evaluated. The :mod:`~.backends` handle the evaluation. The IR should remain free of storage
dependencies to allow other backends, such as an SQL compiler, to consume it.

Nodes carry a ``kind`` discriminator so a tree round-trips through ``model_dump()``
/ ``model_validate()`` with its concrete node types intact. The discriminator is what
a compiler dispatches on. Compilation is performed by a compiler, see :mod:`~._compiler`.

The nodes are the vocabulary for queries. :class:`~._ParseQueryInput` normalizes raw query
input (referred to as "raw grammar") into these nodes. This allows users to write queries
using the programmatic constructors in :mod:`~sidus.tools._query._dsl` or as basic strings,
mappings, or lists. The nodes themselves only contain the normalization each node owes
itself. For example, :class:`~.Where` canonicalizes its operator and value, then folds a
flattened configuration into a :class:`~.Column`, and :class:`~.Select` moves a
column-level condition out of the projection and into the filter.

Every node is frozen and forbids unknown keys, so a validated tree is a value and it can be
shared and compared for equality without a defensive copy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from numbers import Number
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    InstanceOf,
    PlainSerializer,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticUndefinedType

from sidus.logging.exceptions import (
    OperationInputError,
    QueryPlanShapeError,
    SidusValueError,
)
from sidus.shared._constants import QueryCONST
from sidus.shared._constants.dataconst import DCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools._query._types import (
    AggregateOperator,
    GroupOrder,
    GroupPairing,
    JoinType,
    LogicalOperator,
    Operator,
    _ClauseT,
    _SelectClauseT,
)
from sidus.utils._utils import _is_seq


class Expr(BaseModel):
    """Base class for query expressions.

    Every node in a plan is an ``Expr``. They are all frozen, forbidding unknown keys, and accepting
    either a field's own name or its validation alias. Subclasses add a ``kind``
    discriminator, which is what reconstructs the concrete node on the far side of a
    serialization boundary and what a compiler dispatches on.
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_by_alias=True, validate_by_name=True
    )

    @property
    def bare(self) -> Expression:
        """This node with its aliases stripped; the node itself when it is not an alias."""
        return self

    @property
    def output_label(self) -> str | None:
        """The name this node is read under in query output."""
        return None

    @property
    def base_column(self) -> Column | None:
        """The column this node reads, reached through aliases, reductions, and comparisons."""
        return None

    def alias(self, label: str) -> Alias:
        """Return this expression bound to an output ``label``.

        The label is the name the expression is read under in query output, which lets
        two projections of the same column sit side by side. Any node can be labeled, a
        predicate as well as a value.

        Args:
            label: The name the expression is projected under.

        Examples:
            >>> Column(field="score").alias("s").label
            's'
        """
        return Alias(expression=self, label=label)


class ValueExpression(Expr):
    """An expression that evaluates to a value, so it may be projected.

    The mirror of :class:`~.PredicateExpression`. The two bases state what a node *does*, so
    a node may be both -- :class:`~.Agg` has a value to select and a mask to filter on.
    """

    _PREBUILT_CONFLICT: ClassVar[str] = (
        "Cannot combine a prebuilt '%s' projection with column configuration keys: %s "
        "and reduction: %s."
    )

    @classmethod
    def as_projection(
        cls,
        column: str | Projection | None = None,
        reduction: str | AggregateOperator | None = None,
        **column_fields,
    ) -> Projection:
        """Build the projection one raw ``field -> config`` entry describes.

        Input column may be a field name, with or without additional field input, or a built
        :data:`~.Projection`. If the input is not an :class:`~.Agg` already, a reduction can
        be passed to wrap the column.

        Args:
            column: The column's name, or an already-built value expression.
            reduction: The reduction to apply. Falls back to the ``agg`` keyword when not given,
                which is the spelling the raw grammar uses.
            **column_fields: The remaining column fields (i.e., :class:`~.Column`'s fields).
        """
        if reduction is None:
            reduction = column_fields.pop(QueryCONST.AGG, None)
        #
        if (
            isinstance(column, Mapping)
            or (isinstance(column, Expr) and column_fields)
            or (isinstance(column, Agg) and reduction is not None)
        ):
            fields_conflict = sorted(column_fields)
            column_conflict = column.kind if isinstance(column, Expr) else column
            raise SidusValueError(
                cls._PREBUILT_CONFLICT, column_conflict, fields_conflict, reduction
            )
        #
        if isinstance(column, Agg):
            return column
        #
        if not isinstance(column, Expr):
            column = {QueryCONST.NAME: column}
            merged = {**column, **column_fields}
            merged.setdefault(QueryCONST.KIND, _ClauseT.COLUMN)
            column = Column.model_validate(merged)
        #
        return column if reduction is None else Agg(column=column, operator=reduction)


class Alias(ValueExpression):
    """An expression bound to an output label.

    An alias supplies the output label a projection is read under, which lets two reductions
    over the same column sit side by side. The wrapped expression may be any member of
    :data:`~.Expression`, so a predicate is labeled alongside a value.

    Args:
        expression: The expression being labeled.
        label: The output label to project it under.
        kind: The node discriminator, ``"alias"``.
    """

    expression: Expression
    label: str
    kind: Literal[_ClauseT.ALIAS] = _ClauseT.ALIAS

    @property
    def bare(self) -> Expression:
        """The wrapped expression, reached through nested aliases."""
        return self.expression.bare

    @property
    def output_label(self) -> str:
        """The alias label."""
        return self.label

    @property
    def base_column(self) -> Column | None:
        """The column the wrapped expression reads."""
        return self.expression.base_column


_SLOTS_SHAPE = (
    "Received slots=%r. Slots count from the start of the joined index lists: give a "
    "non-negative int, a sequence of non-negative ints, or a slice with non-negative "
    "bounds and a positive step."
)

_SLICE_MAPPING = (
    "Received slots=%r. Give a slice as a slice, or as a mapping of start, stop, and "
    "step that names no other key."
)


def _slice_from_bounds(value: Any) -> Any:
    """Rebuild a slice serialized as a mapping of its three bounds; pass other values on."""
    if not isinstance(value, Mapping):
        return value
    if set(value) != set(DCONST.SLICE_BOUNDS):
        raise SidusValueError(_SLICE_MAPPING, value)
    return slice(*(value[bound] for bound in DCONST.SLICE_BOUNDS))


def _counts_forward(slots: int | slice | tuple[int, ...]) -> int | slice | tuple[int, ...]:
    """Refuse slots that do not count forward from the start of the index lists."""
    if isinstance(slots, slice):
        ends, steps = (slots.start, slots.stop), (slots.step,)
    else:
        ends, steps = ((slots,) if isinstance(slots, int) else slots), ()
    if not (
        all(end is None or (isinstance(end, int) and end >= 0) for end in ends)
        and all(step is None or (isinstance(step, int) and step > 0) for step in steps)
    ):
        raise SidusValueError(_SLOTS_SHAPE, slots)
    return slots


IndexFields = Annotated[
    tuple[str, ...],
    BeforeValidator(lambda fields: (fields,) if isinstance(fields, str) else fields),
    Field(min_length=1),
]
"""The ragged index fields a read goes through, in order; one field is a tuple of one."""

Slots = Annotated[
    int
    | Annotated[
        InstanceOf[slice],
        BeforeValidator(_slice_from_bounds),
        PlainSerializer(
            lambda value: {bound: getattr(value, bound) for bound in DCONST.SLICE_BOUNDS}
        ),
    ]
    | tuple[int, ...],
    AfterValidator(_counts_forward),
]
"""Positions of joined index lists, counted from their start, as an int, a slice, or a
sequence. A slice serializes as its ``start``, ``stop``, and ``step``."""


class Column(ValueExpression):
    """A reference to a column of data.

    The fields describe *where* the data lives in the abstract; resolving that description
    against a concrete store is a backend concern. Pair a column with a :class:`~.Where` to
    constrain it.

    Args:
        field: The name of the column, or ``None`` when named by its other fields.
        id_column: The column on the opposite axis that identifies ``field``, when the feature
            is named by something other than its index, accepts ``var_column``
            and ``obs_column``.
        layer_name: The layer to read values from instead of the primary matrix.
        table_key: The container holding the field -- ``"obs"``, ``"var"``,
            ``"obsm"`` and so on. Resolved from the table when omitted.
        table_name: The table the column resolves against.
        dtype: The table's :term:`datatype_key` to require.
        instance_key: The table column, or pair of columns, naming the instance each
            table row annotates. On a join's ``right`` column it takes the place of the
            table's declared instance key in binding the table.
        namespace: A backend-specific namespace for the column to resolve against.
        region_key: The table column naming the element each table row annotates. On a
            join's ``right`` column, it overrides the table's spatialdata attribute.
        indexed_by: The ragged integer field, or fields, that ``field`` is read through.
        slots: The positions of the joined index lists to read, counted from their start.
        kind: The node discriminator, ``"column"``.
    """

    _KEY_CONFLICT: ClassVar[str] = (
        "Received non-matching assignment for the input parameter:'%s' and alias:'%s'. "
        "Inputs should either match or one input should be passed: got: '%s' and '%s'."
    )

    _MISSING_KEY_MSG: ClassVar[str] = (
        "Malformed lookup for: field: '%s', id_column: '%s', layer_name: '%s', "
        "table_key: '%s'. Setting all 'None' is only valid as a reference to the "
        "raw data representation, which should be specified as a 'layers' table_key."
    )

    _UNINDEXED_SLOTS: ClassVar[str] = (
        "Received slots=%r without indexed_by. Slots pick positions of the index fields a "
        "column is read through; name those fields with indexed_by."
    )

    field: str | None = Field(default=None, validation_alias=QueryCONST.NAME)
    id_column: str | None = Field(
        default=None,
        validation_alias=AliasChoices(QueryCONST.VAR_COLUMN, QueryCONST.OBS_COLUMN),
    )
    layer_name: str | None = None
    table_key: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    namespace: str | None = None
    region_key: str | None = None
    indexed_by: IndexFields | None = None
    slots: Slots | None = None

    kind: Literal[_ClauseT.COLUMN] = _ClauseT.COLUMN

    @property
    def output_label(self) -> str | None:
        """The field, or :attr:`~.Column.column_key` for a column named by its other fields."""
        return self.field if self.field is not None else self.column_key

    @property
    def base_column(self) -> Column:
        """This column."""
        return self

    @classmethod
    def _validate_aliases(
        cls, data: dict[str, Any], field_name: str, field_alias: str
    ) -> None:
        """Fold ``field_alias`` into ``field_name``, rejecting a disagreement."""
        name = data.pop(field_alias, None)
        field = data.pop(field_name, None)
        #
        if field is not None and name is not None:
            if field != name:
                raise SidusValueError(cls._KEY_CONFLICT, field_name, field_alias, field, name)
            data[field_name] = field
        else:
            data[field_name] = field or name

    @model_validator(mode="before")
    @classmethod
    def _validate_mapping(cls, data: Any) -> Any:
        """Fold the ``name`` and ``id_column`` aliases into their fields.

        ``name`` is the designation the raw grammar records when an entry is keyed by the
        field it addresses; ``var_column`` and ``obs_column`` both spell ``id_column``.
        Mappings only; an already-built column passes through.
        """
        if not isinstance(data, dict):
            return data
        #
        merged = dict(data)
        #
        cls._validate_aliases(merged, QueryCONST.FIELD, QueryCONST.NAME)
        cls._validate_aliases(merged, QueryCONST.ID_COLUMN, QueryCONST.VAR_COLUMN)
        cls._validate_aliases(merged, QueryCONST.ID_COLUMN, QueryCONST.OBS_COLUMN)
        #
        return merged

    @model_validator(mode="after")
    def _validate_indexed_slots(self) -> Self:
        """Refuse slots on a column read through no index field."""
        if self.slots is not None and self.indexed_by is None:
            raise SidusValueError(self._UNINDEXED_SLOTS, self.slots)
        return self

    @property
    def column_key(self) -> str | None:
        """Return the backend-independent key identifying this column.

        Prefer ``id_column`` for axis-bearing or unspecified containers. A layer-only
        column resolves to its layer name (or ``None`` for ``X``); otherwise, use ``field``.
        """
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
        raise SidusValueError(self._MISSING_KEY_MSG, *err_params)


class PredicateExpression(Expr):
    """An expression that evaluates to a boolean mask."""

    _INVALID_BOOL: ClassVar[str] = "Use &, |, and ~ with predicates."

    def __and__(self, other: PredicateExpression) -> Logical:
        """Return an AND of this predicate and ``other``."""
        return Logical(operator=LogicalOperator.AND, operands=(self, other))

    def __or__(self, other: PredicateExpression) -> Logical:
        """Return an OR of this predicate and ``other``."""
        return Logical(operator=LogicalOperator.OR, operands=(self, other))

    def __invert__(self) -> Logical:
        """Return the negation of this predicate."""
        return Logical(operator=LogicalOperator.NOT, operands=(self,))

    def __bool__(self) -> bool:
        """Reject truth-testing, which would silently discard the predicate.

        Raises:
            TypeError: Always, directing the caller to ``&``, ``|`` and ``~``.
        """
        raise TypeError(self._INVALID_BOOL)


class _ColumnClause(Expr):
    """A clause that owns a column, and the flat configuration that builds one.

    :class:`~.Where`, :class:`~.Agg`, and :class:`~.IndexedBy` each take a column beside their
    own fields, and each accepts that column as a field name, nested (``{"column": {...}}``),
    or flattened alongside them (``{"field": "gene", "table_key": "var"}``). Folding the flat
    form into a nested :class:`~.Column` happens once, here. A nested ``column`` mapping is
    the serialized IR and must carry its ``kind`` discriminator; flattened field inputs are
    the raw form and carry none.
    """

    column: Expression | None = None

    @property
    def output_label(self) -> str | None:
        """The owned column's label, ``None`` without a column."""
        return None if self.column is None else self.column.output_label

    @property
    def base_column(self) -> Column | None:
        """The column the owned expression reads, ``None`` without one."""
        return None if self.column is None else self.column.base_column

    @model_validator(mode="before")
    @classmethod
    def _fold_column(cls, data: Any) -> Any:
        """Fold a field name or a flattened column configuration into ``column``."""
        if (
            not isinstance(data, Mapping)
            or QueryCONST.KIND in data
            or isinstance(data.get(QueryCONST.COLUMN), Expr | Mapping)
        ):
            return data
        out = dict(data)
        column = out.pop(QueryCONST.COLUMN, None)
        column_fields = {k: out.pop(k) for k in list(out) if k not in list(cls.model_fields)}
        out.update(column=ValueExpression.as_projection(column, **column_fields))
        return out


class Where(_ColumnClause, PredicateExpression):
    """Compare a column expression with a value.

    Sequences imply ``isin``; membership wraps scalars, and one-item ``eq`` sequences
    unwrap. ``None`` and ``"*"`` values are no-ops.

    Args:
        column: The expression to compare, may be nested or flattened.
        value: A literal or element-wise expression.
        operator: Comparison operator, defaulting to ``eq`` or ``isin`` for sequences.
        kind: The ``"where"`` discriminator.
    """

    _PAIRWISE_OPS: ClassVar[set[Operator]] = {
        Operator.EQ,
        Operator.NE,
        Operator.GT,
        Operator.LT,
        Operator.GE,
        Operator.LE,
        Operator.BITWISE_AND,
        Operator.BITWISE_OR,
    }
    """These take either a scalar or expression."""
    _SEQUENCE_OPS: ClassVar[set[Operator]] = {Operator.IN, Operator.NOT_IN}
    """These take an unbounded sequence of values (between requires 2)."""

    column: Projection | None = None
    value: Expression | Any = Field(default=None, union_mode="left_to_right")
    operator: Operator = Operator.EQ
    kind: Literal[_ClauseT.WHERE] = _ClauseT.WHERE

    def is_noop(self) -> bool:
        """Return whether this predicate leaves the query unconstrained."""
        return self.value is None or (
            isinstance(self.value, str) and self.value == QueryCONST.ANY
        )

    @classmethod
    def _resolve_operator(cls, out: dict[str, Any]) -> tuple[Operator, Any]:
        """Pop and coerce the operator/value pair when not explicitly given."""
        operator = out.pop(QueryCONST.OPERATOR, None)
        value = out.pop(QueryCONST.VALUE, None)
        if operator is None and _is_seq(value):
            return Operator.IN, value
        operator = Operator.EQ if operator is None else Operator(operator)
        if isinstance(value, Expr | Mapping):
            return operator, value
        is_noop = value is None or (isinstance(value, str) and value == QueryCONST.ANY)
        if operator in Where._SEQUENCE_OPS and not is_noop and not _is_seq(value):
            return operator, [value]
        if operator in Where._PAIRWISE_OPS and _is_seq(value) and len(value) == 1:
            return operator, value[0]
        return operator, value

    @model_validator(mode="before")
    @classmethod
    def _normalize_where(cls, data: Any) -> Any:
        """Canonicalize the operator and value before field validation."""
        if not isinstance(data, Mapping) or QueryCONST.KIND in data:
            return data
        #
        out = dict(data)
        operator, value = cls._resolve_operator(out)
        out.update(operator=operator, value=value)
        return out

    def _is_operator_value_valid(self) -> bool:
        """Return whether the value is valid for the operator."""
        match self.operator:
            case Operator.EQ | Operator.NE:
                return not _is_seq(self.value)
            case Operator.GT | Operator.LT | Operator.GE | Operator.LE:
                return isinstance(self.value, Number | Expr)
            case Operator.BITWISE_AND | Operator.BITWISE_OR:
                return isinstance(self.value, int | Expr)
            case Operator.IN | Operator.NOT_IN:
                # pylint: disable=not-an-iterable
                return _is_seq(self.value) and all(not isinstance(v, Expr) for v in self.value)
            case Operator.BETWEEN:
                # pylint: disable=not-an-iterable
                return _is_seq(self.value) and (
                    len(self.value) == QueryCONST.N_BETWEEN
                    and all(isinstance(v, Number) for v in self.value)
                )
            case _:  # if a new operator is added, without a rule raise.
                return False

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """Validate the value against the operator's arity and type."""
        if not isinstance(self.value, Alias | Select) and (
            self.is_noop() or self._is_operator_value_valid()
        ):
            return self
        raise OperationInputError(self.operator, self.value)


class Agg(ValueExpression, PredicateExpression, _ColumnClause):
    """A reduction over an expression.

    Predicate reductions yield masks while value reductions yield values.

    Args:
        column: The expression being reduced. May be given nested or flat beside its fields.
        operator: The reduction to apply.
        where: The reduction's own filter, or ``None`` to reduce every entry of ``column``.
        kind: The node discriminator, ``"agg"``.
    """

    column: Expression | None = None
    operator: AggregateOperator
    where: Predicate | None = None
    kind: Literal[_ClauseT.AGG] = _ClauseT.AGG


class Logical(PredicateExpression):
    """A boolean combination of predicates.

    The tree is explicit, so ``a & b & c`` nests these nodes and a backend is free to fold
    them. Arity is checked at construction, that is ``not`` takes exactly one operand while
    ``and``/``or`` take at least two.

    Args:
        operands: The predicates being combined, in order.
        operator: The connective, defaulting to ``and``. ``None`` is read as ``and`` as well.
        kind: The node discriminator, ``"logical"``.
    """

    MIN_OR: ClassVar[int] = 2
    NOT_ERROR: ClassVar[str] = "'not' requires exactly one operand"
    MIN_ERROR: ClassVar[str] = "'%s' requires at least two operands"

    operands: tuple[Predicate, ...]
    operator: LogicalOperator = LogicalOperator.AND
    kind: Literal[_ClauseT.LOGICAL] = _ClauseT.LOGICAL

    @field_validator(QueryCONST.OPERATOR, mode="before")
    @classmethod
    def _normalize_operator(cls, operator: Any) -> LogicalOperator:
        """Normalize the logical connective, reading ``None`` as ``and``."""
        return LogicalOperator.AND if operator is None else LogicalOperator(operator)

    @model_validator(mode="after")
    def _validate_operands(self) -> Self:
        """Reject arities the logical operator cannot express."""
        if self.operator == LogicalOperator.NOT and len(self.operands) != 1:
            raise ValueError(self.NOT_ERROR)
        if (
            self.operator in {LogicalOperator.AND, LogicalOperator.OR}
            and len(self.operands) < self.MIN_OR
        ):
            raise ValueError(self.MIN_ERROR % self.operator)

        return self

    @classmethod
    def safe_join(
        cls,
        operands: Predicate | Sequence[Predicate | None] | None,
        operator: LogicalOperator | str = LogicalOperator.AND,
    ) -> Predicate | None:
        """Combine the operands, collapsing the arities a :class:`~.Logical` refuses.

        Args:
            operands: The predicates to combine. ``None`` entries are dropped.
            operator: The connective, as a member or one of its values or aliases.
        """
        operands = operands if isinstance(operands, tuple | list) else (operands,)
        #
        operands = tuple(operand for operand in operands if operand is not None)
        if not operands:
            return None
        if len(operands) == 1 and LogicalOperator(operator) != LogicalOperator.NOT:
            return operands[0]
        return cls(operator=operator, operands=operands)


class IndexedBy(_ColumnClause, PredicateExpression):
    """A mask over a store's records, true at each record its index fields name.

    The indexed records are those ``column`` read through ``indexed_by`` and ``slots`` returns.

    Args:
        column: A field of the store whose records are indexed, read only for its list structure.
        indexed_by: The integer fields naming the records, as for :class:`~.Column`.
        slots: The positions of the joined index lists that mark, as for :class:`~.Column`.
        kind: The node discriminator, ``"indexed_by"``.
    """

    INDEXED_COLUMN: ClassVar[str] = (
        "Received column %r read through %r. IndexedBy marks the records of the column's "
        "own store; give the column without indexed_by or slots."
    )

    column: Column
    indexed_by: IndexFields
    slots: Slots | None = None
    kind: Literal[_ClauseT.INDEXED_BY] = _ClauseT.INDEXED_BY

    @field_validator(QueryCONST.COLUMN)
    @classmethod
    def _refuse_indexed_column(cls, column: Column) -> Column:
        """Refuse a column read through index fields, which names no store's records."""
        if column.indexed_by is not None:
            raise SidusValueError(cls.INDEXED_COLUMN, column.output_label, column.indexed_by)
        return column


class Join(Expr):
    """Equijoin a spatial relation with an annotation relation.

    ``left`` and ``right`` are evaluated on their respective relations; the right column's
    ``table_name`` identifies its table. ``left_on`` and ``right_on`` are single or compound
    binding keys. Joins may be partial and are completed by the resolver. Supplied keys must
    match in arity, and bare columns or aliases must name a binding key. :attr:`is_resolved`
    indicates that all four slots are set and the right side is table-pinned.

    Args:
        left: The expression evaluated on the spatial relation, or ``None`` until resolved.
        left_on: The spatial relation's binding key, or ``None`` until resolved.
        right: The expression evaluated on the annotation relation, or ``None`` until resolved.
        right_on: The annotation relation's binding key, or ``None`` until resolved.
        how: The join policy, ``inner`` by default.
        kind: The node discriminator, ``"join"``.
    """

    ARITY_MISMATCH: ClassVar[str] = (
        "The join keys differ in arity: left_on=%r and right_on=%r. Give either one name "
        "or a pair on each side."
    )
    BINDING_MISMATCH: ClassVar[str] = (
        "The '%s' expression is named %r but %s_on=%r. A bare column or alias must name "
        "the key to join on."
    )

    left: Projection | None = None
    left_on: str | tuple[str, str] | None = None
    right: Projection | None = None
    right_on: str | tuple[str, str] | None = None
    how: JoinType = JoinType.INNER
    kind: Literal[_ClauseT.JOIN] = _ClauseT.JOIN

    @model_validator(mode="before")
    @classmethod
    def _default_side_kind(cls, data: Any) -> Any:
        """Read a kind-less mapping side as raw column grammar."""
        if not isinstance(data, Mapping):
            return data
        out = dict(data)
        for side in (QueryCONST.LEFT, QueryCONST.RIGHT):
            expr = out.get(side)
            if isinstance(expr, Mapping) and QueryCONST.KIND not in expr:
                out[side] = {**expr, QueryCONST.KIND: _ClauseT.COLUMN}
        return out

    @property
    def table_name(self) -> str | None:
        """The table the right expression is pinned to, ``None`` without one."""
        return None if self.right is None else self.right.base_column.table_name

    @property
    def is_resolved(self) -> bool:
        """Whether every slot is present and the right expression reads a table-pinned column."""
        return (
            self.left is not None
            and self.left_on is not None
            and self.right_on is not None
            and self.table_name is not None
        )

    @model_validator(mode="after")
    def _validate_binding(self) -> Self:
        """Check the binding is internally consistent, for the parts that are present.

        A side's name is its alias label or its bare column's ``column_key``; a reduction
        has no name of its own and is accepted as declared. Against a compound key the
        name must be one of the pair.
        """
        if (
            self.left_on is not None
            and self.right_on is not None
            and isinstance(self.left_on, tuple) != isinstance(self.right_on, tuple)
        ):
            raise SidusValueError(self.ARITY_MISMATCH, self.left_on, self.right_on)
        #
        sides = (
            (QueryCONST.LEFT, self.left, self.left_on),
            (QueryCONST.RIGHT, self.right, self.right_on),
        )
        for side, expr, on in sides:
            if expr is None or on is None or isinstance(expr, Agg):
                continue
            name = expr.label if isinstance(expr, Alias) else expr.column_key
            keys = on if isinstance(on, tuple) else (on,)
            if name not in keys:
                raise SidusValueError(self.BINDING_MISMATCH, side, name, side, on)
        return self


class GroupBy(Expr):
    """A plan's grouping: the keys, the values listed for each key, and how they order.

    The keys are columns, in order, each under its alias when it has one; the alias names
    the key's column in the grouped relation. A no-op comparison keeps its column; a key
    carrying a condition is refused, since grouping never filters. ``groups`` lists the
    values of each key, which ``pairing`` combines into the groups a plan returns, in that
    order; without it ``order`` orders the observed groups.

    Args:
        keys: The grouping keys, in order, each a column or an aliased column.
        groups: The values listed for each key, one tuple per key in key order, or ``None``
            for the observed groups. A lone value or a flat sequence is a single key's
            values, or one value per key for several keys.
        order: How the groups are ordered without values, ``sorted`` or ``first_seen``.
        pairing: How the listed values combine into groups, ``grid`` for every combination
            or ``zip`` for the values paired by position.
        kind: The node discriminator, ``"groupby"``.
    """

    CONSTRAINED_KEY: ClassVar[str] = (
        "A '%s' expression cannot be used as a '%s' type clause. Got %s."
    )

    keys: tuple[Column | Alias, ...] = Field(min_length=1)
    groups: tuple[tuple[Any, ...], ...] | None = None
    order: GroupOrder = GroupOrder.SORTED
    pairing: GroupPairing = GroupPairing.GRID
    kind: Literal[_ClauseT.GROUPBY] = _ClauseT.GROUPBY

    @staticmethod
    def _bare_key(key: Any) -> Any:
        """Fold a no-op comparison to its column, under the key's alias when it has one."""
        if not isinstance(key, Expr):
            return key
        column = key.bare.column if isinstance(key.bare, Where) else key.bare
        return column.alias(key.label) if isinstance(key, Alias) else column

    @field_validator("keys", mode="before")
    @classmethod
    def _bare_keys(cls, keys: Any) -> Any:
        """Fold no-op comparisons to columns, keeping aliases and refusing a constrained key."""
        keys = () if keys is None else tuple(keys) if _is_seq(keys) else (keys,)
        constrained = tuple(
            key.bare
            for key in keys
            if isinstance(key, Expr) and isinstance(key.bare, Where) and not key.bare.is_noop()
        )
        if constrained:
            base = (_ClauseT.WHERE, _SelectClauseT.GROUPBY, constrained)
            raise SidusValueError(cls.CONSTRAINED_KEY, *base)
        return tuple(cls._bare_key(key) for key in keys)

    @field_validator("groups", mode="before")
    @classmethod
    def _tuple_groups(cls, groups: Any, info: ValidationInfo) -> Any:
        """Hold the listed values as one tuple per key, so a JSON round trip is equal."""
        if isinstance(groups, str | bytes | Number):
            groups = (groups,)
        if not _is_seq(groups):
            return groups
        if len(info.data.get("keys", ())) == 1 and not any(_is_seq(g) for g in groups):
            return (tuple(groups),)
        return tuple(tuple(group) if _is_seq(group) else (group,) for group in groups)

    @model_validator(mode="after")
    def _validate_groups(self) -> Self:
        """Refuse listed values that are not one sequence per key or that hold a missing value."""
        groups = self.groups or ()
        lengths = [len(values) for values in groups]
        if self.groups is not None and (
            len(groups) != len(self.keys)
            or (self.pairing is GroupPairing.ZIP and len(set(lengths)) > 1)
        ):
            labels = [key.output_label for key in self.keys]
            base = (len(groups), lengths, labels, self.pairing.value)
            raise QueryPlanShapeError(QueryPlanShapeError.GROUP_SHAPE, *base)
        missing = [
            key.output_label
            for key, values in zip(self.keys, groups, strict=False)
            if any(value is None for value in values)
        ]
        if missing:
            raise QueryPlanShapeError(QueryPlanShapeError.MISSING_GROUP, missing)
        return self


class Select(Expr):
    """The relational root; a projection, an optional filter, grouping, and an optional join.

    Everything a query touches is reachable from here.

    :class:`~._ParseQueryInput` normalizes raw grammar into these clauses, and
    :mod:`~sidus.tools._query._dsl` builds them programmatically. The normalization this node
    owns is the column split, an entry may both name a column and constrain it, and
    validation moves the constraint into the filter so the projection holds columns.

    A plan revalidates instances it is handed and may be built from an object's
    attributes, so a plan coming back from another layer is re-checked.

    Args:
        column: The projected expressions, in order.
        where: The filter, or ``None`` for an unfiltered plan.
        groupby: The plan's grouping, or ``None`` for an ungrouped plan.
        join: The relational join binding the table-side to the spatial, or ``None``.
        kind: The node discriminator, ``"select"``.
    """

    column: tuple[Projection, ...] = ()
    where: Predicate | None = None
    groupby: GroupBy | None = None
    join: Join | None = None
    kind: Literal[_ClauseT.SELECT] = _ClauseT.SELECT

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @field_validator("column", mode="before")
    @classmethod
    def _ensure_tuple(cls, value: Any) -> Any:
        """Coerce None and empty inputs to an empty tuple before field validation."""
        if value is None or (not isinstance(value, Expr) and not value):
            return ()
        return value

    @classmethod
    def _get_column_expressions(cls, col: Expr) -> ValueExpression:
        """Get the column expressions from a given object."""
        if isinstance(col, Where):
            return col.column
        if isinstance(col, Alias) and isinstance(col.expression, Where):
            return Alias(expression=col.expression.column, label=col.label)
        return col

    @classmethod
    def _not_is_noop_expression(cls, col: Expr) -> bool:
        """Check if an expression is a no-op, includes aliases."""
        return (isinstance(col, Where) and not col.is_noop()) or (
            (isinstance(col, Alias) and isinstance(col.expression, Where))
            and not col.expression.is_noop()
        )

    @classmethod
    def _normalize_projection(cls, data: dict[str, Any]) -> None:
        """Split the columns out of a projection that arrived as comparisons."""
        expr = data.get(_SelectClauseT.COLUMN)
        if expr is None or (not isinstance(expr, Expr) and not expr):
            return
        expr_seq = expr if _is_seq(expr) else (expr,)
        not_noop = tuple(col.bare for col in expr_seq if cls._not_is_noop_expression(col))
        data[_SelectClauseT.COLUMN] = tuple(cls._get_column_expressions(c) for c in expr_seq)
        select_where = (data.get(_SelectClauseT.WHERE), Logical.safe_join(not_noop))
        data.update(where=Logical.safe_join(select_where))

    @model_validator(mode="before")
    @classmethod
    def _parse(cls, obj: Any) -> Any:
        """Normalize a plan's raw input before field validation."""
        if isinstance(obj, PydanticUndefinedType):
            return {}
        if not isinstance(obj, Mapping):
            return obj
        #
        data = dict(obj)
        cls._normalize_projection(data)
        return data

    def _is_valid_groupby(self, proj: Projection) -> bool:
        """Whether ``proj`` names a grouping key or aggregates a column that is not one."""
        keys = tuple(key.bare for key in self.groupby.keys)
        if isinstance(proj.bare, Agg):
            return proj.base_column not in keys
        return isinstance(proj.bare, Column) and proj.bare in keys

    @field_validator("groupby", mode="after")
    @classmethod
    def _bind_key_labels(cls, groupby: GroupBy | None, info: ValidationInfo) -> GroupBy | None:
        """Return the grouping with each projected key under its projection's label."""
        if groupby is None:
            return None
        #
        keys = list(groupby.keys)
        bare_keys = [key.bare for key in keys]
        #
        for proj in info.data.get(_SelectClauseT.COLUMN, ()):
            if proj.bare not in bare_keys:
                continue
            at = bare_keys.index(proj.bare)
            #
            if isinstance(keys[at], Alias) and proj.output_label != keys[at].label:
                base = (proj.bare.output_label, keys[at].label, proj.output_label)
                raise QueryPlanShapeError(QueryPlanShapeError.KEY_LABEL_CONFLICT, *base)
            keys[at] = proj.bare.alias(proj.label) if isinstance(proj, Alias) else proj.bare
        #
        if keys == list(groupby.keys):
            return groupby
        return groupby.model_copy(update={"keys": tuple(keys)})

    @model_validator(mode="after")
    def _validate_shape(self) -> Self:
        """Refuse a plan whose projections have no well-defined output; the filter is not read."""
        if self.groupby is not None:
            invalid = [p.output_label for p in self.column if not self._is_valid_groupby(p)]
            if invalid:
                base = (invalid[0], [key.output_label for key in self.groupby.keys])
                raise QueryPlanShapeError(QueryPlanShapeError.GROUPED_PROJECTION, *base)
        #
        labels = [proj.output_label for proj in self.column if proj.output_label is not None]
        #
        if self.groupby is not None:
            projected = tuple(proj.bare for proj in self.column)
            labels += [
                key.output_label for key in self.groupby.keys if key.bare not in projected
            ]
        counts = Counter(labels)
        if duplicate := next((label for label, n in counts.items() if n > 1), None):
            raise QueryPlanShapeError(QueryPlanShapeError.DUPLICATE_LABEL, duplicate)
        return self

    def grouped_sources(self) -> tuple[Column | Alias | Projection, ...]:
        """Return the grouping key each projection entry reads, or the entry if it reduces.

        A key comes back as the grouping holds it; entries match keys with aliases stripped.
        """
        keys = [key.bare for key in self.groupby.keys]
        return tuple(
            self.groupby.keys[keys.index(proj.bare)] if proj.bare in keys else proj
            for proj in self.column
        )


Predicate = Annotated[Where | Logical | Agg | IndexedBy, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a bool mask, can be used as a filter or the left side of a comparison."""

Projection = Annotated[Column | Agg | Alias, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a value or a projection of the data."""

Expression = Annotated[
    Column | Alias | Where | Logical | Agg, Field(discriminator=QueryCONST.KIND)
]
"""Any expression a clause can own, whether it produces a value or a mask."""

for _model in (Alias, Logical, Where, Agg, Join, GroupBy, Select):
    _model.model_rebuild()
