"""Backend-neutral expression IR (Intermediate Representation) for the query module.

This module defines the query expression tree. It knows nothing about how an expression
is evaluated, that is performed in the :mod:`~.backends`. The IR should remain free of
storage dependencies to allow other backends, such as an SQL compiler, to consume it.

Nodes carry a ``kind`` discriminator so a tree round-trips through ``model_dump()``
/ ``model_validate()`` with its concrete node types intact. The discriminator is what
a compiler dispatches on. Compilation is performed by a compiler, see :mod:`~._compiler`.

The nodes are the vocabulary for queries. :class:`~._ParseQueryInput` normalizes raw query
input (referred to as "raw grammar") into these nodes. This allows users to write queries
using the programmatic constructors in :mod:`~sidus.tools._query._dsl` or as basic strings,
mappings, or lists. The nodes themselves only contain the normalization each node owes
itself. For example,
:class:`~.Where` canonicalizes its operator and value, then folds a flattened configuration
into a :class:`~.Column`, and :class:`~.Select` moves a column-level condition out of the
projection and into the filter.

Every node is frozen and forbids unknown keys, so a validated tree is a value: it can be
shared and compared for equality without a defensive copy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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

from sidus.logging.exceptions import OperationInputError, SidusValueError
from sidus.shared._constants import QueryCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools._query._types import (
    AggregateOperator,
    JoinType,
    LogicalOperator,
    Operator,
    _ClauseT,
    _SelectClauseT,
)
from sidus.utils._utils import _is_seq


class Expr(BaseModel):
    """Base class for query expressions.

    Every node in a plan is an ``Expr``: frozen, forbidding unknown keys, and accepting
    either a field's own name or its validation alias. Subclasses add a ``kind``
    discriminator, which is what reconstructs the concrete node on the far side of a
    serialization boundary and what a compiler dispatches on.

    This base owns only what holds for any node: naming it (:meth:`~.Expr.alias`).
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_by_alias=True, validate_by_name=True
    )

    def alias(self, label: str) -> Alias:
        """Return this expression bound to an output ``label``.

        The label is the name the expression is read under in query output, which lets
        two projections of the same column sit side by side. Any node can be labeled, a
        predicate as well as a value.

        Args:
            label: The name the expression is projected under.

        Returns:
            An :class:`~.Alias` wrapping this expression.

        Examples:
            >>> Column(field="score").alias("s").label
            's'
        """
        return Alias(expression=self, label=label)


class ValueExpression(Expr):
    """An expression that evaluates to a value, so it may be projected.

    The mirror of :class:`~.PredicateExpression`: the two bases state what a
    node *does*, so a node may be both -- :class:`~.Agg` has a value to select
    and a mask to filter on.
    """

    _PREBUILT_CONFLICT: ClassVar[str] = (
        "Cannot combine a prebuilt '%s' projection with column configuration keys: %s "
        "and reduction: %s."
    )
    """Message raised when field inputs or a reduction compete with an already-built
    projection."""

    @classmethod
    def as_projection(
        cls,
        column: str | Projection | None = None,
        reduction: str | AggregateOperator | None = None,
        **column_fields,
    ) -> Projection:
        """Build the projection one raw ``field -> config`` entry describes.

        Input column may be a field name, with or without additional field input,
        or a built :data:`~.Projection`. If the input is not an :class:`~.Agg` already,
        a reduction can be passed to wrap the column.

        Args:
            column: The column's name, or an already-built value expression --
                a :class:`~.Column`, an :class:`~.Agg`, or an :class:`~.Alias`.
            reduction: The reduction to apply, as an :class:`~.AggregateOperator` or
                one of its values. Falls back to the ``agg`` keyword when not given,
                which is the spelling the raw grammar uses.
            **column_fields: The remaining column fields (i.e., :class:`~.Column`'s fields).

        Returns:
            An :class:`~.Agg` when a reduction was given, otherwise a
            :class:`~.Column`, or the value expression that was passed in.

        Raises:
            SidusValueError: If field inputs or a reduction compete with a prebuilt
                projection, or the input is a mapping (build the node, or pass raw
                fields).

        Examples:
            >>> ValueExpression.as_projection("gene").field
            'gene'
            >>> ValueExpression.as_projection("gene", table_key="var").table_key
            'var'
            >>> ValueExpression.as_projection("gene", "mean").operator
            <AggregateOperator.MEAN: 'mean'>
            >>> ValueExpression.as_projection("gene", agg="any").operator
            <AggregateOperator.ANY: 'any'>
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
                cls._PREBUILT_CONFLICT, (column_conflict, fields_conflict, reduction)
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

    An alias supplies the output label a projection is read under, which lets
    two reductions over the same column sit side by side. The wrapped
    expression may be any member of :data:`~.Expression`, so a predicate is
    labeled alongside a value.

    Args:
        expression: The expression being labeled.
        label: The output label to project it under.
        kind: The node discriminator, ``"alias"``.
    """

    expression: Expression
    label: str
    kind: Literal[_ClauseT.ALIAS] = _ClauseT.ALIAS


class Column(ValueExpression):
    """A reference to a column of data.

    The fields describe *where* the data lives in the abstract; resolving that
    description against a concrete store is a backend concern. Pair a column
    with a :class:`~.Where` to constrain it.

    Args:
        field: The name the column addresses, or ``None`` for a column named
            only by its other fields, such as a whole layer.
        id_column: The column on the opposite axis that identifies ``field``,
            when the feature is named by something other than its index.
            Validates from the aliases ``var_column`` and ``obs_column``;
            giving more than one is accepted while the values agree.
        layer_name: The layer to read values from instead of the primary matrix.
        table_key: The container holding the field -- ``"obs"``, ``"var"``,
            ``"obsm"`` and so on. Resolved from the table when omitted.
        table_name: The table the column resolves against.
        dtype: The table's :term:`datatype_key` to require, matched via
            :func:`~.get_sidus_keys`; used to determine whether the column applies to
            a table if given.
        instance_key: The column, or pair of columns, naming the table's instance
            grain -- one row per annotated instance. A grain assertion the caller
            makes, verified against the table's declared keys.
        namespace: A backend-specific namespace for the column to resolve against.
        region_key: The annotating table's region-key field, used with the spatial
            element id to identify and restrict the relation. ``None`` for a column
            the element holds itself.
        kind: The node discriminator, ``"column"``.
    """

    KEY_CONFLICT: ClassVar[str] = (
        "Received non-matching assignment for the input parameter:'%s' and alias:'%s'. "
        "Inputs should either match or one input should be passed: got: '%s' and '%s'."
    )
    """Message raised when a field and its alias disagree -- ``name``/``field`` or an
    ``id_column`` alias."""

    MISSING_KEY_MSG: ClassVar[str] = (
        "Malformed lookup for: field: '%s', id_column: '%s', layer_name: '%s', "
        "table_key: '%s'. Setting all 'None' is only valid as a reference to the "
        "raw data representation, which should be specified as a 'layers' table_key."
    )
    """Message raised when the field inputs address nothing resolvable."""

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

    kind: Literal[_ClauseT.COLUMN] = _ClauseT.COLUMN

    @classmethod
    def _validate_aliases(
        cls, data: dict[str, Any], field_name: str, field_alias: str
    ) -> None:
        """Fold ``field_alias`` into ``field_name``, rejecting a disagreement.

        Giving both is accepted while they agree or either is ``None``.
        """
        name = data.pop(field_alias, None)
        field = data.pop(field_name, None)
        #
        if field is not None and name is not None:
            if field != name:
                base_error = (field_name, field_alias, field, name)
                raise SidusValueError(cls.KEY_CONFLICT, base_error)
            data[field_name] = field
        else:
            data[field_name] = field or name

    @model_validator(mode="before")
    @classmethod
    def _validate_mapping(cls, data: Any) -> Any:
        """Fold the ``name`` and ``id_column`` aliases into their fields.

        ``name`` is the designation the raw grammar records when an entry is
        keyed by the field it addresses; ``var_column`` and ``obs_column`` both
        spell ``id_column``. Mappings only; an already-built column passes
        through.

        Raises:
            SidusValueError: If a field and its alias disagree. ``pydantic``
                validators wrap this as a ``ValidationError``.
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

    @property
    def column_key(self) -> str | None:
        """Return the key that uniquely identifies this column in a store.

        The representation of a column key is not backend-specific, i.e. the
        semantic representation that resolves the column target should be the
        same across different backends. The 'VAR', 'OBS', 'LAYERS' and 'X' data
        labeling must have consistent meaning across backends, so that a column
        query always represents the same underlying data, regardless of the
        backend used to resolve it.

        The field inputs are read in order. An ``id_column`` wins while the
        column is addressed at an axis-bearing container or at no container,
        because it renames what ``field`` addresses. A column holding only a
        ``layer_name`` is a whole layer and names itself by that layer, while
        the primary matrix resolves to ``None`` so a backend reads ``A.X``.
        Everything else resolves to ``field``.

        Returns:
            The identifying column, the layer name, or the field, whichever
            the field inputs elect, and ``None`` for the primary matrix.

        Raises:
            SidusValueError: If the field inputs address nothing, naming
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
        raise TypeError(self.INVALID_BOOL)


class _ColumnClause(Expr):
    """A clause that owns a column, and the flat configuration that builds one.

    :class:`~.Where` and :class:`~.Agg` both take a column beside their own
    fields, and both accept that column nested (``{"column": {...}}``) or
    flattened alongside them (``{"field": "gene", "table_key": "var"}``).
    Folding the flat form into a nested :class:`~.Column` happens once, here, so
    both clauses read it the same way. A nested ``column`` mapping is the
    serialized IR and must carry its ``kind`` discriminator; flattened field
    inputs are the raw form and carry none.
    """

    column: Expression | None = None

    @classmethod
    def _resolve_column(cls, out: dict[str, Any]) -> dict[str, Any]:
        """Resolve the column from the output dictionary."""
        column = out.pop(QueryCONST.COLUMN, None)
        column_fields = {k: out.pop(k) for k in list(out) if k not in list(cls.model_fields)}
        out.update(column=ValueExpression.as_projection(column, **column_fields))
        return out


class Where(_ColumnClause, PredicateExpression):
    """A comparison between a column and a literal value.

    The left side is a value-producing expression, a column, an aggregation
    of one, or an alias. The right side is a literal, or an expression compared
    element-wise by the backend; membership and ``between`` take literals only.

    The operator and value are canonicalized on construction, so one comparison
    written three ways validates to one node: a bare sequence implies ``isin``,
    ``isin`` with a scalar wraps it, and ``eq`` with a one-item sequence unwraps
    it. A no-op is exempt from all of that, and from the arity checks, because
    it constrains nothing. The column may be given nested or flattened beside
    these fields.

    Args:
        column: The value expression being compared.
        value: The literal to compare against, or an expression compared
            element-wise by the backend; membership and ``between`` take literals
            only. ``None`` and the ``"*"`` wildcard both mean "do not filter on this".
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

    PAIRWISE_OPS: ClassVar[set[Operator]] = {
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
    SEQUENCE_OPS: ClassVar[set[Operator]] = {Operator.IN, Operator.NOT_IN}
    """These take an unbounded sequence of values (between requires 2)."""

    column: Projection | None = None
    value: Expression | Any = Field(default=None, union_mode="left_to_right")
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
        """Pop and coerce the operator/value pair when not explicitly given.

        A bare sequence implies ``isin``; ``isin``/``not_in`` with a scalar
        wraps it; ``eq``/``ne`` with a one-item sequence unwraps it. A no-op
        value is carried as given, so the ``"*"`` wildcard keeps meaning "do
        not filter on this". Runs on the raw mapping before validation, so the
        no-op test is inlined here.
        """
        operator = out.pop(QueryCONST.OPERATOR, None)
        value = out.pop(QueryCONST.VALUE, None)
        if operator is None and _is_seq(value):
            return Operator.IN, value
        operator = Operator.EQ if operator is None else Operator(operator)
        if isinstance(value, Expr | Mapping):
            return operator, value
        is_noop = value is None or (isinstance(value, str) and value == QueryCONST.ANY)
        if operator in Where.SEQUENCE_OPS and not is_noop and not _is_seq(value):
            return operator, [value]
        if operator in Where.PAIRWISE_OPS and _is_seq(value) and len(value) == 1:
            return operator, value[0]
        return operator, value

    @model_validator(mode="before")
    @classmethod
    def _normalize_where(cls, data: Any) -> Any:
        """Canonicalize the operator and value before field validation.

        Mappings only; an already-built node passes straight through.
        """
        if not isinstance(data, Mapping) or QueryCONST.KIND in data:
            return data
        #
        out = dict(data)
        operator, value = cls._resolve_operator(out)
        out.update(operator=operator, value=value)
        #
        if isinstance(out.get(QueryCONST.COLUMN), Expr | Mapping):
            return out
        return cls._resolve_column(out)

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
        """Validate the value against the operator's arity and type.

        A no-op is exempt: it constrains nothing, so there is no shape to check.

        Raises:
            OperationInputError: If the value does not fit the operator.
                ``pydantic`` validators wrap this as a ``ValidationError``.
        """
        if not isinstance(self.value, Alias | Select) and (
            self.is_noop() or self._is_operator_value_valid()
        ):
            return self
        raise OperationInputError(self.operator, self.value)


class Agg(ValueExpression, PredicateExpression, _ColumnClause):
    """A reduction over an expression.

    ``ANY`` and ``ALL`` are the predicate reductions: over a ragged predicate they
    are the explicit ragged-to-flat boundary and yield a mask, which is why this
    inherits :class:`~.PredicateExpression`. ``SUM``, ``COUNT``, ``MEAN``, ``MIN``,
    and ``MAX`` are the value reductions and yield values, which is why it also
    inherits :class:`~.ValueExpression`. A backend decides which of those a given
    operand produces.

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
        if (
            not isinstance(data, Mapping)
            or QueryCONST.KIND in data
            or isinstance(data.get(QueryCONST.COLUMN), Expr | Mapping)
        ):
            return data
        return cls._resolve_column(dict(data))


class Logical(PredicateExpression):
    """A boolean combination of predicates.

    The tree is explicit, so ``a & b & c`` nests these nodes and a backend is
    free to fold them. Arity belongs to the operator and is checked at
    construction, so a malformed grouping fails while the plan is built:
    ``not`` takes exactly one operand, and ``and``/``or`` take at least two.

    A caller assembling a clause from an unknown number of predicates should use
    :meth:`~.Logical.safe_join`, which absorbs the arities this class refuses.

    Args:
        operands: The predicates being combined, in order.
        operator: The connective, defaulting to ``and``. ``None`` is read as
            ``and`` as well.
        kind: The node discriminator, ``"logical"``.
    """

    MIN_OR: ClassVar[int] = 2
    """The fewest operands ``and`` and ``or`` accept."""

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
        """Combine the operands, collapsing the arities a :class:`~.Logical` refuses.

        A caller assembling a filter learns how many predicates survive only as
        it goes -- a no-op branch may drop out, or a mapping may turn out to
        hold a single entry. This absorbs those cases: an empty set of operands
        gives ``None``, and a single operand is returned as itself. ``not`` is
        unary, so it always yields a logical node.

        Args:
            operands: The predicates to combine. A bare predicate is accepted as
                well as a tuple or list, and ``None`` entries are dropped.
            operator: The connective, as a member or one of its values or
                aliases.

        Returns:
            The logical node, the single surviving operand, or ``None`` when none
            survive.

        Examples:
            >>> Logical.safe_join(()) is None
            True
            >>> only = Where(field="a", value=1)
            >>> Logical.safe_join((only,)) is only
            True
            >>> Logical.safe_join((only, None)) is only
            True
            >>> Logical.safe_join((only,), "not").operator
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


class Join(Expr):
    """One relational equijoin between the spatial relation and an annotation relation.

    ``left`` and ``right`` are how each side is evaluated: ``left`` on the spatial relation
    (a shapes or points frame) and ``right`` on the annotation relation, whose
    :class:`~.Column` carries the ``table_name`` that pins the annotating table.
    ``left_on`` and ``right_on`` are the binding: the column, or pair of columns, each
    side aligns on. ``how`` is the relation-level policy. Table identity, region key, and
    instance key live on the :class:`~.Column` nodes.

    A partial join is valid and the resolver completes it: ``Join(how=...)`` alone states
    the policy, and any subset of the four slots may be given. Present parts must agree:
    the binding keys match in arity, and a bare column or an alias names its side's
    binding key, or one of the pair for a compound key. A reduction is accepted as
    declared. :attr:`~.Join.is_resolved` reports a join carrying all four slots with the
    right side pinned to a table.

    Args:
        left: The expression evaluated on the spatial relation, or ``None`` until
            resolved.
        left_on: The spatial relation's binding key, or ``None`` until resolved.
        right: The expression evaluated on the annotation relation, or ``None`` until
            resolved.
        right_on: The annotation relation's binding key, or ``None`` until resolved.
        how: The join policy, ``inner`` by default.
        kind: The node discriminator, ``"join"``.

    Raises:
        SidusValueError: If the binding keys differ in arity, or a bare column or an
            alias names a column other than its side's binding key. raised as a
            ``ValidationError`` by ``pydantic``.

    Examples:
        >>> Join(how="left").is_resolved
        False
        >>> Join(
        ...     left=Column(field="cell_id"),
        ...     left_on="cell_id",
        ...     right=Column(field="cell_id", table_name="t"),
        ...     right_on="cell_id",
        ... ).is_resolved
        True
    """

    ARITY_MISMATCH: ClassVar[str] = (
        "The binding keys differ in arity: left_on=%r and right_on=%r. Give one name "
        "on each side, or a pair on each side."
    )
    """Message raised when one binding key is a name and the other a pair."""

    BINDING_MISMATCH: ClassVar[str] = (
        "The '%s' expression is named %r but %s_on=%r. A bare column or an alias must name "
        "its side's binding key."
    )
    """Message raised when a side's name and its binding key disagree."""

    left: Projection | None = None
    left_on: str | tuple[str, str] | None = None
    right: Projection | None = None
    right_on: str | tuple[str, str] | None = None
    how: JoinType = JoinType.INNER
    kind: Literal[_ClauseT.JOIN] = _ClauseT.JOIN

    @model_validator(mode="before")
    @classmethod
    def _default_side_kind(cls, data: Any) -> Any:
        """Read a kind-less mapping side as raw column grammar.

        Mappings only; a built node or a mapping carrying its ``kind`` passes through.
        """
        if not isinstance(data, Mapping):
            return data
        out = dict(data)
        for side in (QueryCONST.LEFT, QueryCONST.RIGHT):
            expr = out.get(side)
            if isinstance(expr, Mapping) and QueryCONST.KIND not in expr:
                out[side] = {**expr, QueryCONST.KIND: _ClauseT.COLUMN}
        return out

    @staticmethod
    def _underlying_column(expr: Projection | None) -> Column | None:
        """Return the column an expression reads, reaching through ``Alias`` and ``Agg``."""
        while isinstance(expr, Alias | Agg):
            expr = expr.expression if isinstance(expr, Alias) else expr.column
        return expr if isinstance(expr, Column) else None

    @property
    def is_resolved(self) -> bool:
        """Whether every slot is present and the right expression reads a table-pinned column."""
        right = self._underlying_column(self.right)
        return (
            self.left is not None
            and self.left_on is not None
            and self.right_on is not None
            and right is not None
            and right.table_name is not None
        )

    @model_validator(mode="after")
    def _validate_binding(self) -> Self:
        """Check the binding is internally consistent, for the parts that are present.

        A side's name is its alias label or its bare column's ``column_key``; a reduction
        has no name of its own and is accepted as declared. Against a compound key the
        name must be one of the pair.

        Raises:
            SidusValueError: If both binding keys are present and one is a name while
                the other is a pair, or if a side's name disagrees with its binding key.
                ``pydantic`` wraps this as a ``ValidationError``.
        """
        if (
            self.left_on is not None
            and self.right_on is not None
            and isinstance(self.left_on, tuple) != isinstance(self.right_on, tuple)
        ):
            raise SidusValueError(self.ARITY_MISMATCH, (self.left_on, self.right_on))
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
                raise SidusValueError(self.BINDING_MISMATCH, (side, name, side, on))
        return self


class Select(Expr):
    """The relational root; a projection, an optional filter, grouping, and an optional join.

    These four clauses are the whole of a plan, and everything a query touches
    is reachable from here.

    :class:`~._ParseQueryInput` normalizes raw grammar into these clauses, and
    :mod:`~sidus.tools._query._dsl` builds them programmatically. The normalization this node owns
    is the column split: an entry may both name a column and constrain it, and
    validation moves the constraint into the filter so the projection holds
    columns.

    A plan revalidates instances it is handed and may be built from an object's
    attributes, so a plan coming back from another layer is re-checked.

    Args:
        column: The projected expressions, in order.
        where: The filter, or ``None`` for an unfiltered plan.
        groupby: The columns to group by. A grouping column may not carry a
            condition.
        join: The relational join binding this plan's table-side columns to the
            spatial relation, or ``None``.
        kind: The node discriminator, ``"select"``.
    """

    NODE_INPUT_ERROR: ClassVar[str] = (
        "A '%s' expression cannot be used as a '%s' type clause. Got %s."
    )
    """Message template for an expression that cannot fill its clause."""

    column: tuple[Projection, ...] = ()
    where: Predicate | None = None
    groupby: tuple[Column, ...] = ()
    join: Join | None = None
    kind: Literal[_ClauseT.SELECT] = _ClauseT.SELECT

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @field_validator("column", "groupby", mode="before")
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
    def _normalize_clause(cls, data: dict[str, Any], _clause: _SelectClauseT) -> None:
        """Split the columns out of a clause that arrived as comparisons."""
        expr = data.get(_clause)
        if expr is None or (not isinstance(expr, Expr) and not expr):
            return
        expr_seq = expr if _is_seq(expr) else (expr,)
        not_noop = tuple(
            col.expression if isinstance(col, Alias) else col
            for col in expr_seq
            if cls._not_is_noop_expression(col)
        )
        if not_noop and _clause == _SelectClauseT.GROUPBY:
            base = (_SelectClauseT.WHERE, _SelectClauseT.GROUPBY, not_noop)
            raise SidusValueError(cls.NODE_INPUT_ERROR, base)
        data[_clause] = tuple(cls._get_column_expressions(col) for col in expr_seq)
        select_where = (data.get(_SelectClauseT.WHERE), Logical.safe_join(not_noop))
        data.update(where=Logical.safe_join(select_where))

    @model_validator(mode="before")
    @classmethod
    def _parse(cls, obj: Any) -> Any:
        """Normalize a plan's raw input before field validation.

        A projection or a grouping may arrive as :class:`~.Where` nodes,
        because one entry -- ``{"phenotype": "CD8"}`` -- both names a column
        and constrains it: the column stays in its clause and the condition
        moves into ``where``. Strings, nested mappings and logical groupings
        reach this already normalized by :class:`~._ParseQueryInput`; pydantic's
        undefined sentinel becomes an empty plan.

        Raises:
            SidusValueError: If a grouping entry carries a real constraint.
                ``pydantic`` propagates this as a ``ValidationError``.
        """
        if isinstance(obj, PydanticUndefinedType):
            return {}
        if not isinstance(obj, Mapping):
            return obj
        #
        data = dict(obj)
        for _clause in (_SelectClauseT.COLUMN, _SelectClauseT.GROUPBY):
            cls._normalize_clause(data, _clause)
        return data


Predicate = Annotated[Where | Logical | Agg, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a bool mask, can be used as a filter or the left side of a comparison."""

Projection = Annotated[Column | Agg | Alias, Field(discriminator=QueryCONST.KIND)]
"""Evaluates to a value or a projection of the data."""

Expression = Annotated[
    Column | Alias | Where | Logical | Agg, Field(discriminator=QueryCONST.KIND)
]
"""Any expression a clause can own, whether it produces a value or a mask."""

for _model in (Alias, Logical, Where, Agg, Join, Select):
    _model.model_rebuild()
