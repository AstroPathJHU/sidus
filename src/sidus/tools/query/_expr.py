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
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from numbers import Number
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sidus.logging.exceptions._base_exceptions import OperationInputError
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from sidus.tools.query._compiler import Compiler

T = TypeVar("T")

ANY_WILDCARD = "*"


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


def is_noop_value(value: Any) -> bool:
    """Return whether ``value`` leaves a predicate unconstrained.

    ``None`` and the ``"*"`` wildcard both mean "do not filter on this".
    """
    return value is None or (isinstance(value, str) and value == ANY_WILDCARD)


class Expr(BaseModel):
    """Base class for query expressions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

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


class Alias(Expr):
    """An expression bound to an output name."""

    expression: Expression
    name: str
    kind: Literal["alias"] = "alias"

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this alias using the given compiler."""
        return compiler.compile_alias(self)


class Column(Expr):
    """A reference to a column of data.

    The fields describe *where* the data lives in the abstract; resolving that
    description against a concrete store is a backend concern.
    """

    FIELD: ClassVar[str] = "field"
    COLUMN: ClassVar[str] = "column"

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
    ANY: ClassVar[str] = ANY_WILDCARD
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

    def is_noop(self, value: Any | None = None) -> bool:
        """Return whether this predicate leaves the query unconstrained."""
        return is_noop_value(self.value if value is None else value)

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
            and not is_noop_value(value)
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


class Agg(PredicateExpression):
    """A reduction over an expression.

    ``ANY``/``ALL`` over a ragged predicate are the explicit ragged-to-flat
    boundary -- they are predicates themselves, which is why this inherits
    :class:`PredicateExpression`. ``MEAN`` over a column reduces to a scalar.
    A backend decides which of those a given operand produces.
    """

    column: Expression | None = None
    operator: AggregateOperator
    kind: Literal["agg"] = "agg"

    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this aggregation using the given compiler."""
        return compiler.compile_agg(self)


class Select(Expr):
    """The relational root: a projection, an optional filter, and grouping."""

    columns: tuple[Projection, ...] = ()
    where: Predicate | None = None
    groupby: tuple[Column, ...] = ()
    kind: Literal["select"] = "select"

    def compile(self, compiler: Compiler[T]) -> T:
        """Compile this selection using the given compiler."""
        return compiler.compile_select(self)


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


def where(field: str | None, value: Any, operator: str | None = None, **kwargs) -> Where:
    """Create a comparison expression."""
    return Where(column=col(field=field, **kwargs), operator=operator, value=value)


def agg(field: str | None, operator: str, **kwargs) -> Agg:
    """Create an aggregation expression."""
    return Agg(column=col(field=field, **kwargs), operator=operator)


def join(operator: str, *operands: Predicate) -> Join:
    """Create a boolean combination of predicates."""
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
    if agg is None:
        projection = column
    elif isinstance(agg, Agg):
        projection = agg
    else:
        projection = Agg(column=column, operator=agg)
    #
    return Select(columns=(projection,), where=select_where, groupby=groupby)
