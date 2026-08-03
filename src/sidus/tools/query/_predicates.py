"""Predicates for the query module."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Number
from typing import Annotated, Any, ClassVar, Literal, Protocol, Self, TypeVar

from anndata import AnnData
from anndata import acc as ad
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sidus.logging.exceptions._base_exceptions import OperationInputError
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.utils._tables import _get_one_table_value_key, get_sidus_keys
from sidus.utils._utils import _is_seq

KEY_ERROR = (
    "Query for '%s' received both named and alias "
    "'column' with different values value: '%s' and alias: '%s'."
)


def _keys_from_nested(
    input_values: Any, fields: list[str], key: str, default_key: str
) -> dict[str, Any]:
    """Extract the keys from a nested input dictionary."""
    parsed = dict(input_values)
    flat = {key: parsed.pop(key) for key in fields if key in parsed}
    nested = parsed.get(key, {})
    if not isinstance(nested, Mapping) and nested is not None:
        nested = {default_key: nested}
        del parsed[key]
    data = flat if nested is None else {**dict(nested), **flat}
    if not data:
        return parsed
    # ensure duplicate keys were not passed
    if key in parsed and data:
        field = parsed.get(Column.FIELD, data.get(Column.FIELD, "unknown"))
        msg = KEY_ERROR % (field, data, f"{key}: {parsed[key]}")
        raise ValueError(msg)
    # add as nested if not already present
    if key not in parsed:
        parsed[key] = data
        return parsed
    # ensure it is mutable
    if isinstance(parsed.get(key), Mapping):
        parsed[key] = dict(parsed[key])
    return parsed


def _resolve_key_alias(field: str, value: Any, kwargs: dict) -> tuple[Any, dict]:
    """Resolve the value key from the field alias if both are provided."""
    has_value_alias = field in kwargs
    #
    if field not in kwargs:
        return value, kwargs, has_value_alias
    if value in (None, kwargs.get(field)):
        return kwargs.pop(field), kwargs, has_value_alias
    msg = KEY_ERROR % (field, value, kwargs[field])
    raise ValueError(msg)


T = TypeVar("T")


class _Compiler(Protocol[T]):
    """Visitor interface for traversing query expressions."""

    def compile_column(self, expr: Column) -> T:
        """Compile a column expression and return a result of type T."""
        ...

    def compile_where(self, expr: Where) -> T:
        """Compile a where expression and return a result of type T."""
        ...

    def compile_join(self, expr: Join) -> T:
        """Compile a join expression and return a result of type T."""
        ...

    def compile_aggregator(self, expr: Agg) -> T:
        """Compile an aggregator expression and return a result of type T."""
        ...

    def compile_select(self, expr: Select) -> T:
        """Compile a selection expression and return a result of type T."""
        ...


class Expr(BaseModel):
    """Base class for query expressions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def compile(self, compiler: _Compiler[T]) -> T:
        """Compile this expression using the given compiler."""
        raise NotImplementedError

    def alias(self, name: str) -> Alias:
        return Alias(self, name)


class Alias(Expr):
    """An alias for a query expression."""

    expression: Expr
    name: str


class Column(Expr):
    """A column in a table."""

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

    def compile(self, compiler: _Compiler[T]) -> T:
        """Compile this column expression using the given compiler."""
        return compiler.compile_column(self)

    def is_awkfield(
        self,
        table_key: (
            ad.MetaAcc | ad.MultiMapAcc | ad.GraphMapAcc | ad.LayerAcc | ad.LayerMapAcc | None
        ) = None,
    ) -> bool:
        """If the query has a ':' indicating it could be used for awkward access."""
        is_table_key_obsm = (table_key or self.table_key) in (None, ad.A.obsm, "obsm")
        # pylint: disable=unsupported-membership-test
        return self.field is not None and ":" in self.field and is_table_key_obsm

    def get_query_keys(
        self, table: AnnData, element_id: str | None = None, *, strict: bool = False
    ) -> ad.MetaAcc | ad.MultiMapAcc | ad.GraphMapAcc | ad.LayerAcc | ad.LayerMapAcc | None:
        """Resolve the AnnData source location containing this query's field.

        Args:
            element_id: Table element key being evaluated.
            table: Table to search for ``field``.
            strict: Whether missing fields should raise instead of returning
                ``None``.

        Returns:
            The resolved table value location, such as ``"obs"`` or
            ``"var"``, or ``None`` when this query does not apply to the
            table.

        Examples:
            >>> query = Column(field="phenotype")
            >>> query.get_query_keys(table=adata, element_id="cell_table")
            'obs'
            >>> query = Column(field="gene_name", table_key="var")
            >>> query.get_query_keys(table=adata, element_id="gene_table")
            'var'
            >>> query = Column(field="gene_id", var_column="gene_alias")
            >>> query.get_query_keys(table=adata, element_id="gene_table")
            'var'
        """
        if (None in (element_id, self.table_name) or self.table_name == element_id) and (
            None in (self.dtype, get_sidus_keys(table)[0])
            or self.dtype == get_sidus_keys(table)[0]
        ):
            args = (table, self.field, self.var_column, self.layer_name, self.table_key)
            return _get_one_table_value_key(*args, required=strict)
        return None


class PredicateExpression(Expr):
    """A query predicate base that can be evaluated on a set of values."""

    OPERATOR: ClassVar[str] = "operator"
    INVALID_BOOL: ClassVar[str] = "Use &, |, and ~ with predicates."

    def __and__(self, other: Self) -> Join:
        return Join(operator=LogicalOperator.AND, operands=(self, other))

    def __or__(self, other: Self) -> Join:
        return Join(operator=LogicalOperator.OR, operands=(self, other))

    def __invert__(self) -> Join:
        return Join(operator=LogicalOperator.NOT, operands=(self,))

    def __bool__(self) -> bool:
        raise TypeError(self.INVALID_BOOL)


class Join(PredicateExpression):
    """A boolean expression."""

    MIN_OR: ClassVar[int] = 2
    NOT_ERROR: ClassVar[str] = "'not' requires exactly one operand"
    MIN_ERROR: ClassVar[str] = "'%s' requires at least two operands"

    operands: tuple[Expr, ...]
    operator: LogicalOperator = LogicalOperator.AND
    kind: Literal["join"] = "join"

    def compile(self, compiler: _Compiler[T]) -> T:
        """Compile this boolean expression using the given compiler."""
        return compiler.compile_join(self)

    @field_validator(PredicateExpression.OPERATOR, mode="before")
    @classmethod
    def _normalize_join(cls, operator: Any) -> LogicalOperator:
        """Normalize the logical join operator."""
        return LogicalOperator.AND if operator is None else LogicalOperator(operator)

    @model_validator(mode="after")
    def validate_operands(self) -> Self:
        if self.operator == LogicalOperator.NOT and len(self.operands) != 1:
            raise ValueError(self.NOT_ERROR)

        if (
            self.operator in {LogicalOperator.AND, LogicalOperator.OR}
            and len(self.operands) < self.MIN_OR
        ):
            msg = self.MIN_ERROR % self.operator
            raise ValueError(msg)

        return self


class ColumnClause(Expr):
    """A query clause that can be applied to a column."""

    COLUMN: ClassVar[str] = "column"
    VALUE_KEY_ERROR: ClassVar[str] = (
        "Query for '%s' cannot combine nested 'operator' with '%s'='%s' and '%s'='%s'."
    )

    column: Column | None = None
    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)


class Where(ColumnClause, PredicateExpression):
    """A where expression for filtering a column."""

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

    def compile(self, compiler: _Compiler[T]) -> T:
        """Compile this where expression using the given compiler."""
        return compiler.compile_where(self)

    def is_noop(self, value: Any | None = None) -> bool:
        """Return whether this query should not constrain the query."""
        value = value or self.value
        return value is None or (isinstance(value, str) and value == self.ANY)

    @classmethod
    def _resolve_operator(
        cls, operator: str | Operator | None, value: Any
    ) -> tuple[Operator, Any]:
        """Resolve the operator from the value and operator inputs."""
        if operator is None and _is_seq(value):
            return Operator.IN, value
        #
        operator = Operator.EQ if operator is None else Operator(operator)
        if (
            operator in (Operator.IN, Operator.NOT_IN)
            and not Where.is_noop(cls, value)
            and not _is_seq(value)
        ):
            return operator, [value]
        if operator in (Operator.EQ, Operator.NE) and _is_seq(value) and len(value) == 1:
            return operator, value[0]
        return operator, value

    @model_validator(mode="before")
    @classmethod
    def _normalize_where(cls, data: Any) -> Any:
        """Validate and normalize the query operator.

        Raises:
            ValidationError: If the operator is not supported.
        """
        if not isinstance(data, Mapping):
            return data
        #
        out = dict(data)
        operator = out.get(PredicateExpression.OPERATOR)
        #
        field = dict(out.get(Column.COLUMN, {})).get(Column.FIELD)
        value, out, has_alias = _resolve_key_alias(field, out.get(Where.VALUE), out)
        if has_alias:
            out.update(value=value)
        #
        operator, value = cls._resolve_operator(operator, value)
        out.update(value=value, operator=operator)
        #
        return out

    @staticmethod
    def _is_between_invalid(operator: Operator, value: Sequence[Number]) -> bool:
        """Return whether the value is valid for a BETWEEN operator."""
        return operator == Operator.BETWEEN and (
            not _is_seq(value)
            or len(value) != Where.N_BETWEEN
            or not all(isinstance(v, Number) for v in value)
        )

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """Validate the query value based on the operator."""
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


class Agg(ColumnClause):
    """An aggregator expression."""

    operator: AggregateOperator
    kind: Literal["agg"] = "agg"

    def compile(self, compiler: _Compiler[T]) -> T:
        """Compile this aggregator expression using the given compiler."""
        return compiler.compile_aggregator(self)


class Select(ColumnClause):
    where: Where | None = None
    agg: Agg | None = None
    groupby: tuple[Column, ...] = ()

    def compile(self, compiler: _Compiler[T]) -> T:
        """Compile this aggregator expression using the given compiler."""
        return compiler.compile_select(self)


Join.model_rebuild()
Predicate = Annotated[Where | Join | Agg, Field(discriminator="kind")]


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
    """Create a where expression."""
    return Where(column=col(field=field, **kwargs), operator=operator, value=value)


def agg(field: str | None, operator: str, **kwargs) -> Agg:
    """Create an aggregator expression."""
    return Agg(column=col(field=field, **kwargs), operator=operator)


def join(operator: str, *operands: Predicate) -> Join:
    """Create a join expression."""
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
    agg: str | AggregateOperator | Agg | None = None,
    groupby: tuple[Column, ...] = (),
    **kwargs,
) -> Select:
    """Create a selection expression."""
    column = col(field=field, **kwargs)
    #
    if isinstance(value, Where) or value is None:
        select_where = value
    else:
        select_where = Where(column=column, operator=operator, value=value)
    #
    if isinstance(agg, Agg) or agg is None:
        select_agg = agg
    else:
        select_agg = Agg(column=column, operator=agg)
    #
    return Select(column=column, where=select_where, agg=select_agg, groupby=groupby)
