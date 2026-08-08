"""Convenience constructors for creating expressions.

They should not be used in the query parser, where raw grammar is normalized,
They are for programmatic construction of expressions, and they are used in the
query facade to provide a more user-friendly interface for building expressions.
"""

from typing import Any

from sidus.tools.query._expr import (
    Agg,
    Column,
    Expr,
    Expression,
    Join,
    Predicate,
    PredicateExpression,
    Projection,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools.query._query import Query
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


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

    The parameter order matches :class:`~.Column`'s field order, so a positional
    call and a ``Column(...)`` call address the same things.

    Args:
        field: The name the column addresses, or ``None`` for a column named
            only by its other fields, such as a whole layer.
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
    field: str | Projection | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    **column_fields,
) -> Where:
    """Create a comparison expression.

    Args:
        value: The literal to compare against. ``None`` and ``"*"`` leave the
            comparison unconstrained.
        operator: The comparison, defaulting to ``eq`` -- or to ``isin`` when
            ``value`` is a sequence.
        field: The name of the field to compare against.
        **column_fields: Column field data which helps locate the field in
            an abstract store.

    Returns:
        The comparison.
    """
    if isinstance(field, ValueExpression):
        return Where(column=field, operator=operator, value=value)
    column_fields.update(name=field)
    return Where(column=column_fields, operator=operator, value=value)


def agg(
    field: str | Expression | None = None,
    operator: str | AggregateOperator = AggregateOperator.ALL,
    **column_fields,
) -> Agg:
    """Create an aggregation expression.

    Args:
        field: The name of the field to compare against.
        operator: The reduction -- ``all``, ``any`` or ``mean``.
        **column_fields: Column field data to locate the field in
            an abstract store.

    Returns:
        The reduction.
    """
    if isinstance(field, Expr):
        return Agg(column=field, operator=operator)
    column_fields.update(name=field)
    return Agg(column=column_fields, operator=operator)


def join(operator: LogicalOperator, operands: tuple[Predicate, ...]) -> Predicate | None:
    """Combine operands, collapsing a single-operand case.

    Args:
        operator: The logical operator combining them.
        operands: The predicates. ``None`` entries are dropped.

    Returns:
        The join, a single operand (if there is only one), or ``None``.
    """
    return Join.safe_join(operator, operands)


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
    agg: str | AggregateOperator | Agg | None = None,
    groupby: tuple[Column, ...] = (),
    **column_fields,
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
        **column_fields: Column field data which helps locate the field in an abstract store.

    Returns:
        A :class:`~.Select` with one projected column, an optional filter, and grouping.
    """
    column = col(field=field, **column_fields)
    #
    if value is not None and not isinstance(value, PredicateExpression):
        value = Where(column=column, operator=operator, value=value)
    #
    column = (ValueExpression.from_entry(column, agg),)
    return Select(column=column, where=value, groupby=groupby)


def query(**kwargs: Any) -> Query:
    """Create a query from a flat keyword configuration.

    A function-shaped alias for the keyword form of :class:`Query`, matching
    the lowercase factories in :mod:`sidus.tools.query._expr`.

    Args:
        **kwargs: Clause keys and column coordinates, as a flat mapping.

    Returns:
        The query.
    """
    return Query(kwargs)
