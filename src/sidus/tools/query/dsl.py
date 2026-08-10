"""Convenience constructors for creating expressions.

They should not be used in the query parser, where raw grammar is normalized,
They are for programmatic construction of expressions, and they are used in the
query facade to provide a more user-friendly interface for building expressions.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from sidus.tools.query._expr import (
    Agg,
    Column,
    Expression,
    Join,
    Predicate,
    Projection,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools.query._parser import _ParseQueryInput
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


def agg(
    field: str | Expression | None = None,
    reduction: str | AggregateOperator = AggregateOperator.ALL,
    **column_fields,
) -> Agg:
    """Create an aggregation expression.

    Args:
        field: The name of the field to compare against.
        reduction: The reduction -- ``all``, ``any`` or ``mean``.
        **column_fields: Column field data to locate the field in
            an abstract store.

    Returns:
        The reduction.
    """
    return ValueExpression.from_entry(column=field, reduction=reduction, **column_fields)


def where(
    field: str | Projection | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    reduction: str | AggregateOperator | Agg | None = None,
    **column_fields,
) -> Where:
    """Create a comparison expression.

    Args:
        value: The literal to compare against. ``None`` and ``"*"`` leave the
            comparison unconstrained.
        operator: The comparison, defaulting to ``eq`` -- or to ``isin`` when
            ``value`` is a sequence.
        field: The name of the field to compare against.
        reduction: The reduction to apply to the field.
        **column_fields: Column field data which helps locate the field in
            an abstract store.

    Returns:
        The comparison.
    """
    column = ValueExpression.from_entry(field, reduction, **column_fields)
    return Where(column=column, operator=operator, value=value)


def join(
    operands: Predicate | Sequence[Predicate | None] | None,
    operator: LogicalOperator | str = LogicalOperator.AND,
) -> Predicate | None:
    """Combine operands, collapsing a single-operand case.

    Args:
        operator: The logical operator combining them.
        operands: The predicates. ``None`` entries are dropped.

    Returns:
        The join, a single operand (if there is only one), or ``None``.
    """
    return Join.safe_join(operands, operator)


def and_(*operands: Predicate) -> Join:
    """Create an AND join expression."""
    return Join(operands=operands, operator=LogicalOperator.AND)


def or_(*operands: Predicate) -> Join:
    """Create an OR join expression."""
    return Join(operands=operands, operator=LogicalOperator.OR)


def not_(operand: Predicate) -> Join:
    """Create a NOT join expression."""
    return Join(operands=(operand,), operator=LogicalOperator.NOT)


def select(
    field: str | Projection | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    reduction: str | AggregateOperator | Agg | None = None,
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    groupby: str | Projection | Mapping[str, Any] | list | tuple | None = None,
    **column_fields,
) -> Select:
    """Create a selection expression over one column.

    Args:
        field: The name of the field to project.
        value: The value to compare against.
        operator: The operator to use for the comparison.
        reduction: The reduction to apply to the field.
        column: The field to project or a column expression to project.
        where: The literal to filter on, or an already-built predicate to use
            as the filter outright. A built predicate carries its own operator,
            so ``operator`` is ignored in that case.
        groupby: The columns to group by.
        **column_fields: Column field data which helps locate the field in an abstract store.

    Returns:
        A :class:`~.Select` with one projected column, an optional filter, and grouping.
    """
    if field or reduction or value or operator or column_fields:
        column_fields = ValueExpression.from_entry(field, reduction, **column_fields)
        column_fields = Where(column=column_fields, operator=operator, value=value)
    return _ParseQueryInput.parse_inputs(
        column=column, where=where, groupby=groupby, column_fields=column_fields
    )


def query(
    *args,
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    groupby: str | Projection | Mapping[str, Any] | list | tuple | None = None,
    **column_fields,
) -> Query:
    """Create a query from a flat keyword configuration.

    A function-shaped alias for the keyword form of :class:`Query`, matching
    the lowercase factories in :mod:`sidus.tools.query._expr`.

    Args:
        *args: Additional positional arguments for a column input,
            combined with ``**column_fields`` to form an additional column.
        column: The column clause for the query.
        where: The where clause for the query.
        groupby: The groupby clause for the query.
        **column_fields: Other keyword arguments for a single column input.
            These can be passed for a single column.

    Returns:
        The query.
    """
    selectable = select(*args, column=column, where=where, groupby=groupby, **column_fields)
    return Query(selectable)
