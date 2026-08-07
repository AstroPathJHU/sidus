"""Same as :mod:`~._constructs`, but for composite expressions."""

from typing import Any

from sidus.tools.query._constructs import col
from sidus.tools.query._expr import (
    Agg,
    Column,
    PredicateExpression,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools.query._query_config import Query
from sidus.tools.query._types import AggregateOperator, Operator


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
    columns = (ValueExpression.from_entry(column, agg),)
    return Select(columns=columns, where=value, groupby=groupby)


def query(**kwargs: Any) -> Query:
    """Create a query from a flat keyword configuration.

    A function-shaped alias for the keyword form of :class:`Query`, matching
    the lowercase factories in :mod:`sidus.tools.query._expr`.

    Args:
        **kwargs: Clause keys and column coordinates, as a flat mapping.

    Returns:
        The query.
    """
    return Query(**kwargs)
