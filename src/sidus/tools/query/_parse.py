"""Builds the query IR from loose user input.

Every "a string, a mapping, or a list of those" shape accepted by element
resolvers and plotting entry points is normalized here, so the models in
:mod:`sidus.tools.query._expr` stay strict and validate structure only. Keeping
the two apart means a malformed user config fails with a message about the
config, not a pydantic error about a discriminated union.

Two entry points, because the same input shape means different things in
different positions: :func:`parse_predicate` builds a filter, and
:func:`parse_columns` builds a projection list.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    Join,
    Predicate,
    PredicateExpression,
    Select,
    Where,
    _is_seq,
    col,
)
from sidus.tools.query._types import AggregateOperator, LogicalOperator

KEY_ERROR = (
    "Query for '%s' received both a named '%s' and an alias with different "
    "values: '%s' and '%s'."
)
TYPE_ERROR = (
    "Query entries must be a string, mapping, or list/tuple of strings or mappings; got %s."
)
AGG_KEY = "agg"

#: Mapping keys that introduce a logical grouping rather than a field name.
LOGICAL_KEYS: dict[str, LogicalOperator] = {
    LogicalOperator.AND.value: LogicalOperator.AND,
    LogicalOperator.OR.value: LogicalOperator.OR,
    LogicalOperator.NOT.value: LogicalOperator.NOT,
    LogicalOperator.XOR.value: LogicalOperator.XOR,
}


def _join(operator: LogicalOperator, operands: tuple[Predicate, ...]) -> Predicate | None:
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


def _column_from_mapping(mapping: Mapping[str, Any]) -> Column:
    """Build a column from a mapping of its fields, ignoring predicate keys."""
    fields = set(Column.model_fields) - {"kind"}
    return col(**{key: value for key, value in mapping.items() if key in fields})


def _where_from_mapping(mapping: Mapping[str, Any]) -> Where:
    """Build a comparison from a flat ``{field, value, operator, ...}`` mapping."""
    return Where(
        column=_column_from_mapping(mapping),
        value=mapping.get(Where.VALUE),
        operator=mapping.get(PredicateExpression.OPERATOR),
    )


def _entry_predicate(field: str, value: Any) -> Predicate:
    """Expand one ``field -> value`` entry into a predicate.

    The value may itself be a built predicate, a configuration mapping, or a
    plain value to compare against.
    """
    if isinstance(value, PredicateExpression):
        return value
    if isinstance(value, Mapping):
        merged = dict(value)
        named = merged.pop(Column.FIELD, None)
        if named is not None and named != field:
            raise ValueError(KEY_ERROR % (field, Column.FIELD, field, named))
        return _where_from_mapping({Column.FIELD: field, **merged})
    return Where(column=col(field=field), value=value)


def _logical_predicate(operator: LogicalOperator, content: Any) -> Predicate | None:
    """Parse the body of an ``{"and": ...}``-style grouping."""
    if operator == LogicalOperator.NOT:
        operand = parse_predicate(content)
        return None if operand is None else Join(operator=operator, operands=(operand,))
    items = content if _is_seq(content) else [content]
    return _join(operator, tuple(parse_predicate(item) for item in items))


def parse_predicate(obj: Any) -> Predicate | None:
    """Build a predicate from loose user input.

    Args:
        obj: ``None``, a field name, a built predicate, a mapping of field
            names to values or configuration mappings, a flat
            ``{"field": ..., "value": ...}`` mapping, an
            ``{"and"|"or"|"not"|"xor": ...}`` grouping, or a sequence of any of
            those. Sequences combine with OR; sibling keys in one mapping
            combine with AND.

    Returns:
        The predicate, or ``None`` when the input constrains nothing.

    Raises:
        TypeError: If an entry is not a string, mapping, or sequence.
        ValueError: If a nested ``field`` contradicts the key naming it.

    Examples:
        >>> parse_predicate("phenotype")
        Where(column=Column(field='phenotype'), value=None, ...)
        >>> parse_predicate({"phenotype": ["CD8", "Treg"]}).operator
        <Operator.IN: 'isin'>
        >>> parse_predicate([{"a": 1}, {"b": 2}]).operator
        <LogicalOperator.OR: 'or'>
    """
    if obj is None:
        return None
    if isinstance(obj, PredicateExpression):
        return obj
    if isinstance(obj, str):
        obj = col(field=obj)
    if isinstance(obj, Column):
        # A bare column names a field without constraining it.
        return Where(column=obj, value=None)
    if _is_seq(obj):
        return _join(LogicalOperator.OR, tuple(parse_predicate(item) for item in obj))
    if not isinstance(obj, Mapping):
        raise TypeError(TYPE_ERROR % type(obj).__name__)
    #
    if not obj:
        return None
    if len(obj) == 1:
        key, content = next(iter(obj.items()))
        if isinstance(key, str) and key.lower() in LOGICAL_KEYS:
            return _logical_predicate(LOGICAL_KEYS[key.lower()], content)
    if Column.FIELD in obj:
        return _where_from_mapping(obj)
    #
    return _join(
        LogicalOperator.AND,
        tuple(_entry_predicate(field, value) for field, value in obj.items()),
    )


def _projection_from_mapping(mapping: Mapping[str, Any]) -> Expr:
    """Build one projection item from a configuration mapping."""
    column = _column_from_mapping(mapping)
    aggregator = mapping.get(AGG_KEY)
    if aggregator is None:
        return column
    if isinstance(aggregator, Agg):
        return aggregator
    return Agg(column=column, operator=AggregateOperator(aggregator))


def parse_columns(obj: Any) -> tuple[Expr, ...]:
    """Build a projection list from loose user input.

    Unlike :func:`parse_predicate`, values here name what to *select* rather
    than what to filter on, so a mapping's values configure their column
    instead of constraining it.

    Args:
        obj: ``None``, a field name, a built column/aggregation/alias, a
            configuration mapping, or a sequence of those.

    Returns:
        The projected expressions, in input order.

    Raises:
        TypeError: If an entry is not a string, mapping, or sequence.

    Examples:
        >>> parse_columns("phenotype")
        (Column(field='phenotype', ...),)
        >>> parse_columns({"score": {"agg": "mean"}})
        (Agg(column=Column(field='score', ...), operator=<AggregateOperator.MEAN: 'mean'>),)
    """
    if obj is None:
        return ()
    if isinstance(obj, Column | Agg | Alias):
        return (obj,)
    if isinstance(obj, Select):
        return tuple(obj.columns)
    if isinstance(obj, str):
        return (col(field=obj),)
    if _is_seq(obj):
        return tuple(item for entry in obj for item in parse_columns(entry))
    if not isinstance(obj, Mapping):
        raise TypeError(TYPE_ERROR % type(obj).__name__)
    #
    if not obj:
        return ()
    if Column.FIELD in obj:
        return (_projection_from_mapping(obj),)
    #
    projections = []
    for field, config in obj.items():
        if isinstance(config, Column | Agg | Alias):
            projections.append(config)
        elif isinstance(config, Mapping):
            projections.append(_projection_from_mapping({Column.FIELD: field, **config}))
        else:
            projections.append(col(field=field))
    return tuple(projections)
