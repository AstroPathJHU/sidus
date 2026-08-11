"""Programmatic constructors for query expressions.

Each factory builds one :mod:`~._expr` node directly and is used by the query
facade to construct a plan without going through raw grammar. Normalizing raw
grammar -- strings, mappings, lists -- is a separate concern, owned by
:class:`~._ParseQueryInput`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from sidus.logging.exceptions._base_exceptions import SidusValueError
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

BOTH_ID_COLUMNS_ERROR = (
    "Received both 'var_column' (%r) and 'obs_column' (%r). A column has "
    "one identifying column; pass exactly one."
)
"""Message raised when ``col`` is given identifying columns on both axes."""


def col(
    field: str | None = None,
    var_column: str | None = None,
    obs_column: str | None = None,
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
            feature is named by something other than its index. A column has
            one identifying column; pass at most one of ``var_column``/``obs_column``.
        obs_column: The ``obs`` column that identifies ``field``, when the
            observation is named by something other than its index. A column has
            one identifying column; pass at most one of ``var_column``/``obs_column``.
        layer_name: The layer to read values from instead of the primary matrix.
        table_key: The container holding the field -- ``"obs"``, ``"var"``,
            ``"obsm"`` and so on. Resolved from the table when omitted.
        table_name: The table the column resolves against.
        dtype: The table's :term:`datatype_key` to require, matched via
            :func:`~.get_sidus_keys`; gates whether the column applies to
            a table rather than naming a value dtype.
        instance_key: The column, or pair of columns, joining this table to the
            element it annotates.
        namespace: A backend specific namespace for the column to resolve against.

    Returns:
        The :class:`~.Column`.

    Raises:
        SidusValueError: If both ``var_column`` and ``obs_column`` are given.

    Examples:
        >>> col("phenotype").field
        'phenotype'
        >>> col("gene", table_key="var").table_key
        'var'
    """
    if var_column is not None and obs_column is not None:
        raise SidusValueError(BOTH_ID_COLUMNS_ERROR, (var_column, obs_column))
    return Column(
        field=field,
        layer_name=layer_name,
        id_column=var_column or obs_column,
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
        field: The field being reduced, as a name or an already-built value
            expression. ``None`` reduces whatever ``**column_fields``
            addresses on its own, such as a whole layer.
        reduction: The reduction -- ``all``, ``any`` or ``mean``.
        **column_fields: Column field data to locate the field in
            an abstract store.

    Returns:
        The :class:`~.Agg`.

    Examples:
        >>> agg("score", "mean").operator
        <AggregateOperator.MEAN: 'mean'>
        >>> agg("score", "mean").column.field
        'score'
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
        field: The name of the field to compare against.
        value: The literal to compare against. ``None`` and ``"*"`` leave the
            comparison unconstrained.
        operator: The comparison, defaulting to ``eq`` -- or to ``isin`` when
            ``value`` is a sequence.
        reduction: The reduction to apply to the field.
        **column_fields: Column field data which helps locate the field in
            an abstract store.

    Returns:
        The :class:`~.Where`.

    Examples:
        >>> where("score", 1, ">").operator
        <Operator.GT: 'gt'>
        >>> where("phenotype", ["CD8", "Treg"]).operator
        <Operator.IN: 'isin'>
    """
    column = ValueExpression.from_entry(field, reduction, **column_fields)
    return Where(column=column, operator=operator, value=value)


def join(
    operands: Predicate | Sequence[Predicate | None] | None,
    operator: LogicalOperator | str = LogicalOperator.AND,
) -> Predicate | None:
    """Combine operands, collapsing a single-operand case.

    Args:
        operands: The predicates. ``None`` entries are dropped.
        operator: The logical operator combining them.

    Returns:
        The join, a single operand (if there is only one), or ``None``.

    Examples:
        >>> join((where("a", 1), None)) == where("a", 1)
        True
        >>> join((where("a", 1), where("b", 2)), "or").operator
        <LogicalOperator.OR: 'or'>
    """
    return Join.safe_join(operands, operator)


def and_(*operands: Predicate) -> Join:
    """Create an AND join expression.

    Args:
        *operands: The predicates being combined.

    Returns:
        The :class:`~.Join`.

    Examples:
        >>> and_(where("a", 1), where("b", 2)).operator
        <LogicalOperator.AND: 'and'>
    """
    return Join(operands=operands, operator=LogicalOperator.AND)


def or_(*operands: Predicate) -> Join:
    """Create an OR join expression.

    Args:
        *operands: The predicates being combined.

    Returns:
        The :class:`~.Join`.

    Examples:
        >>> or_(where("a", 1), where("b", 2)).operator
        <LogicalOperator.OR: 'or'>
    """
    return Join(operands=operands, operator=LogicalOperator.OR)


def not_(operand: Predicate) -> Join:
    """Create a NOT join expression.

    Args:
        operand: The predicate being negated.

    Returns:
        The :class:`~.Join`.

    Examples:
        >>> not_(where("a", 1)).operator
        <LogicalOperator.NOT: 'not'>
    """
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
        where: The filter -- a field name, mapping, sequence of clauses, or
            an already-built predicate. Combines with the comparison
            ``field``/``value``/``operator`` describe, when that comparison
            is not a no-op.
        groupby: The columns to group by.
        **column_fields: Column field data which helps locate the field in an abstract store.

    Returns:
        A :class:`~.Select` with one projected column, an optional filter, and grouping.

    Examples:
        >>> select("phenotype", value="CD8").where.value
        'CD8'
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

    A function-shaped alias for the keyword form of :class:`~.Query`,
    pairing with it the way the other lowercase factories in this module
    pair with their :mod:`~._expr` nodes.

    Args:
        *args: Additional positional arguments for a column input,
            combined with ``**column_fields`` to form an additional column.
        column: The column clause for the query.
        where: The where clause for the query.
        groupby: The groupby clause for the query.
        **column_fields: Other keyword arguments for a single column input.
            These can be passed for a single column.

    Returns:
        The :class:`~.Query`.

    Examples:
        >>> query(where={"group": "A"}).map.where.column.field
        'group'
    """
    selectable = select(*args, column=column, where=where, groupby=groupby, **column_fields)
    return Query(selectable)
