"""Programmatic constructors for query expressions.

Each factory builds one :mod:`~._expr` node directly and is used by the query
facade to construct a plan without going through raw grammar. Normalizing raw
grammar -- strings, mappings, lists -- is a separate concern, owned by
:class:`~._ParseQueryInput`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    Join,
    Logical,
    Predicate,
    Projection,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools.query._parser import _ParseQueryInput
from sidus.tools.query._query import Query
from sidus.tools.query._types import AggregateOperator, JoinType, LogicalOperator, Operator


def col(
    field: str | None = None,
    id_column: str | None = None,
    layer_name: str | None = None,
    table_key: str | None = None,
    table_name: str | None = None,
    dtype: str | None = None,
    instance_key: str | tuple[str, str] | None = None,
    namespace: str | None = None,
    region_key: str | None = None,
    **kwargs,
) -> Column:
    """Create a column expression.

    The parameter order matches :class:`~.Column`'s field order, so a positional
    call and a ``Column(...)`` call address the same things.

    Args:
        field: The name the column addresses, or ``None`` for a column named
            only by its other fields, such as a whole layer.
        id_column: The ``var`` or ``obs`` column that identifies ``field``, when the
            feature is named by something other than its index.
        layer_name: The layer to read values from instead of the primary matrix.
        table_key: The container holding the field -- ``"obs"``, ``"var"``,
            ``"obsm"`` and so on. Resolved from the table when omitted.
        table_name: The table the column resolves against.
        dtype: The table's :term:`datatype_key` to require, matched via
            :func:`~.get_sidus_keys`; gates whether the column applies to
            a table rather than naming a value dtype.
        instance_key: The column, or pair of columns, naming the table's instance
            grain -- one row per annotated instance. A grain assertion the caller
            makes, verified against the table's declared keys.
        namespace: A backend specific namespace for the column to resolve against.
        region_key: The annotating table's region-key field, or ``None`` for a
            column the element holds itself.
        **kwargs: Accepts the aliases ``var_column`` and ``obs_column`` for the
            ``id_column``. Only one of these three should be provided. If more
            than one is provided and they don't match a validation error is raised.

    Returns:
        The :class:`~.Column`.

    Examples:
        >>> col("phenotype").field
        'phenotype'
        >>> col("gene", table_key="var").table_key
        'var'
    """
    return Column(
        field=field,
        id_column=id_column,
        layer_name=layer_name,
        table_key=table_key,
        table_name=table_name,
        dtype=dtype,
        instance_key=instance_key,
        namespace=namespace,
        region_key=region_key,
        **kwargs,
    )


def alias(expression: Expr, label: str) -> Alias:
    """Create an alias for an expression.

    Args:
        expression: The expression to alias.
        label: The label to use for the alias.

    Returns:
        The :class:`~.Alias`.

    Examples:
        >>> alias(col("score"), "avg_score").label
        'avg_score'
    """
    return Alias(expression=expression, label=label)


def agg(
    field: str | Projection | None = None,
    reduction: str | AggregateOperator = AggregateOperator.ALL,
    **column_fields,
) -> Agg:
    """Create an aggregation expression.

    Args:
        field: The field being reduced, as a name or an already-built value
            expression. ``None`` reduces whatever ``**column_fields``
            addresses on its own, such as a whole layer. A prebuilt
            :class:`~.Agg` cannot be re-reduced here; the factory always
            carries a reduction, so passing one raises.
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
    return ValueExpression.as_projection(field, reduction, **column_fields)


def where(
    field: str | Projection | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    reduction: str | AggregateOperator | None = None,
    **column_fields,
) -> Where:
    """Create a comparison expression.

    Args:
        field: The name of the field to compare against, or a built
            projection to compare as given.
        value: The literal to compare against, or an expression compared
            element-wise by the backend; membership and ``between`` take literals
            only. ``None`` and ``"*"`` leave the comparison unconstrained.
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
        >>> where("a", value=col("b"), operator=">").value.field
        'b'
    """
    column = ValueExpression.as_projection(field, reduction, **column_fields)
    return Where(column=column, operator=operator, value=value)


def logical(
    operands: Predicate | Sequence[Predicate | None] | None,
    operator: LogicalOperator | str = LogicalOperator.AND,
) -> Predicate | None:
    """Combine operands, collapsing a single-operand case.

    Args:
        operands: The predicates. ``None`` entries are dropped.
        operator: The logical operator combining them.

    Returns:
        The logical node, a single operand (if there is only one), or ``None``.

    Examples:
        >>> logical((where("a", 1), None)) == where("a", 1)
        True
        >>> logical((where("a", 1), where("b", 2)), "or").operator
        <LogicalOperator.OR: 'or'>
    """
    return Logical.safe_join(operands, operator)


def and_(*operands: Predicate) -> Logical:
    """Create an AND logical expression.

    Args:
        *operands: The predicates being combined.

    Returns:
        The :class:`~.Logical`.

    Examples:
        >>> and_(where("a", 1), where("b", 2)).operator
        <LogicalOperator.AND: 'and'>
    """
    return Logical(operands=operands, operator=LogicalOperator.AND)


def or_(*operands: Predicate) -> Logical:
    """Create an OR logical expression.

    Args:
        *operands: The predicates being combined.

    Returns:
        The :class:`~.Logical`.

    Examples:
        >>> or_(where("a", 1), where("b", 2)).operator
        <LogicalOperator.OR: 'or'>
    """
    return Logical(operands=operands, operator=LogicalOperator.OR)


def not_(operand: Predicate) -> Logical:
    """Create a NOT logical expression.

    Args:
        operand: The predicate being negated.

    Returns:
        The :class:`~.Logical`.

    Examples:
        >>> not_(where("a", 1)).operator
        <LogicalOperator.NOT: 'not'>
    """
    return Logical(operands=(operand,), operator=LogicalOperator.NOT)


def join(
    left: Projection | Mapping[str, Any] | None = None,
    left_on: str | tuple[str, str] | None = None,
    right: Projection | Mapping[str, Any] | None = None,
    right_on: str | tuple[str, str] | None = None,
    how: str | JoinType = JoinType.INNER,
) -> Join:
    """Create a relational join between the spatial relation and an annotation relation.

    Any subset of the slots builds a partial join the resolver completes; ``how`` alone
    states the policy.

    Args:
        left: The expression evaluated on the spatial relation, or ``None`` for the
            resolver to supply.
        left_on: The spatial relation's binding key -- a column name, or a pair of
            names for a compound key -- or ``None`` for the resolver to derive.
        right: The expression evaluated on the annotation relation, whose column's
            ``table_name`` names the annotating table, or ``None`` for the resolver to
            supply.
        right_on: The annotation relation's binding key, matching ``left_on`` in
            arity, or ``None`` for the resolver to derive.
        how: The join policy -- ``inner`` or ``left``.

    Returns:
        The :class:`~.Join`.

    Examples:
        >>> join(col("a"), "a", col("b", table_name="t"), "b", how="left").is_resolved
        True
        >>> join(how="left").is_resolved
        False
    """
    return Join(left=left, left_on=left_on, right=right, right_on=right_on, how=how)


def select(
    field: str | Projection | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    reduction: str | AggregateOperator | None = None,
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    groupby: str | Projection | Mapping[str, Any] | list | tuple | None = None,
    how: str | JoinType | None = None,
    join: Join | Mapping[str, Any] | None = None,  # pylint: disable=redefined-outer-name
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
        how: The join policy for the common annotation case.
        join: An explicit relational join, built or as raw join grammar; exclusive
            with ``how``.
        **column_fields: Column field data which helps locate the field in an abstract store.

    Returns:
        A :class:`~.Select` with one projected column, an optional filter, and grouping.

    Examples:
        >>> select("phenotype", value="CD8").where.value
        'CD8'
    """
    if field is not None or reduction or value is not None or operator or column_fields:
        column_fields = ValueExpression.as_projection(field, reduction, **column_fields)
        column_fields = Where(column=column_fields, operator=operator, value=value)
    return _ParseQueryInput.parse_inputs(
        column=column,
        where=where,
        groupby=groupby,
        column_fields=column_fields,
        join=join,
        how=how,
    )


def query(
    *args,
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    groupby: str | Projection | Mapping[str, Any] | list | tuple | None = None,
    how: str | JoinType | None = None,
    join: Join | Mapping[str, Any] | None = None,  # pylint: disable=redefined-outer-name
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
        how: The join policy for the common annotation case.
        join: An explicit relational join, built or as raw join grammar; exclusive
            with ``how``.
        **column_fields: Other keyword arguments for a single column input.
            These can be passed for a single column.

    Returns:
        The :class:`~.Query`.

    Examples:
        >>> query(where={"group": "A"}).map.where.column.field
        'group'
    """
    selectable = select(
        *args, column=column, where=where, groupby=groupby, how=how, join=join, **column_fields
    )
    return Query(selectable)
