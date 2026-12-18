"""Factories that build the query expression IR programmatically.

Each lowercase factory builds one query node; :func:`~.select` combines clauses into a
reusable plan for :func:`~.query` to execute.
"""

from collections.abc import Mapping, Sequence
from numbers import Number
from typing import Any

from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    IndexedBy,
    Join,
    Logical,
    Predicate,
    Projection,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools._query._parser import _ParseQueryInput
from sidus.tools._query._types import (
    AggregateOperator,
    GroupOrder,
    GroupPairing,
    JoinType,
    LogicalOperator,
    Operator,
)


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
        layer_name: The table layer to read values from, ``X`` when omitted.
        table_key: The container holding the field -- ``"obs"``, ``"var"``,
            ``"obsm"`` and so on. Resolved from the table when omitted.
        table_name: The table the column resolves against.
        dtype: The table's :term:`datatype_key` to require, matched via
            :func:`~.get_sidus_keys`; gates whether the column applies to a table.
        instance_key: The table column, or pair of columns, naming the instance each
            table row annotates. On a join's ``right`` column it takes the place of the
            table's declared instance key in binding the table, a pair binding as a
            compound key.
        namespace: A backend specific namespace for the column to resolve against.
        region_key: The table column naming the element each table row annotates. On a
            join's ``right`` column it takes the place of the table's declared region
            key, both to find the annotating table and to keep only its rows for the
            element.
        **kwargs: Accepts the aliases ``var_column`` and ``obs_column`` for the
            ``id_column``. Also accepts ``indexed_by``, the field or fields whose values
            are positions within each row's values of ``field``, and ``slots``, the
            positions of those index fields to read; see :func:`~.indexed_by` for their
            forms. A column read through index fields is labeled in query output by its
            field followed by those fields in brackets, comma-separated; give it an
            :func:`~.alias` to name it otherwise.

    Returns:
        The :class:`~.Column`.

    Raises:
        ValueError: When the aliases conflict, ``slots`` is given without ``indexed_by``,
            or a slot is not a non-negative int, a sequence of them, or a slice with
            non-negative bounds and a positive step.

    Examples:
        >>> col("phenotype").field
        'phenotype'
        >>> col("gene", table_key="var").table_key
        'var'
        >>> col("airr:locus", indexed_by="chain_indices:VJ", slots=0).output_label
        'airr:locus[chain_indices:VJ]'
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
    reduction: str = AggregateOperator.ALL,
    where: Predicate | None = None,  # pylint: disable=redefined-outer-name
    **column_fields,
) -> Agg:
    """Create an aggregation expression.

    Args:
        field: The field being reduced, as a name or an already-built value
            expression. ``None`` reduces whatever ``**column_fields``
            addresses on its own, such as a whole layer. A built reduction of a field
            holding a variable number of values per row is that field's per-row value,
            so ``agg(agg("col", "mean"), "mean")`` reduces each row first and then
            reduces the per-row values.
        reduction: The reduction. ``any`` and ``all`` reduce a predicate to a mask;
            ``sum``, ``count``, ``nunique``, ``mean``, ``min``, and ``max`` reduce values,
            where ``count`` counts the values that are present and ``nunique`` the distinct
            values among them. See the note below for the shape each reduction takes.
        where: The reduction's own filter, a built predicate such as :func:`~.where`. The
            reduction reads only the entries of the field the filter keeps, and an entry
            whose filter value is missing is not kept. Every row and group stays in the
            result, and one with nothing kept yields the value of a row with no present
            values, so several reductions of one field may each carry their own filter in
            one plan. In a mapping the filter is the ``where`` key of an ``agg`` mapping,
            as in ``{"umi": {"agg": {"operator": "sum", "where": {"locus": "TRB"}}}}``. A
            filter with one value per row applies to any field; any other filter applies to
            a field of its own shape.
        **column_fields: Column field data to locate the field in
            an abstract store.

    Returns:
        The :class:`~.Agg`.

    Raises:
        ValueError: When ``field`` is a reduction of a reduction or is given with
            ``**column_fields``, or when ``where`` is not a predicate.

    .. note::

        Variable-length fields reduce their present values row by row. Empty rows yield
        ``False`` for ``any`` and ``all``, ``0`` for ``sum``, ``count``, and ``nunique``,
        and ``NaN`` for ``mean``, ``min``, and ``max``. Multi-column stores reduce across
        columns; matrices and layers reduce onto the query axis. ``nunique`` supports
        columns, matrix/layer features, and variable-length fields. ``min`` and ``max``
        require numeric values for grouped or variable-length data.

    Examples:
        >>> agg("score", "mean").operator
        <AggregateOperator.MEAN: 'mean'>
        >>> agg("score", "mean").column.field
        'score'
        >>> agg(agg("score", "mean"), "max").column.operator
        <AggregateOperator.MEAN: 'mean'>
        >>> agg("umi", "sum", where=where("locus", "TRB")).where.value
        'TRB'
    """
    if isinstance(field, Agg) and not column_fields and not isinstance(field.column, Agg):
        return Agg(column=field, operator=reduction, where=where)
    reduced = ValueExpression.as_projection(field, reduction, **column_fields)
    if where is None:
        return reduced
    return Agg(column=reduced.column, operator=reduced.operator, where=where)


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


def indexed_by(
    column: str | Column,
    indexed_by: str | Sequence[str],  # pylint: disable=redefined-outer-name
    slots: int | slice | Sequence[int] | None = None,
) -> IndexedBy:
    """Create a mask that is true at the records of a field that index fields name.

    The mask has the per-row structure of ``column``'s store and is true at exactly the
    records ``col(column, indexed_by=indexed_by, slots=slots)`` reads, so it filters,
    masks, or cuts every field of that store by the records the index names. It is a
    predicate like :func:`~.where`, usable as a plan's filter, as a reduction's own filter
    in :func:`~.agg`, or as an operand of :func:`~.and_`, :func:`~.or_`, and
    :func:`~.not_`.

    Args:
        column: A field holding a variable number of values per row, as a name or a built
            column, read only for its per-row structure.
        indexed_by: The integer field, or fields, naming the records. Each index value is
            a position in its row's records, where ``-1`` names the row's last record.
            Several index fields join in the order given, each row's lists end to end, so
            with two index fields of two values each, slot ``2`` is the first value of the
            second field.
        slots: The positions of the joined index lists that mark, counted from their start.
            An int marks at most one record per row; ``None`` (every position), a slice, or
            a sequence of ints may mark several. A missing index value, and a slot past a
            row's end, marks nothing.

    Returns:
        The :class:`~.IndexedBy`.

    Raises:
        ValueError: When ``column`` is read through index fields, or a slot is not a
            non-negative int, a sequence of them, or a slice with non-negative bounds and a
            positive step.
        IndexError: When the plan runs and an index value is a position past its row's
            end.

    Examples:
        >>> indexed_by("airr:umi_count", "chain_indices:VJ", slots=0).indexed_by
        ('chain_indices:VJ',)
    """
    return IndexedBy(column=column, indexed_by=indexed_by, slots=slots)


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
            ``table_name`` names the annotating table and whose ``region_key`` and
            ``instance_key`` take the place of the table's declared keys, or ``None``
            for the resolver to supply.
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


def groupby(
    *keys: str | Column | Mapping[str, Any],
    groups: Sequence[Any] | str | bytes | Number | None = None,
    order: str = GroupOrder.SORTED,
    pairing: str = GroupPairing.GRID,
) -> GroupBy:
    """Create a grouping for the ``groupby`` position of a plan or a query.

    Raw grammar at that position names keys only and takes the defaults; build the grouping
    here to set ``groups``, ``order``, or ``pairing``. Beside a grouping, every projection is
    a key or a reduction.

    Args:
        *keys: The grouping keys, in order, as field names, mappings that locate a field,
            or built columns. Label a key where it is projected, as
            ``col("leiden").alias("cluster")``.
        groups: The values of each key to return, in order. Give one value or a sequence of
            values for a single key, and one sequence of values per key, in key order, for
            several keys. A group the selection lacks takes each reduction's identity, and
            ``None`` returns the observed groups.
        order: How the groups are ordered when ``groups`` is not given, ``sorted`` by
            category order for a categorical key and by value otherwise, or ``first_seen``
            by each group's first row.
        pairing: How the values in ``groups`` combine into groups for several keys.
            ``grid`` returns every combination, ordered by the first key's values and then
            the next key's. ``zip`` pairs the values by position, so each key lists the same
            number of values.

    Returns:
        The :class:`~.GroupBy`.

    Raises:
        QueryPlanShapeError: If a key pairs a field with values, carries a label, or is given
            more than once; if ``groups`` does not list one sequence of values per key; or if
            it holds ``None``, since a missing key value names no group.

    Examples:
        >>> groupby("leiden", groups=["0", "1"], order="first_seen").groups
        (('0', '1'),)
        >>> regions, phenotypes = ["tumor", "immune"], ["cd8", "foxp3"]
        >>> groupby("region", "phenotype", groups=[regions, phenotypes]).groups
        (('tumor', 'immune'), ('cd8', 'foxp3'))
        >>> groupby("leiden").order
        <GroupOrder.SORTED: 'sorted'>
    """
    return GroupBy(
        keys=_ParseQueryInput.parse_keys(keys), groups=groups, order=order, pairing=pairing
    )


def select(
    field: str | Projection | None = None,
    value: Any = None,
    operator: str | Operator | None = None,
    reduction: str | AggregateOperator | None = None,
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    groupby: (  # pylint: disable=redefined-outer-name
        str | Projection | GroupBy | Mapping[str, Any] | list | tuple | None
    ) = None,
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
        groupby: The grouping, as key names, mappings locating keys, a list of those, or
            a built :func:`~.groupby` carrying a group sequence or order.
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
