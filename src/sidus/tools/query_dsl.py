"""Build queries and run them on spatial data.

The lowercase factories :func:`~.query_dsl.col`, :func:`~.query_dsl.where`,
:func:`~.query_dsl.and_`, :func:`~.query_dsl.or_`, :func:`~.query_dsl.not_`,
:func:`~.query_dsl.logical`, :func:`~.query_dsl.alias`, :func:`~.query_dsl.agg`, and
:func:`~.query_dsl.join` each build one query node. :func:`~.query_dsl.select` combines
clauses into a reusable plan, and :func:`~.query_dsl.query` executes a query against a
:class:`~spatialdata.SpatialData` or a bare element and returns the selected data.

Every clause is written either as raw grammar -- strings, mappings, lists -- or as built
nodes, never a mix of the two in one entry. A built node combined with field inputs, a
built node nested inside a mapping, or a built aggregation given another reduction
raises. A built projection passed alone is used as given, and a built column may be
wrapped by a requested reduction.

Examples:
    .. code-block:: python

        from sidus.tools import query
        from sidus.tools.query_dsl import select, where

        plan = select(column="leiden", where=where("total_counts", 10, ">"))
        query(sdata, "pt15", tables="rna", query=plan)
        query(sdata, "pt15", shapes="spots", query=plan)
"""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging._log_constants import WARN
from sidus.logging.exceptions import QueryReturnFormError
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import AnnDataCONST, QueryCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType, ElementType
from sidus.tools._query._expr import (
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
from sidus.tools._query._parser import _ParseQueryInput
from sidus.tools._query._query import Query
from sidus.tools._query._types import AggregateOperator, JoinType, LogicalOperator, Operator
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler import ElementHandler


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


@_docstring.interpd
# pylint: disable-next=too-many-arguments, too-many-locals
def query(  # noqa: PLR0913
    data: SpatialData | ElementType,
    sampleid: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
    *,
    images: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    labels: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    shapes: str | list | Mapping[str, Any] | GeoDataFrame | None = None,
    points: str | list | Mapping[str, Any] | dd.DataFrame | None = None,
    tables: str | list | Mapping[str, Any] | AnnData | None = None,
    element_type: str | Sequence[str] | None = None,
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    groupby: str | Projection | Mapping[str, Any] | list | tuple | None = None,
    how: str | JoinType | None = None,
    join: Join | Mapping[str, Any] | None = None,  # pylint: disable=redefined-outer-name
    query: Select | Query | None = None,  # pylint: disable=redefined-outer-name
    coordinate_system: str | None = None,
    bbox: BBoxInputType | None = None,
    scale: str | int | None = None,
    axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    as_mask: bool = False,
    as_sdata: bool = False,
    **kwargs,
) -> Any:
    """Run a query and return the selected data.

    The elements to query are selected the same way as across the package, by
    ``sampleid`` and the element arguments. Naming one or more element kinds, such as
    ``tables="rna"``, queries only those kinds; ``element_type`` restricts the kinds
    without naming an element. Each element is queried by its kind:
    %{query_element_kinds}s
    The clauses are written as raw grammar or as nodes built with the factories in
    :mod:`~sidus.tools.query_dsl`, see the module notes for how the two forms combine.

    Args:
        %{data}s
        %{sampleid}s
        %{images}s
        %{labels}s
        %{shapes}s
        %{points}s
        %{tables}s
        %{element_type}s
        %{column}s
        %{where}s
        %{groupby}s
        %{how}s
        %{join}s
        %{query}s
        %{coordinate_system}s
        %{bbox}s
        scale: The scale level read from a multiscale image or label element.
        axis: The table axis a table result aligns to, ``"obs"`` for observations or
            ``"var"`` for features.
        as_mask: Whether a table returns the boolean mask of the rows its filter
            keeps. Other kinds are unaffected.
        as_sdata: Whether to return a :class:`~spatialdata.SpatialData` even when one
            element is selected.
        **kwargs: Further element properties applied to the selected elements, such as
            ``channels``.

    Returns:
        The selected element's result when one element is selected. When several are
        selected, or with ``as_sdata``, a :class:`~spatialdata.SpatialData` holding each
        element's result under its element id: shapes keep their instance index and
        transformations, points keep their attributes, and each table is a copy subset
        to the rows its filter keeps, narrowed to the projected fields. A table whose
        annotated shapes or points are also selected holds only the rows of the
        instances that remain in them.

    Raises:
        QueryReturnFormError: If ``as_mask`` is set and several elements are selected,
            or ``as_mask`` is combined with ``as_sdata``.

    Warns:
        UserWarning: When several elements are selected and ``as_sdata`` is not set.

    %{sample_elements_support}s

    Examples:
        .. code-block:: python

            from sidus.tools import query
            from sidus.tools.query_dsl import col, select, where

            labels = query(sdata, "pt15", tables="rna", column="leiden")
            mask = query(sdata, "pt15", tables="rna", where={"leiden": "0"}, as_mask=True)
            spots = query(sdata, "pt15", shapes="spots", column="leiden", how="left")
            plan = select(column=col("leiden"), where=where("leiden", ["0", "1"]))
            spots = query(sdata, "pt15", shapes="spots", query=plan)
            sample = query(sdata, "pt15", where={"leiden": "0"}, as_sdata=True)
    """
    if element_type is None:
        selectors = {
            DataElementType.IMAGES: images,
            DataElementType.LABELS: labels,
            DataElementType.SHAPES: shapes,
            DataElementType.POINTS: points,
            DataElementType.TABLES: tables,
        }
        element_type = [kind for kind, selector in selectors.items() if selector is not None]
    #
    clauses = {
        QueryCONST.COLUMN: column,
        QueryCONST.WHERE: where,
        QueryCONST.GROUPBY: groupby,
        QueryCONST.HOW: how,
        QueryCONST.JOIN: join,
        QueryCONST.QUERY: query,
        "scale": scale,
    }
    handler = ElementHandler.from_inputs(
        data,
        sampleid,
        images=images,
        labels=labels,
        shapes=shapes,
        points=points,
        tables=tables,
        element_type=element_type or None,
        coordinate_system=coordinate_system,
        bbox=bbox,
        **{key: value for key, value in clauses.items() if value is not None},
        **kwargs,
    )
    #
    element_ids = handler.element_ids
    if as_mask and len(element_ids) > 1:
        raise QueryReturnFormError(
            QueryReturnFormError.MASK_NEEDS_ONE_TABLE,
            (len(element_ids), ", ".join(element_ids)),
        )
    if len(element_ids) == 1 and not as_sdata:
        return handler.query(element_ids[0], axis=axis, as_mask=as_mask)
    #
    out = handler.query(axis=axis, as_mask=as_mask, as_sdata=True)
    if not as_sdata:
        with sidus_warning():
            warnings.warn(
                WARN.QUERY_MULTIPLE_ELEMENTS % (len(element_ids), ", ".join(element_ids)),
                UserWarning,
                stacklevel=2,
            )
    return out
