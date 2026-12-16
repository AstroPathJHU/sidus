"""Traversal helpers for query expression trees.

Convenience tools over the IR in :mod:`~._expr`, kept beside the nodes rather
than on them so the IR carries only structure and validation.
"""

from collections.abc import Iterator

from sidus.shared._constants import QueryCONST
from sidus.tools._query._expr import (
    Agg,
    Expr,
    Logical,
    Predicate,
)
from sidus.tools._query._types import LogicalOperator


def walk(expr: Expr, *, reduction_filters: bool = False) -> Iterator[Expr]:
    """Yield ``expr`` and every sub-expression, depth-first.

    A node is yielded before its children, and a field holding a tuple of expressions is
    traversed in order. Fields holding anything other than an expression -- a literal
    value, an operator, the discriminator -- are skipped, and so is a reduction's own
    filter unless ``reduction_filters``.
    """
    yield expr
    for name in list(type(expr).model_fields):
        if name == QueryCONST.WHERE and isinstance(expr, Agg) and not reduction_filters:
            continue
        value = getattr(expr, name, None)
        children = value if isinstance(value, tuple) else (value,)
        for child in children:
            if isinstance(child, Expr):
                yield from walk(child, reduction_filters=reduction_filters)


def walk_filtered(
    expr: Expr,
    expr_type: type | None = None,
    attr: str | None = None,
    *,
    reduction_filters: bool = False,
) -> Iterator[Expr]:
    """Yield the tree's expressions, narrowed by node type and/or set attribute.

    ``expr`` itself is yielded first when it matches. ``expr_type`` keeps only nodes of
    that type; ``attr`` keeps only nodes with a non-``None`` value for that attribute.
    ``reduction_filters`` is passed to :func:`~.walk`.
    """
    nodes = walk(expr, reduction_filters=reduction_filters)
    if expr_type is None and attr is None:
        yield from nodes
    else:
        yield from (
            node
            for node in nodes
            if (expr_type is None or isinstance(node, expr_type))
            and (attr is None or getattr(node, attr, None) is not None)
        )


def conjuncts(predicate: Predicate | None) -> tuple[Predicate, ...]:
    """The top-level ``and`` conjuncts of ``predicate``, nested ``and`` flattened.

    An ``or`` or ``not`` is one conjunct, kept whole; ``None`` has none.
    """
    if predicate is None:
        return ()
    if isinstance(predicate, Logical) and predicate.operator == LogicalOperator.AND:
        return tuple(c for operand in predicate.operands for c in conjuncts(operand))
    return (predicate,)
