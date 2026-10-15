"""Data filters and queries for the sidus library.

The public surface has three parts: the expression IR -- :class:`~.Expr` and
its concrete nodes (:class:`~.Column`, :class:`~.Where`, :class:`~.Logical`,
:class:`~.Agg`, :class:`~.Alias`, :class:`~.Join`, :class:`~.Select`), plus the
:data:`~.Predicate`, :data:`~.Projection`, and :data:`~.Expression` unions
that type them; :class:`~.Query`, the immutable, provenance-carrying wrapper
around a :class:`~.Select` root; and the lowercase factories in
:mod:`~.query.dsl` that build the IR programmatically.

A :class:`~.Join` relates the spatial relation to an annotating table through five
fields: ``left`` and ``right`` evaluate each side, ``left_on`` and ``right_on`` are the
binding keys the sides align on, and ``how`` is the policy. Any subset is a valid partial
join for the resolver to complete.
"""

from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    Expression,
    Join,
    Logical,
    Predicate,
    Projection,
    Select,
    Where,
)
from sidus.tools.query._query import Query
from sidus.tools.query.dsl import (
    agg,
    alias,
    and_,
    col,
    join,
    logical,
    not_,
    or_,
    query,
    select,
    where,
)

__all__ = [
    "Agg",
    "Alias",
    "Column",
    "Expr",
    "Expression",
    "Join",
    "Logical",
    "Predicate",
    "Projection",
    "Query",
    "Select",
    "Where",
    "agg",
    "alias",
    "and_",
    "col",
    "join",
    "logical",
    "not_",
    "or_",
    "query",
    "select",
    "where",
]
