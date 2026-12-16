"""Data filters and queries for the sidus library.

The package exposes the expression IR and :class:`~.Query`, the immutable,
provenance-carrying wrapper around a :class:`~.Select` root. The lowercase factories
build the IR programmatically.

A :class:`~.Join` relates the spatial relation to an annotating table through five
fields: ``left`` and ``right`` evaluate each side, ``left_on`` and ``right_on`` are the
binding keys the sides align on, and ``how`` is the policy. Any subset is a valid partial
join for the resolver to complete.
"""

from sidus.tools._query._dsl import (
    agg,
    alias,
    and_,
    col,
    groupby,
    indexed_by,
    join,
    logical,
    not_,
    or_,
    select,
    where,
)
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    Expression,
    GroupBy,
    IndexedBy,
    Join,
    Logical,
    Predicate,
    Projection,
    Select,
    Where,
)
from sidus.tools._query._query import Query

__all__ = [
    "Agg",
    "Alias",
    "Column",
    "Expr",
    "Expression",
    "GroupBy",
    "IndexedBy",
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
    "groupby",
    "indexed_by",
    "join",
    "logical",
    "not_",
    "or_",
    "select",
    "where",
]
