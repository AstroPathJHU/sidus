"""Data filters and queries for the sidus library.

The package exposes two parts: the expression IR -- :class:`~.Expr` and its concrete
nodes (:class:`~.Column`, :class:`~.Where`, :class:`~.Logical`, :class:`~.Agg`,
:class:`~.Alias`, :class:`~.Join`, :class:`~.Select`), plus the :data:`~.Predicate`,
:data:`~.Projection`, and :data:`~.Expression` unions that type them; and
:class:`~.Query`, the immutable, provenance-carrying wrapper around a :class:`~.Select`
root. The lowercase factories :func:`~sidus.tools.col`, :func:`~sidus.tools.where`,
:func:`~sidus.tools.select`, and the others in :mod:`~sidus.tools._query._dsl` build the
IR programmatically; :mod:`sidus.tools` re-exports them.

A :class:`~.Join` relates the spatial relation to an annotating table through five
fields: ``left`` and ``right`` evaluate each side, ``left_on`` and ``right_on`` are the
binding keys the sides align on, and ``how`` is the policy. Any subset is a valid partial
join for the resolver to complete. :class:`~.QueryCoordinator` executes a resolved plan:
it filters the spatial frame and merges the joined table's labels onto it.
"""

from sidus.tools._query._coordinator import QueryCoordinator
from sidus.tools._query._dsl import (
    agg,
    alias,
    and_,
    col,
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
    "Join",
    "Logical",
    "Predicate",
    "Projection",
    "Query",
    "QueryCoordinator",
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
    "select",
    "where",
]
