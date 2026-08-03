"""The compiler interface between the query IR and its backends.

A backend lowers an expression tree (:mod:`sidus.tools.query._expr`) into
whatever artifact it executes: the AnnData backend produces a
:class:`CompiledExpr` closure, a SQL backend would produce a statement. The
tree is compiled once and the artifact reused, so per-backend configuration --
axis, dialect, target table -- belongs on the compiler instance, never on the
call.

Like the IR, this module stays backend-neutral; :class:`CompiledExpr` is the
one exception, and is documented below.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

from sidus.shared._constants.dataconst import QueryCONST, SpatialCONST
from sidus.tools.query._expr import Agg, Alias, Column, Expr, Join, Select, Where

T = TypeVar("T")


class Compiler(Protocol[T]):
    """Lowers query expressions into a backend's executable artifact.

    One method per node type. Adding a node to the IR means adding a method
    here, and ``test__boundaries.py`` asserts the two stay in step.
    """

    def compile_column(self, expr: Column) -> T:
        """Compile a column reference."""

    def compile_alias(self, expr: Alias) -> T:
        """Compile a named expression."""

    def compile_where(self, expr: Where) -> T:
        """Compile a column-vs-literal comparison."""

    def compile_join(self, expr: Join) -> T:
        """Compile a boolean combination of predicates."""

    def compile_agg(self, expr: Agg) -> T:
        """Compile a reduction."""

    def compile_select(self, expr: Select) -> T:
        """Compile a projection with optional filter and grouping."""


class BaseCompiler:
    """A compiler that rejects every node with a clear message.

    Subclasses override only what they support, so a partial backend fails
    with "SQLCompiler does not support 'agg'" rather than an ``AttributeError``
    from somewhere inside the traversal. Deliberately not an ABC: every method
    has a working default, and the point is that a subclass may implement as
    few of them as it likes.
    """

    UNSUPPORTED: str = "%s does not support %r expressions."

    def _unsupported(self, expr: Expr) -> Any:
        kind = getattr(expr, QueryCONST.KIND, type(expr).__name__)
        raise NotImplementedError(self.UNSUPPORTED % (type(self).__name__, kind))

    def compile_column(self, expr: Column) -> Any:
        """Compile a column reference."""
        return self._unsupported(expr)

    def compile_alias(self, expr: Alias) -> Any:
        """Compile a named expression."""
        return self._unsupported(expr)

    def compile_where(self, expr: Where) -> Any:
        """Compile a column-vs-literal comparison."""
        return self._unsupported(expr)

    def compile_join(self, expr: Join) -> Any:
        """Compile a boolean combination of predicates."""
        return self._unsupported(expr)

    def compile_agg(self, expr: Agg) -> Any:
        """Compile a reduction."""
        return self._unsupported(expr)

    def compile_select(self, expr: Select) -> Any:
        """Compile a projection with optional filter and grouping."""
        return self._unsupported(expr)


class CompileError(ValueError):
    """Raised when an expression cannot be lowered by a backend."""


@dataclass(frozen=True)
class CompiledExpr:
    """An in-memory backend's compiled artifact.

    Args:
        fn: The executable. Takes the runtime data and returns the result.
        axis: Which table axis the result aligns to, or ``None`` for a scalar.
        ragged: Whether the result is ragged *within* each row of ``axis``.
            Raggedness is orthogonal to alignment: an obsm awkward field is
            obs-aligned and ragged, not a third axis.
        source: The container that produced a ragged layout, when ``ragged``.
            Two different ragged sources have incompatible layouts and cannot
            be combined element-wise.
        kind: The shape of the result -- a boolean mask, a column of values,
            or a reduced scalar.
    """

    fn: Callable[[Any], Any]
    axis: Literal["obs", "var"] | None = None
    ragged: bool = False
    source: str | None = None
    kind: Literal["mask", "values", "scalar"] = SpatialCONST.MASK

    def __call__(self, data: Any) -> Any:
        """Execute against ``data``."""
        return self.fn(data)

    def replace(self, fn: Callable[[Any], Any], **changes: Any) -> CompiledExpr:
        """Return a copy carrying a new executable and optional metadata."""
        fields = {
            QueryCONST.AXIS: self.axis,
            QueryCONST.RAGGED: self.ragged,
            QueryCONST.SOURCE: self.source,
            QueryCONST.KIND: self.kind,
        }
        return CompiledExpr(fn=fn, **{**fields, **changes})
