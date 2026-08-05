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
from dataclasses import dataclass, replace
from typing import Any, Literal, NoReturn, Protocol, TypeVar

from sidus.shared._constants.dataconst import QueryCONST, SpatialCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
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
    with "SQLCompiler does not support 'agg' expressions." rather than an
    ``AttributeError`` from somewhere inside the traversal. Deliberately not an
    ABC: every method has a working default, and the point is that a subclass
    may implement as few of them as it likes.
    """

    UNSUPPORTED: str = "%s does not support %r expressions."

    def _unsupported(self, expr: Expr) -> NoReturn:
        kind = getattr(expr, QueryCONST.KIND, type(expr).__name__)
        raise NotImplementedError(self.UNSUPPORTED % (type(self).__name__, kind))

    def compile_column(self, expr: Column) -> Any:
        """Compile a column reference.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_alias(self, expr: Alias) -> Any:
        """Compile a named expression.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_where(self, expr: Where) -> Any:
        """Compile a column-vs-literal comparison.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_join(self, expr: Join) -> Any:
        """Compile a boolean combination of predicates.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_agg(self, expr: Agg) -> Any:
        """Compile a reduction.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_select(self, expr: Select) -> Any:
        """Compile a projection with optional filter and grouping.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)


class CompileError(ValueError):
    """Raised when an expression cannot be lowered by a backend."""


@dataclass(frozen=True)
class CompiledExpr:
    """An in-memory backend's compiled artifact.

    Args:
        fn: The executable. Takes the runtime data and returns the result.
        table_key: The table key that produced the result, when ``axis`` is not
            ``None`` or a layer read.
        column_key: The key of the column that produced the result.
        layer_name: The layer name the column reads from, or ``None`` for the
            primary layer.
        axis: Which table axis the result aligns to, or ``None`` for a scalar.
        query_axis: Which table axis the query was executed against. This is
            not necessarily the same as ``axis``: a column read from a var-aligned
            table produces an obs-aligned result, and a reduction over a var-aligned
            table produces a scalar.
        kind: How the result may be used downstream. ``"mask"`` is the default
            element-wise shape: one entry per position along ``axis``, usable
            as a filter. Column reads carry it too, because a raw read is
            element-wise even though its entries are not boolean.
            ``"values"`` marks a non-boolean reduction (``mean``), which is
            therefore *not* usable as a filter, and ``"scalar"`` a reduction
            all the way down to a single value.
    """

    fn: Callable[[Any], Any]
    sampleid: str | None = None
    table_key: str | None = None
    column_key: str | None = None
    layer_name: str | None = None
    axis: Literal["obs", "var"] | None = None
    query_axis: Literal["obs", "var"] = AnnDataCONST.OBS
    kind: Literal["mask", "values", "scalar"] = SpatialCONST.MASK

    def __call__(self, data: Any) -> Any:
        """Execute against ``data``."""
        return self.fn(data)

    def replace(self, fn: Callable[[Any], Any], **changes: Any) -> CompiledExpr:
        """Return a copy carrying a new executable and optional metadata.

        Args:
            fn: The executable for the copy. Unlike the other fields this is
                required, because a copy that runs the same function is the
                original.
            **changes: Any of ``axis``, ``column_key`` or ``kind`` to
                override; the rest carry over. Keys are passed straight to the
                constructor, so a misspelled one raises ``TypeError`` rather
                than being ignored.

        Returns:
            A new artifact; the original is unchanged.
        """
        return replace(self, fn=fn, **changes)
