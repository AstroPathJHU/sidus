"""The compiler interface between the query IR and its backends.

A backend lowers an expression tree (:mod:`sidus.tools.query._expr`) into
whatever artifact it executes: the AnnData backend produces a
:class:`CompiledExpr` closure, a SQL backend would produce a statement. The
tree is compiled once and the artifact reused, so per-backend configuration --
axis, dialect, target table -- belongs on the compiler instance, never on the
call.

Like the IR, this module stays backend-neutral; :class:`CompiledExpr` is the
one exception, and is documented below. A compiler is parametrized over its
artifact type -- the AnnData compiler is a ``BaseCompiler[_AnnDataExpr]`` --
so ``compile`` keeps its return type through the dispatch.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Literal, NoReturn, Protocol, Self

from sidus.shared._constants.dataconst import QueryCONST, SpatialCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools.query._expr import Agg, Alias, Column, Expr, Join, Select, Where


@dataclass(frozen=True)
class CompiledExpr:
    """An in-memory backend's compiled artifact.

    Args:
        fn: The executable. Takes the runtime data and returns the result.
        sampleid: The sample ID associated with the result, this is helpful
            for naming downstream and useful in the case of a multi-sample query.
            ``None`` if the result is not sample-specific.
        table_key: The table key that produced the result, when ``axis`` is not
            ``None`` or a layer read.
        column_key: The key for the column to get the result from. This
            is normalized from a combination of the :class:`~.Column` ``field``,
            ``var_column``, ``layer_name`` and ``table_key``. ``None`` corresponds
            to a raw data read (``A.X``).
        layer_name: The layer name the column reads from, or ``None`` for the
            primary layer (``A.X``).
        axis: Which table axis the data comes from. ``None`` for a layer or expression
            matrix read, which is not aligned to either axis.
        query_axis: The full axis the total query is aligned to. This is always ``obs`` or
            ``var`` and indicates the output axis or shape of the query.
        kind: How the result may be used downstream. ``"mask"`` is the default
            element-wise shape: one entry per position along ``axis``, usable
            as a filter. Column reads carry it too, because a raw read is
            element-wise even though its entries are not boolean.
            ``"values"`` marks a non-boolean reduction (``mean``), which is
            therefore *not* usable as a filter, and ``"scalar"`` a reduction
            all the way down to a single value.

    .. note::

        The ``query_axis`` is used to determine the output shape of the query.
        For example, a query with ``query_axis=obs`` will return a result aligned
        to the observation axis, while a query with ``query_axis=var`` will return
        a result aligned to the variable axis.

        As discrete examples:
            - ``axis=var, query_axis=obs`` -> index for a column from ``obs``
              and returns all obs rows for that column.
            - ``axis=var, query_axis=var`` -> A column from ``var``
              returns ``var`` rows for that column.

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

    def replace(self, fn: Callable[[Any], Any], **changes: Any) -> Self:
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


class Compiler[T](Protocol):
    """Lowers query expressions into a backend's executable artifact.

    One method per node type, plus the ``compile`` entry point that owns
    traversal. Adding a node to the IR means adding a method here, and
    ``test__compiler.py`` asserts the two stay in step.
    """

    def compile(self, expr: Expr) -> T:
        """Lower any expression, dispatching on its ``kind`` discriminator."""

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


class BaseCompiler[T]:
    """A compiler that rejects every node with a clear message.

    Subclasses override only what they support, so a partial backend fails
    with "SQLCompiler does not support 'agg' expressions." rather than an
    ``AttributeError`` from somewhere inside the traversal. Deliberately not an
    ABC: every method has a working default, and the point is that a subclass
    may implement as few of them as it likes.

    Generic over the artifact type ``T`` a subclass produces, so a fully typed
    backend subclasses ``BaseCompiler[ItsArtifact]`` and ``compile`` returns
    that artifact rather than ``Any``.
    """

    UNSUPPORTED: ClassVar[str] = "%s does not support %r expressions."
    DISPATCH_PREFIX: ClassVar[str] = "compile_"

    def _unsupported(self, expr: Expr) -> NoReturn:
        kind = getattr(expr, QueryCONST.KIND, type(expr).__name__)
        raise NotImplementedError(self.UNSUPPORTED % (type(self).__name__, kind))

    def compile(self, expr: Expr) -> T:
        """Lower ``expr`` by dispatching on its ``kind`` discriminator.

        The single entry point for a whole tree: ``compile_*`` methods recurse
        with ``self.compile(child)``, so the IR stays pure data and a subclass
        never touches dispatch.

        Raises:
            NotImplementedError: If no ``compile_<kind>`` method exists for
                ``expr``'s kind, naming the compiler and the node.
        """
        kind = getattr(expr, QueryCONST.KIND, None)
        method = None if kind is None else getattr(self, self.DISPATCH_PREFIX + kind, None)
        if method is None:
            return self._unsupported(expr)
        return method(expr)

    def compile_column(self, expr: Column) -> T:
        """Compile a column reference.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_alias(self, expr: Alias) -> T:
        """Compile a named expression.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_where(self, expr: Where) -> T:
        """Compile a column-vs-literal comparison.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_join(self, expr: Join) -> T:
        """Compile a boolean combination of predicates.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_agg(self, expr: Agg) -> T:
        """Compile a reduction.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_select(self, expr: Select) -> T:
        """Compile a projection with optional filter and grouping.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)
