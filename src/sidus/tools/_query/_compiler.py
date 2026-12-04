"""The compiler seam between the query IR and its backends.

A backend lowers an expression tree into whatever artifact it executes (e.g. the AnnData
backend produces a :class:`~.CompiledExpr` closure, a SQL backend would produce a statement).
The tree is compiled once and the artifact reused, so per-backend configuration -- axis,
dialect, target table -- belongs on the compiler instance, never on the call.

The public surface is the compile layer, which holds one ``compile_<kind>`` per node kind
reached through :meth:`~.BaseQueryCompiler.compile`, the clause-level lowerings an engine
asks for by name, and the join refusal every compiler owes the coordinator. A compiler
decides what a node lowers to and nothing more. The normalization a node owes itself stays
on the node in :mod:`~._expr`; the semantics of one node stay with that node's evaluator in
the backend; a rule two compile layers both apply stays with the backend's shared
validator. A public method outside the compile layer has taken work from one of the three.

Like the IR, this module stays backend-neutral; :class:`~.CompiledExpr` is the
one exception, and is documented below. A compiler is parametrized over its
artifact type -- the AnnData compiler is a ``BaseQueryCompiler[_AnnDataExpr]`` --
so ``compile`` keeps its return type through the dispatch.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, NoReturn, Protocol, Self

from sidus.logging.exceptions import CompileError
from sidus.shared._constants.dataconst import QueryCONST
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    Join,
    Logical,
    Select,
    Where,
)
from sidus.tools._query._types import AggregateOperator


@dataclass(frozen=True)
class CompiledExpr:
    """An in-memory backend's compiled artifact.

    Args:
        fn: The executable. Takes the runtime data and returns the result.
        sampleid: The sampleid associated with the result, if given, this is helpful
            for naming downstream and useful in the case of a multi-sample query.
        table_key: The container holding the field. Resolved from the table when omitted.
        column_key: The address of the read: the resolved key that accesses the data from
            the ``table_key`` source location, normalized from a combination of the
            :class:`~.Column` ``field``, ``id_column``, ``layer_name`` and ``table_key``.
            ``None`` corresponds to a raw data read. It locates the read and never names
            it; see :attr:`~.CompiledExpr.output_label` for naming.
        axis: Which table axis the data comes from. ``None`` for a layer or expression
            matrix read, which is not aligned to either axis. See the note below for details.
        query_axis: The full axis the total query is aligned to. This is always ``obs`` or
            ``var`` and indicates the output axis or shape of the query.
        return_type: How the result may be used downstream. ``"values"`` is the
            default output type. An element-wise shape with one entry per position along
            ``axis``. ``"computed"`` marks a non-boolean reduction (``mean``) along an axis.
            ``"scalar"`` is a reduction down to a single value.
        operator: The reduction a grouped plan applies to this read per group, ``None``
            for any read that is not a grouped reduction's operand.
        column_label: The output label of the :class:`~.Column` this artifact read, its
            ``field`` or the key a field-less column names itself by; a backend names the
            primary matrix. It mirrors :attr:`~.Column.output_label` and never changes
            under an alias.
        label: The label of the :class:`~.Alias` this artifact read under, ``None`` without
            one. It mirrors :attr:`~.Alias.label`; see :attr:`~.CompiledExpr.output_label`
            for the naming precedence.
        instance_key: The grain for the source column. It is copied when the column compiles,
            cleared by a flat or 2-D reduction and kept by a ragged one. It comes from the Column
            alone, so it is ``None`` unless asserted and is never filled from a table's declared
            keys. It is used as a record in the compiled expression but is not read.
        reads: Each grouping key's compiled read, by key column in key order, on the
            artifact a :class:`~.GroupBy` lowers to; ``None`` on every other artifact.

    .. note::

        The ``query_axis`` is used to determine the output shape of the query.
        For example, a query with ``query_axis=obs`` will return a result aligned
        to the observation axis, while a query with ``query_axis=var`` will return
        a result aligned to the variable axis.

    .. note::

        The combination of ``axis`` and ``query_axis`` specify how the data should be
        retrieved for the correct output data alignment. ``axis=var, query_axis=obs`` returns
        a var-identified feature read on an obs query. In this case the ``index`` pins its
        position along var, the feature's value is returned for every obs row.
        ``axis=var, query_axis=var`` returns a column from a variable metadata table and no
        extra ``index`` is needed. The read returns one value per row along the variable
        metadata table.

    """

    UNSET_FN: ClassVar[str] = (
        "Compiled expression %r has no executable 'fn'; compile the expression "
        "through a backend before calling it."
    )
    """Message raised when an artifact without an executable is called."""

    fn: Callable[[Any], Any] | None = None
    sampleid: str | None = None
    table_key: str | None = None
    column_key: str | None = None
    axis: Literal["obs", "var"] | None = None
    query_axis: Literal["obs", "var"] = AnnDataCONST.OBS
    return_type: Literal["values", "computed", "scalar"] = QueryCONST.VALUES
    operator: AggregateOperator | None = None
    column_label: str | None = None
    label: str | None = None
    instance_key: str | tuple[str, str] | None = None
    reads: Mapping[Column, Self] | None = None

    def __call__(self, data: Any) -> Any:
        """Execute against ``data``.

        Raises:
            CompileError: If the artifact carries no executable ``fn``.
        """
        if self.fn is None:
            raise CompileError(self.UNSET_FN, self.output_label)
        return self.fn(data)

    @property
    def output_label(self) -> str | None:
        """The name this read is known by as its alias label or its column's label.

        Mirrors :attr:`~.Expr.output_label`; the one name for output columns and messages.
        """
        return self.label or self.column_label


type CompiledExprGeneric = CompiledExpr | type
"""A compiled expression generic passed over the compiler."""


class BaseQueryCompiler[CompiledExprGeneric: CompiledExpr | type](Protocol):
    """Dispatch, refusal, and one overridable method per node kind.

    The base answers every node of the ``sidus`` IR with a refusal naming the compiler and
    the node, so a backend declares what it supports by overriding. A SQL backend without
    ``agg`` leaves :meth:`~.BaseQueryCompiler.compile_agg` alone and its caller reads that
    sentence instead of a failure from inside the backend. Dispatch lives here too, keyed
    on the node's ``kind``, so the IR stays pure data and a subclass writes lowering alone.

    Generic over the metadata artifact CompiledExprGeneric, so a fully supported
    backend should subclass the artifact and return it vs returning ``Any``.

    Raises:
        NotImplementedError: If a subclass does not implement a required method.
            Labels the error by the backend name for clarity.
    """

    UNSUPPORTED: ClassVar[str] = "%s does not support '%s' expressions."
    """Error message naming the compiler and the rejected node's kind."""

    DISPATCH_PREFIX: ClassVar[str] = "compile_"
    """Method-name prefix combined with a node's ``kind`` to dispatch on."""

    JOINED_PLAN: ClassVar[str] = (
        "%s cannot compile a plan carrying a relational join; joins are resolved above "
        "the engines and an engine receives join-free sub-plans."
    )
    """Message raised when a plan carrying a relational join reaches an engine's compiler."""

    def _unsupported(self, expr: Expr) -> NoReturn:
        kind = getattr(expr, QueryCONST.KIND, type(expr).__name__)
        raise NotImplementedError(self.UNSUPPORTED % (type(self).__name__, kind))

    def refuse_join(self, expr: Expr) -> None:
        """Reject a plan that carries a relational join.

        Joins are resolved above the engines: a coordinator consumes the join and hands each
        engine a join-free sub-plan, so a join reaching a compiler is a contract violation, not
        a lowering this backend lacks. A join-capable backend overrides this.

        Raises:
            NotImplementedError: If ``expr`` is a :class:`~.Select` whose ``join`` is set.
        """
        if isinstance(expr, Select) and expr.join is not None:
            raise NotImplementedError(self.JOINED_PLAN % type(self).__name__)

    def compile(self, expr: Expr) -> CompiledExprGeneric:
        """Lower ``expr`` by dispatching on its ``kind`` discriminator.

        The single entry point for a whole tree: ``compile_*`` methods recurse
        with ``self.compile(child)``, so the IR stays pure data and a subclass
        never touches dispatch.

        Raises:
            NotImplementedError: If no ``compile_<kind>`` method exists for
                ``expr``'s kind, naming the compiler and the node, or if the plan carries
                a relational join (:meth:`~.BaseQueryCompiler.refuse_join`).
        """
        self.refuse_join(expr)
        kind = getattr(expr, QueryCONST.KIND, None)
        method = None if kind is None else getattr(self, self.DISPATCH_PREFIX + kind, None)
        if method is None:
            return self._unsupported(expr)
        return method(expr)

    def compile_column(self, expr: Column) -> CompiledExprGeneric:
        """Compile a column reference.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_alias(self, expr: Alias) -> CompiledExprGeneric:
        """Compile a named expression.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_where(self, expr: Where) -> CompiledExprGeneric:
        """Compile a comparison, value may be a literal or an expression.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_logical(self, expr: Logical) -> CompiledExprGeneric:
        """Compile a boolean combination of predicates.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_agg(self, expr: Agg) -> CompiledExprGeneric:
        """Compile a reduction.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_join(self, expr: Join) -> CompiledExprGeneric:
        """Compile a relational join.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this. In-memory engines
                never do: joins are resolved above the engines by the coordinator.
        """
        return self._unsupported(expr)

    def compile_groupby(self, expr: GroupBy) -> CompiledExprGeneric:
        """Compile a plan's grouping.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)

    def compile_select(self, expr: Select) -> CompiledExprGeneric:
        """Compile a projection with optional filter and grouping.

        Raises:
            NotImplementedError: Always, unless a subclass overrides this.
        """
        return self._unsupported(expr)
