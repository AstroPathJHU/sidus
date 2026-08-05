"""Structural compiler tests for the query package.

Checks if a node was added without a matching compiler method is added.
"""

import inspect
from typing import Any, Literal

import pytest

from sidus.tools.query import _expr
from sidus.tools.query._compiler import BaseCompiler, CompiledExpr, Compiler
from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    Join,
    Select,
    Where,
    and_,
    col,
    not_,
    where,
)
from sidus.tools.query._types import AggregateOperator


class NullCompiler(BaseCompiler):
    """A backend that returns each node's ``kind`` and records the traversal.

    Proves the visitor is complete and needs nothing from a storage layer. A
    real backend is written by copying this and replacing the return values.
    """

    def __init__(self) -> None:
        self.visited: list[str] = []

    def _visit(self, expr: Expr) -> str:
        """Record ``expr``'s kind and return it."""
        self.visited.append(expr.kind)
        return expr.kind

    def compile_column(self, expr: Column) -> str:
        """Record the column and return its kind."""
        return self._visit(expr)

    def compile_alias(self, expr: Alias) -> str | list[Any]:
        """Record the alias and descend into the aliased expression."""
        self._visit(expr)
        return self.compile(expr.expression)

    def compile_where(self, expr: Where) -> str | list[Any]:
        """Record the comparison and descend into its column."""
        self._visit(expr)
        return self.compile(expr.column) if expr.column else "where"

    def compile_join(self, expr: Join) -> list[Any]:
        """Record the join and descend into each operand."""
        self._visit(expr)
        return [self.compile(operand) for operand in expr.operands]

    def compile_agg(self, expr: Agg) -> str | list[Any]:
        """Record the reduction and descend into its operand."""
        self._visit(expr)
        return self.compile(expr.column) if expr.column else "agg"

    def compile_select(self, expr: Select) -> list[Any]:
        """Record the select and descend into projection and filter."""
        self._visit(expr)
        out = [self.compile(column) for column in expr.columns]
        if expr.where is not None:
            self.compile(expr.where)
        return out


class TestCompilerContract:
    """Every node must be reachable through the compiler interface."""

    @staticmethod
    def _expr_node_types() -> set[type[Expr]]:
        """Get the set of all node types in the expression IR.

        This is a structural test, so it must be robust to new nodes being added.
        """
        """Return every concrete IR node class -- an ``Expr`` with a ``kind`` field.

        Derived by reflection rather than listed, so a node added to ``_expr``
        without a matching compiler method is caught here instead of going unseen.

        Returns:
            The node classes, in declaration order.
        """
        return [
            cls
            for cls in vars(_expr).values()
            if inspect.isclass(cls)
            and issubclass(cls, Expr)
            and "kind" in getattr(cls, "model_fields", {})
        ]

    def test_every_node_type_has_a_compiler_method(self):
        """A node added without a matching compiler method fails here."""
        nodes = {cls.model_fields["kind"].default for cls in self._expr_node_types()}
        methods = {
            name.removeprefix("compile_")
            for name in vars(Compiler)
            if name.startswith("compile_")
        }
        assert nodes == methods

    def test_ir_nodes_do_not_own_compilation(self):
        """The IR is pure data: no node class carries a ``compile`` method."""
        assert not hasattr(Expr, "compile")
        for cls in self._expr_node_types():
            assert "compile" not in vars(cls), f"{cls.__name__} owns compile()"

    def test_base_compiler_dispatches_every_kind(self):
        """``BaseCompiler.compile`` routes every node kind to its method.

        The bare base rejects everything, so reaching each kind's well-worded
        refusal through ``compile`` proves the dispatch found the method.
        """
        nodes = (
            col("x"),
            col("x").alias("s"),
            where(field="x", value=1),
            and_(where(field="x", value=1), where(field="y", value=2)),
            Agg(column=col("x"), operator=AggregateOperator.ANY),
            Select(),
        )
        assert {node.kind for node in nodes} == {
            cls.model_fields["kind"].default for cls in self._expr_node_types()
        }
        for node in nodes:
            with pytest.raises(NotImplementedError, match=f"'{node.kind}'"):
                BaseCompiler().compile(node)

    def test_compile_rejects_an_unregistered_kind_by_name(self):
        """A node with no ``compile_<kind>`` method still fails with the named message."""

        class Rogue(Expr):
            kind: Literal["rogue"] = "rogue"

        with pytest.raises(NotImplementedError, match="does not support 'rogue'"):
            BaseCompiler().compile(Rogue())

    def test_null_compiler_traverses_a_nested_tree(self):
        """A backend-agnostic visitor reaches every node without a data store.

        The plan covers all six node types, including the grouping columns,
        which are reached through ``walk`` rather than by ``compile_select``.
        """
        plan = Select(
            columns=(
                col("score").alias("s"),
                Agg(column=col("score"), operator=AggregateOperator.MEAN),
            ),
            where=and_(
                where(field="group", value=["A", "B"]),
                not_(where(field="score", value=2, operator="gt")),
            ),
            groupby=(col("group"),),
        )
        compiler = NullCompiler()
        compiler.compile(plan)

        assert compiler.visited[0] == "select"
        assert set(compiler.visited) == {"select", "alias", "column", "agg", "join", "where"}

    def test_base_compiler_rejects_unsupported_nodes_by_name(self):
        """A partial backend fails with a message naming itself and the node."""

        class PartialCompiler(BaseCompiler):
            def compile_column(self, expr):  # noqa: ARG002
                """Support only column references."""
                return "ok"

        assert PartialCompiler().compile(col("x")) == "ok"
        with pytest.raises(NotImplementedError, match="PartialCompiler does not support"):
            PartialCompiler().compile(where(field="x", value=1))


class TestCompiledExpr:
    """The in-memory artifact carries the metadata callers need."""

    def test_defaults_describe_a_flat_mask(self):
        """A plain compiled predicate is a flat, unsourced, callable mask."""
        compiled = CompiledExpr(fn=lambda data: data, axis="obs")
        assert (compiled.column_key, compiled.kind) == (None, "mask")
        assert compiled(1) == 1

    def test_replace_swaps_the_callable_and_keeps_metadata(self):
        """``replace`` is how a backend wraps a child without losing its shape."""
        child = CompiledExpr(fn=lambda data: data, axis="obs", column_key="obsm")
        wrapped = child.replace(fn=lambda data: data * 2)
        assert (wrapped.axis, wrapped.column_key, wrapped.kind) == ("obs", "obsm", "mask")
        assert wrapped(3) == 6
