"""Structural compiler tests for the query package.

Verifies every IR node kind has a matching compiler method, and that dispatch
reaches it.
"""

import inspect
from typing import Any, Literal

import pytest
from pydantic_core import PydanticUndefinedType

from sidus.logging.exceptions import CompileError
from sidus.tools.query import _expr
from sidus.tools.query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools.query._expr import Agg, Alias, Column, Expr, Join, Select, Where
from sidus.tools.query._types import AggregateOperator
from sidus.tools.query.dsl import and_, col, not_, where


class NullCompiler(BaseQueryCompiler):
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
        out = [self.compile(column) for column in expr.column]
        if expr.where is not None:
            self.compile(expr.where)
        return out


class TestCompilerContract:
    """Every node must be reachable through the compiler interface."""

    @staticmethod
    def _expr_node_types() -> list[type[Expr]]:
        """Return every concrete IR node class -- an ``Expr`` with a ``kind`` field.

        Derived by reflection, the undefined default is the base Expr class.
        """
        return [
            cls
            for cls in vars(_expr).values()
            if inspect.isclass(cls)
            and issubclass(cls, Expr)
            and "kind" in getattr(cls, "model_fields", {})
            and not isinstance(cls.model_fields["kind"].default, PydanticUndefinedType)
        ]

    def test_the_ir_is_pure_data_with_a_method_per_node(self):
        """Every node kind has a compiler method, and no node owns compilation.

        The two halves of one invariant: compilation is the compiler's job, so a
        node added to ``_expr`` must gain a ``compile_<kind>`` method here rather
        than a ``compile`` of its own.
        """
        nodes = {cls.model_fields["kind"].default for cls in self._expr_node_types()}
        methods = {
            name.removeprefix("compile_")
            for name in vars(BaseQueryCompiler)
            if name.startswith("compile_")
        }
        assert nodes == methods
        #
        assert not hasattr(Expr, "compile")
        for cls in self._expr_node_types():
            assert "compile" not in vars(cls), f"{cls.__name__} owns compile()"

    def test_dispatch_reaches_the_method_for_every_kind(self):
        """``BaseCompiler.compile`` routes each node kind to its own method.

        A partial subclass shows the dispatch honoring an override and not others,
        which is what makes "implement as few as you like" work; a bare subclass
        shows the column stub refuses by default too, same as the rest.
        """

        class PartialCompiler(BaseQueryCompiler):
            """A backend that overrides only one method."""

            def compile_column(self, expr):  # noqa: ARG002
                """Support only column references."""
                return "ok"

        class BareCompiler(BaseQueryCompiler):
            """A backend that overrides nothing, exercising every default refusal."""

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
            if node.kind == "column":
                continue
            with pytest.raises(NotImplementedError, match=f"'{node.kind}'"):
                PartialCompiler().compile(node)

        assert PartialCompiler().compile(col("x")) == "ok"
        with pytest.raises(NotImplementedError, match="PartialCompiler does not support"):
            PartialCompiler().compile(where(field="x", value=1))
        with pytest.raises(
            NotImplementedError, match="BareCompiler does not support 'column'"
        ):
            BareCompiler().compile(col("x"))

    def test_compile_rejects_an_unregistered_kind_by_name(self):
        """A node with no ``compile_<kind>`` method still fails with the named message.

        A different branch from the refusals above: those reach a default method,
        this one finds no method at all.
        """

        class Rogue(Expr):
            """A node that is not registered with the compiler."""

            kind: Literal["rogue"] = "rogue"

        with pytest.raises(NotImplementedError, match="does not support 'rogue'"):
            NullCompiler().compile(Rogue())

    def test_null_compiler_traverses_a_nested_tree(self):
        """A backend-agnostic visitor reaches every node without a data store.

        The plan covers all six node types, including the grouping columns,
        which are reached through ``walk`` rather than by ``compile_select``.
        """
        plan = Select(
            column=(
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


class TestCompiledExpr:
    """The in-memory artifact carries the metadata callers need."""

    def test_defaults_describe_a_flat_mask(self):
        """A plain compiled predicate is a flat, unsourced, callable mask."""
        compiled = CompiledExpr(fn=lambda data: data, axis="obs")
        assert (compiled.column_key, compiled.return_type) == (None, "values")
        assert compiled(1) == 1

    def test_an_artifact_without_an_executable_refuses_to_run(self):
        """Calling an artifact that was never given an ``fn`` raises cleanly."""
        with pytest.raises(CompileError, match="has no executable"):
            CompiledExpr(field="score")(1)
