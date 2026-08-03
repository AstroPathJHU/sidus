"""Structural contract tests for the query package.

These guard the invariant that makes a second backend (notably SQL) possible:
the expression IR must stay free of storage dependencies, and every node must
be reachable through the compiler interface. Both erode silently -- one
convenient import or one node added without a matching compiler method -- so
they are asserted rather than documented.
"""

import inspect
from typing import Any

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
    or_,
    select,
    where,
)
from sidus.tools.query._types import AggregateOperator


def _expr_node_types() -> list[type[Expr]]:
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
        return expr.expression.compile(self)

    def compile_where(self, expr: Where) -> str | list[Any]:
        """Record the comparison and descend into its column."""
        self._visit(expr)
        return expr.column.compile(self) if expr.column else "where"

    def compile_join(self, expr: Join) -> list[Any]:
        """Record the join and descend into each operand."""
        self._visit(expr)
        return [operand.compile(self) for operand in expr.operands]

    def compile_agg(self, expr: Agg) -> str | list[Any]:
        """Record the reduction and descend into its operand."""
        self._visit(expr)
        return expr.column.compile(self) if expr.column else "agg"

    def compile_select(self, expr: Select) -> list[Any]:
        """Record the select and descend into projection and filter."""
        self._visit(expr)
        out = [column.compile(self) for column in expr.columns]
        if expr.where is not None:
            expr.where.compile(self)
        return out


class TestCompilerContract:
    """Every node must be reachable through the compiler interface."""

    def test_every_node_type_has_a_compiler_method(self):
        """A node added without a matching compiler method fails here."""
        nodes = {cls.model_fields["kind"].default for cls in _expr_node_types()}
        methods = {
            name.removeprefix("compile_")
            for name in vars(Compiler)
            if name.startswith("compile_")
        }
        assert nodes == methods

    def test_every_node_overrides_the_base_compile(self):
        """No node may inherit ``Expr.compile``, which only raises."""
        for cls in _expr_node_types():
            assert cls.compile is not Expr.compile, f"{cls.__name__} has no compile()"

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
        plan.compile(compiler)

        assert compiler.visited[0] == "select"
        assert set(compiler.visited) == {"select", "alias", "column", "agg", "join", "where"}

    def test_base_compiler_rejects_unsupported_nodes_by_name(self):
        """A partial backend fails with a message naming itself and the node."""

        class PartialCompiler(BaseCompiler):
            def compile_column(self, expr):  # noqa: ARG002
                """Support only column references."""
                return "ok"

        assert col("x").compile(PartialCompiler()) == "ok"
        with pytest.raises(NotImplementedError, match="PartialCompiler does not support"):
            where(field="x", value=1).compile(PartialCompiler())


class TestPlanSerialization:
    """A plan must survive a round-trip to be handed to another process."""

    @pytest.mark.parametrize(
        "plan",
        [
            pytest.param(select(field="group", value=["A", "B"]), id="select-where"),
            pytest.param(select(field="score", agg=AggregateOperator.MEAN), id="select-agg"),
            pytest.param(
                Select(
                    columns=(col("score").alias("s"),),
                    where=or_(
                        where(field="group", value="A"),
                        where(field="score", value=[1, 2], operator="between"),
                    ),
                ),
                id="alias-and-nested-join",
            ),
        ],
    )
    def test_round_trip_preserves_concrete_node_types(self, plan):
        """``kind`` discriminators reconstruct subclasses, not the base model."""
        assert Select.model_validate(plan.model_dump()) == plan

    def test_json_round_trip_preserves_the_tree(self):
        """The plan survives a serialization boundary, not just a dict copy."""
        plan = select(field="group", value=["A", "B"])
        assert Select.model_validate_json(plan.model_dump_json()) == plan


class TestCompiledExpr:
    """The in-memory artifact carries the metadata callers need."""

    def test_defaults_describe_a_flat_mask(self):
        """A plain compiled predicate is a flat, unsourced, callable mask."""
        compiled = CompiledExpr(fn=lambda data: data, axis="obs")
        assert (compiled.ragged, compiled.source, compiled.kind) == (False, None, "mask")
        assert compiled(1) == 1

    def test_replace_swaps_the_callable_and_keeps_metadata(self):
        """``replace`` is how a backend wraps a child without losing its shape."""
        child = CompiledExpr(fn=lambda data: data, axis="obs", ragged=True, source="obsm")
        wrapped = child.replace(fn=lambda data: data * 2)
        assert (wrapped.axis, wrapped.ragged, wrapped.source) == ("obs", True, "obsm")
        assert wrapped(3) == 6

    def test_replace_can_override_metadata_for_a_reduction(self):
        """Reducing a ragged mask flattens it while keeping the axis."""
        child = CompiledExpr(fn=lambda data: data, axis="obs", ragged=True, source="obsm")
        reduced = child.replace(fn=lambda data: data, ragged=False, source=None)
        assert (reduced.axis, reduced.ragged, reduced.source) == ("obs", False, None)
