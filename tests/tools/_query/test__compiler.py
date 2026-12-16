"""Structural compiler tests for the query package.

Verifies every IR node kind has a matching compiler method, and that dispatch
reaches it.
"""

import inspect
from typing import Literal

import pytest
from pydantic_core import PydanticUndefinedType

from sidus.logging.exceptions import CompileError
from sidus.tools._query import _expr, and_, col, where
from sidus.tools._query._compiler import BaseQueryCompiler, CompiledExpr
from sidus.tools._query._expr import Agg, Column, Expr, IndexedBy, Join, Select
from sidus.tools._query._types import AggregateOperator


class TestCompilerContract:
    """Every node must be reachable through the compiler interface."""

    def test_compilation_stays_the_compilers_job_when_a_node_is_added_to_the_ir(self):
        """Every node kind has a ``compile_<kind>`` method, and no node owns ``compile``."""
        node_types = [
            cls
            for cls in vars(_expr).values()
            if inspect.isclass(cls)
            and issubclass(cls, Expr)
            and "kind" in getattr(cls, "model_fields", {})
            and not isinstance(cls.model_fields["kind"].default, PydanticUndefinedType)
        ]
        nodes = {cls.model_fields["kind"].default for cls in node_types}
        names = vars(BaseQueryCompiler)
        methods = {n.removeprefix("compile_") for n in names if n.startswith("compile_")}
        assert nodes == methods
        assert not hasattr(Expr, "compile")
        assert not [cls.__name__ for cls in node_types if "compile" in vars(cls)]

    def test_dispatch_reaches_each_kinds_method_when_a_subclass_overrides_some(self):
        """``compile`` routes each kind to its method and refuses an unknown kind by name."""

        class PartialCompiler(BaseQueryCompiler):
            """A backend that overrides only one method."""

            def compile_column(self, expr):  # noqa: ARG002
                """Support only column references."""
                return "ok"

        class BareCompiler(BaseQueryCompiler):
            """A backend that overrides nothing, exercising every default refusal."""

        class Rogue(Expr):
            """A node that is not registered with the compiler."""

            kind: Literal["rogue"] = "rogue"

        refused = (
            col("x").alias("s"),
            where(field="x", value=1),
            and_(where(field="x", value=1), where(field="y", value=2)),
            Agg(column=col("x"), operator=AggregateOperator.ANY),
            IndexedBy(column=col("x"), indexed_by="i"),
            Join(),
            Select(),
        )
        for node in refused:
            with pytest.raises(NotImplementedError, match="does not support"):
                PartialCompiler().compile(node)

        assert PartialCompiler().compile(col("x")) == "ok"
        with pytest.raises(NotImplementedError, match="does not support"):
            BareCompiler().compile(col("x"))
        with pytest.raises(NotImplementedError, match="does not support 'rogue'"):
            PartialCompiler().compile(Rogue())

    def test_join_guard_refuses_the_plan_when_a_select_carries_a_join(self):
        """A plan carrying a relational join, bound or not, is refused before dispatch."""

        class BareCompiler(BaseQueryCompiler):
            """A backend that overrides nothing."""

        left, right = Column(field="cell_id"), Column(field="cell_id", table_name="t")
        for join in (Join(), Join(left=left, right=right)):
            with pytest.raises(NotImplementedError, match="relational join"):
                BareCompiler().compile(Select(join=join))


class TestCompiledExpr:
    """The in-memory artifact carries the metadata callers need."""

    def test_the_artifact_runs_its_executable_when_given_one_and_refuses_otherwise(self):
        """An unsourced artifact runs its ``fn``; one without an ``fn`` refuses the call."""
        compiled = CompiledExpr(fn=lambda data: data, axis="obs")
        assert compiled.column_key is None
        assert compiled(1) == 1
        with pytest.raises(CompileError, match="has no executable"):
            CompiledExpr(column_label="score")(1)
