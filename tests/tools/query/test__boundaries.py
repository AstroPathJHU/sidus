"""Structural contract tests for the query package.

These guard the invariant that makes a second backend (notably SQL) possible:
the expression IR must stay free of storage dependencies, and every node must
be reachable through the compiler interface. Both erode silently -- one
convenient import or one node added without a matching compiler method -- so
they are asserted rather than documented.
"""

import ast
import inspect
from pathlib import Path

import pytest

from sidus.tools.query import _compiler, _expr
from sidus.tools.query._compiler import BaseCompiler, CompiledExpr, Compiler
from sidus.tools.query._expr import (
    Agg,
    Expr,
    Select,
    and_,
    col,
    not_,
    or_,
    select,
    where,
)
from sidus.tools.query._types import AggregateOperator

SRC = Path(_expr.__file__).parents[3]

#: Packages the backend-neutral modules may depend on. Anything outside this
#: set -- ``anndata``, ``numpy``, ``spatialdata`` -- fails the boundary.
ALLOWED_EXTERNAL = {
    "__future__",
    "abc",
    "collections",
    "dataclasses",
    "enum",
    "logging",
    "numbers",
    "pydantic",
    "typing",
    "warnings",
}

#: Modules that must remain safe for any backend to import.
NEUTRAL_MODULES = [
    "sidus.tools.query._expr",
    "sidus.tools.query._compiler",
    "sidus.tools.query._types",
    "sidus.shared._enums",
]


def _module_file(name: str) -> Path | None:
    """Resolve a dotted module name to its file inside ``src``, if internal."""
    direct = SRC / (name.replace(".", "/") + ".py")
    if direct.exists():
        return direct
    package = SRC / name.replace(".", "/") / "__init__.py"
    return package if package.exists() else None


class _ModuleLevelImports(ast.NodeVisitor):
    """Collect imports that execute at module import time.

    Function bodies are not visited: an import there does not run on import,
    which is exactly what makes the documented ``Column.get_query_keys``
    delegation tolerable. ``if TYPE_CHECKING:`` blocks are skipped for the
    same reason.
    """

    def __init__(self):
        self.names: list[str] = []

    def visit_FunctionDef(self, node):
        """Do not descend into function bodies."""

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

    def visit_If(self, node):
        """Skip ``if TYPE_CHECKING:`` guards; visit every other branch."""
        test = node.test
        if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            for sub in node.orelse:
                self.visit(sub)
            return
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        """Record an absolute ``from x import y``."""
        if node.module and node.level == 0:
            self.names.append(node.module)

    def visit_Import(self, node):
        """Record a plain ``import x``."""
        self.names.extend(alias.name for alias in node.names)


def _module_level_imports(path: Path) -> list[str]:
    """Return dotted names imported at module scope only."""
    visitor = _ModuleLevelImports()
    visitor.visit(ast.parse(path.read_text()))
    return visitor.names


def _external_closure(start: str) -> set[str]:
    """Top-level external packages reachable from ``start`` via sidus modules.

    External packages are leaves -- the check is that none appear at all, not
    that we trace what they in turn import.
    """
    seen: set[str] = set()
    external: set[str] = set()
    stack = [start]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        path = _module_file(name)
        if path is None:
            external.add(name.split(".")[0])
            continue
        stack.extend(_module_level_imports(path))
    return external


class TestBackendNeutrality:
    """The IR and compiler interface must not depend on a storage backend."""

    @pytest.mark.parametrize("module", NEUTRAL_MODULES)
    def test_neutral_modules_import_only_allowed_packages(self, module):
        """No storage dependency is reachable from a backend-neutral module."""
        external = _external_closure(module)
        assert external <= ALLOWED_EXTERNAL, (
            f"{module} reaches disallowed packages "
            f"{sorted(external - ALLOWED_EXTERNAL)}. Backend-specific code "
            f"belongs in sidus.tools.query.backends."
        )

    def test_anndata_is_not_reachable_from_the_ir(self):
        """The specific dependency the SQL backend exists to replace."""
        assert "anndata" not in _external_closure("sidus.tools.query._expr")

    def test_backend_delegations_are_limited_to_the_documented_two(self):
        """The lazy-import exemption must not grow past its documented scope.

        ``Column.is_awkfield`` and ``Column.get_query_keys`` import the AnnData
        backend inside their bodies so downstream callers keep working. That is
        tracked debt; anything else doing the same is a leak.
        """
        tree = ast.parse(Path(_expr.__file__).read_text())
        delegating = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(sub, ast.ImportFrom) and sub.module and "backends" in sub.module
                for sub in ast.walk(node)
            )
        }
        assert delegating == {"is_awkfield", "get_query_keys"}


class NullCompiler(BaseCompiler):
    """A backend that returns each node's ``kind`` and records the traversal.

    Proves the visitor is complete and needs nothing from a storage layer. A
    real backend is written by copying this and replacing the return values.
    """

    def __init__(self):
        self.visited: list[str] = []

    def _visit(self, expr: Expr) -> str:
        self.visited.append(expr.kind)
        return expr.kind

    def compile_column(self, expr):
        """Record the column and return its kind."""
        return self._visit(expr)

    def compile_alias(self, expr):
        """Record the alias and descend into the aliased expression."""
        self._visit(expr)
        return expr.expression.compile(self)

    def compile_where(self, expr):
        """Record the comparison and descend into its column."""
        self._visit(expr)
        return expr.column.compile(self) if expr.column else "where"

    def compile_join(self, expr):
        """Record the join and descend into each operand."""
        self._visit(expr)
        return [operand.compile(self) for operand in expr.operands]

    def compile_agg(self, expr):
        """Record the reduction and descend into its operand."""
        self._visit(expr)
        return expr.column.compile(self) if expr.column else "agg"

    def compile_select(self, expr):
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
        nodes = {
            cls.model_fields["kind"].default
            for cls in vars(_expr).values()
            if inspect.isclass(cls)
            and issubclass(cls, Expr)
            and "kind" in getattr(cls, "model_fields", {})
        }
        methods = {
            name.removeprefix("compile_")
            for name in vars(Compiler)
            if name.startswith("compile_")
        }
        assert nodes == methods

    def test_every_node_overrides_the_base_compile(self):
        """No node may inherit ``Expr.compile``, which only raises."""
        for cls in vars(_expr).values():
            if (
                inspect.isclass(cls)
                and issubclass(cls, Expr)
                and "kind" in getattr(cls, "model_fields", {})
            ):
                assert cls.compile is not Expr.compile, f"{cls.__name__} has no compile()"

    def test_null_compiler_traverses_a_nested_tree(self):
        """A backend-agnostic visitor reaches every node without a data store."""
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
        """A plain compiled predicate is a flat, unsourced mask."""
        compiled = CompiledExpr(fn=lambda data: data, axis="obs")
        assert (compiled.jagged, compiled.source, compiled.kind) == (False, None, "mask")
        assert compiled(1) == 1

    def test_replace_swaps_the_callable_and_keeps_metadata(self):
        """``replace`` is how a backend wraps a child without losing its shape."""
        child = CompiledExpr(fn=lambda data: data, axis="obs", jagged=True, source="obsm")
        wrapped = child.replace(fn=lambda data: data * 2)
        assert (wrapped.axis, wrapped.jagged, wrapped.source) == ("obs", True, "obsm")
        assert wrapped(3) == 6

    def test_replace_can_override_metadata_for_a_reduction(self):
        """Reducing a ragged mask flattens it while keeping the axis."""
        child = CompiledExpr(fn=lambda data: data, axis="obs", jagged=True, source="obsm")
        reduced = child.replace(fn=lambda data: data, jagged=False, source=None)
        assert (reduced.axis, reduced.jagged, reduced.source) == ("obs", False, None)


class TestCompilerModuleNeutrality:
    """``_compiler`` defines the interface without importing a backend."""

    def test_compiler_module_does_not_import_backends(self):
        """The interface must not depend on any concrete implementation."""
        imports = _module_level_imports(Path(_compiler.__file__))
        assert not [name for name in imports if "backends" in name]

    def test_compiled_expr_is_untyped_in_its_payload(self):
        """``CompiledExpr`` stays generic so it needs no AnnData import."""
        assert "anndata" not in _external_closure("sidus.tools.query._compiler")
