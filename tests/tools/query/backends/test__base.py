"""Structural tests for the backend execution seam."""

import inspect
from typing import Any

import pytest

from sidus.tools.query._expr import Expr
from sidus.tools.query.backends._anndata import AnnDataEngine
from sidus.tools.query.backends._base import QueryEngine, SupportsMerge
from sidus.tools.query.backends._spatial_frame import SpatialFrameEngine
from sidus.tools.query.dsl import col


class TestQueryEngineSeam:
    """The engine the front end constructs must satisfy the seam."""

    @pytest.mark.parametrize("engine_cls", [AnnDataEngine, SpatialFrameEngine])
    def test_the_engine_matches_the_protocol_when_its_parameters_are_compared(
        self, engine_cls
    ):
        """Each seam operation on the engine matches the protocol's parameters.

        Return annotations may narrow per backend; the parameters may not, or
        the front end could no longer swap engines without changing its calls.
        """
        for name in (
            "select_masks",
            "select_data",
            "on_sampleid",
            "on_region",
            "compile",
            "execute",
        ):
            protocol = inspect.signature(getattr(QueryEngine, name)).parameters
            engine = inspect.signature(getattr(engine_cls, name)).parameters
            assert list(engine) == list(protocol), name
            for param_name, param in protocol.items():
                assert engine[param_name].kind == param.kind, (name, param_name)
                assert engine[param_name].default == param.default, (name, param_name)

    def test_the_frame_engine_matches_the_merge_capability_when_its_parameters_are_compared(
        self,
    ):
        """The spatial frame engine's ``merge`` takes the capability protocol's parameters."""
        protocol = inspect.signature(SupportsMerge.merge).parameters
        engine = inspect.signature(SpatialFrameEngine.merge).parameters
        assert list(engine) == list(protocol)
        for param_name, param in protocol.items():
            assert engine[param_name].kind == param.kind, param_name
            assert engine[param_name].default == param.default, param_name

    def test_compile_and_execute_delegate_to_the_compiler_when_not_overridden(self):
        """The default ``compile``/``execute`` bodies run through ``self._compiler``.

        A minimal structural engine, built without ``QueryEngine.__init__``,
        proves the defaults work for any subclass, not just
        :class:`~.AnnDataEngine`, which overrides every seam method itself. An
        already-compiled artifact passed to ``execute`` runs without a second
        compile call.
        """

        class _RecordingArtifact:
            """A compiled artifact recording the data it ran against."""

            def __init__(self):
                self.calls: list[Any] = []

            def __call__(self, data):
                self.calls.append(data)
                return data

        class _StubCompiler:
            """A compiler recording each expression it compiles."""

            def __init__(self):
                self.compiled: list[Expr] = []

            def compile(self, expr):
                """Compile the given expression."""
                self.compiled.append(expr)
                return _RecordingArtifact()

        class _StubEngine(QueryEngine):
            """A structural engine set up without the protocol's ``__init__``."""

            def __init__(self, data, compiler):
                self.data = data
                self._compiler = compiler

        compiler = _StubCompiler()
        engine = _StubEngine(data="table", compiler=compiler)
        expr = col("x")

        artifact = engine.compile(expr)
        assert compiler.compiled == [expr]
        assert isinstance(artifact, _RecordingArtifact)

        result = engine.execute(expr)
        assert compiler.compiled == [expr, expr]
        assert result == "table"

        already_compiled = _RecordingArtifact()
        result = engine.execute(already_compiled)
        assert compiler.compiled == [expr, expr]
        assert already_compiled.calls == ["table"]
        assert result == "table"
