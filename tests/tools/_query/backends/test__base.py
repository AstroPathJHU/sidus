"""Structural tests for the backend execution seam."""

import inspect

import pytest

from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._base import QueryEngine, SupportsMerge
from sidus.tools._query.backends._spatial_frame import SpatialFrameCompiler, SpatialFrameEngine
from sidus.tools.query_dsl import col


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

    def test_compile_and_execute_run_through_the_compiler_when_not_overridden(self, gdf):
        """The default ``compile``/``execute`` bodies lower through ``self._compiler`` and run.

        A minimal structural engine, built without ``QueryEngine.__init__``,
        proves the defaults work for any subclass; the real engines override
        every seam method themselves. An already-compiled artifact runs as
        given, against the engine's frame or the frame passed in.
        """

        class _StubEngine(QueryEngine):
            """A structural engine set up without the protocol's ``__init__``."""

            def __init__(self, data, compiler):
                self.data = data
                self._compiler = compiler

        engine = _StubEngine(gdf, SpatialFrameCompiler(gdf))
        artifact = engine.compile(col("score"))
        assert artifact.column_key == "score"
        assert engine.execute(col("score")).tolist() == [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]
        assert engine.execute(artifact).tolist() == [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]
        assert engine.execute(artifact, data=gdf.iloc[:2]).tolist() == [0.1, 0.5]
