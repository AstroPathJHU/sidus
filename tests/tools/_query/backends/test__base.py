"""Structural tests for the backend execution seam."""

import inspect

import pytest

from sidus.logging.exceptions import QueryPlanTypeError
from sidus.tools._query import col, select, where
from sidus.tools._query._expr import Column, Join, Select
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._base import MergableEngine, QueryEngine
from sidus.tools._query.backends._spatial_frame import SpatialFrameCompiler, SpatialFrameEngine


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
        protocol = inspect.signature(MergableEngine.merge).parameters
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


class TestPlanGuard:
    """Every selection and restriction entry point takes a plan and refuses a joined one."""

    @pytest.mark.parametrize(
        ("engine_cls", "data", "names"),
        [
            (AnnDataEngine, "adata", ["select_data", "select_masks", "select_table"]),
            (AnnDataEngine, "adata", ["on_sampleid", "on_region"]),
            (SpatialFrameEngine, "gdf", ["select_data", "select_masks"]),
            (SpatialFrameEngine, "gdf", ["on_sampleid", "on_region"]),
        ],
        ids=[
            "anndata-selection",
            "anndata-restriction",
            "frame-selection",
            "frame-restriction",
        ],
    )
    def test_the_entry_point_refuses_a_bare_node_and_a_joined_plan_when_it_takes_a_plan(
        self, request, engine_cls, data, names
    ):
        """A bare predicate, a raw plan mapping, and a bound join are refused before compiling."""
        engine = engine_cls(request.getfixturevalue(data))
        right = Column(field="cell_id", table_name="t")
        joined = Select(join=Join(left=Column(field="cell_id"), right=right))
        for name in names:
            entry_point = getattr(engine, name)
            with pytest.raises(QueryPlanTypeError, match="take a plan; got a 'where'"):
                entry_point(where("score", 1))
            with pytest.raises(QueryPlanTypeError, match="take a plan; got a 'dict'"):
                entry_point(select(where=where("score", 1)).model_dump())
            with pytest.raises(NotImplementedError, match="relational join"):
                entry_point(joined)
