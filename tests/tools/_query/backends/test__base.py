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

    @pytest.mark.parametrize(
        ("protocol", "engine_cls"),
        [
            (QueryEngine, AnnDataEngine),
            (QueryEngine, SpatialFrameEngine),
            (MergableEngine, SpatialFrameEngine),
        ],
        ids=["anndata", "spatial-frame", "spatial-frame-merge"],
    )
    def test_engine_matches_protocol_when_a_seam_method_changes(self, protocol, engine_cls):
        """Each engine method takes its protocol's parameters; only the return may narrow."""
        names = [n for n, v in vars(protocol).items() if callable(v) and not n.startswith("_")]
        assert names, protocol
        for name in names:
            expected = inspect.signature(getattr(protocol, name)).parameters
            actual = inspect.signature(getattr(engine_cls, name)).parameters
            assert list(actual) == list(expected), name
            for param_name, param in expected.items():
                assert actual[param_name].kind == param.kind, (name, param_name)
                assert actual[param_name].default == param.default, (name, param_name)

    def test_compile_and_execute_run_through_compiler_when_not_overridden(self, gdf):
        """The default ``compile`` and ``execute`` lower and run, on own or passed-in data."""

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
            (SpatialFrameEngine, "gdf", ["select_data", "select_masks"]),
        ],
        ids=["anndata", "spatial-frame"],
    )
    def test_entry_refuses_node_and_join_when_called(self, request, engine_cls, data, names):
        """A bare predicate, a plan mapping, and a bound join are refused before compiling."""
        engine = engine_cls(request.getfixturevalue(data))
        right = Column(field="cell_id", table_name="t")
        joined = Select(join=Join(left=Column(field="cell_id"), right=right))
        for name in [*names, "on_sampleid", "on_region"]:
            entry_point = getattr(engine, name)
            with pytest.raises(QueryPlanTypeError, match="take a plan"):
                entry_point(where("score", 1))
            with pytest.raises(QueryPlanTypeError, match="take a plan"):
                entry_point(select(where=where("score", 1)).model_dump())
            with pytest.raises(NotImplementedError, match="relational join"):
                entry_point(joined)
