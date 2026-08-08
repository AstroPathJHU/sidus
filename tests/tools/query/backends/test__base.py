"""Structural tests for the backend execution seam."""

import inspect

from sidus.tools.query.backends._anndata import AnnDataEngine
from sidus.tools.query.backends._base import QueryEngine


class TestQueryEngineSeam:
    """The engine the front end constructs must satisfy the seam."""

    def test_anndata_engine_matches_the_protocol_parameters(self):
        """Each seam operation on the engine matches the protocol's parameters.

        Return annotations may narrow per backend; the parameters may not, or
        the front end could no longer swap engines without changing its calls.
        """
        for name in ("select_masks", "select_data", "on_sampleid", "compile", "execute"):
            protocol = inspect.signature(getattr(QueryEngine, name)).parameters
            engine = inspect.signature(getattr(AnnDataEngine, name)).parameters
            assert list(engine) == list(protocol), name
            for param_name, param in protocol.items():
                assert engine[param_name].kind == param.kind, (name, param_name)
                assert engine[param_name].default == param.default, (name, param_name)
