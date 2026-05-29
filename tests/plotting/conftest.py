"""Fixtures for spatial plotting tests."""

import pytest

from sidus.plotting._spatial._base_styles import PlotContext
from sidus.shared.utils.sdata_utils import BBox
from sidus.tools.elements._elements import SpatialContext


@pytest.fixture
def plot_context() -> PlotContext:
    """Build a minimal plot context with bbox and matplotlib axes."""
    context = SpatialContext(
        coordinate_system="global", bbox=BBox.from_input((0.0, 0.0, 2.0, 2.0))
    )
    out = PlotContext(context=context)
    out.create_axes()
    return out
