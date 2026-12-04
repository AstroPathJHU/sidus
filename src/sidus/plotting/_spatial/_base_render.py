"""Base rendering class for spatial plots, providing common functionality for rendering elements."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

import dask.dataframe as dd

from sidus.plotting._spatial._base_styles import PlotContext, SpatialStyleBase
from sidus.shared._types import SpatialElementType

type SpatialPlotDataGeneric = SpatialElementType
"""The input data for the spatial plot, which can be any of the spatial element types."""

type SpatialPlotStyleGeneric = SpatialStyleBase
"""The style for the spatial plot."""


class SpatialPlotRenderer[
    SpatialPlotDataGeneric: SpatialElementType,
    SpatialPlotStyleGeneric: SpatialStyleBase,
](ABC):
    """One resolved element, its resolved style, and the axes they draw on.

    A renderer is the last stage of the spatial plotting pipeline: a factory
    has already chosen the concrete style class and the data to draw, so a
    renderer holds no unresolved choices and :meth:`render` runs for its side
    effect on ``plot_context.ax``.
    """

    def __init__(
        self,
        data: SpatialPlotDataGeneric,
        style: SpatialPlotStyleGeneric,
        plot_context: PlotContext,
    ) -> None:
        self.data = data
        self.style = style
        self.plot_context = plot_context

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:  # noqa: FBT001
        """Return a detailed string representation of this element."""
        #
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        p.text(f"{self.__class__.__name__}:")
        #
        with p.indent(4):
            p.breakable()
            p.text("|- ")
            p.pretty(self.style)
        for label, value in self._repr_details():
            p.breakable()
            p.text(f"|- {label}: ")
            p.pretty(value)

    def _repr_details(self) -> Iterator[tuple[str, Any]]:
        """Yield extra ``label, value`` lines shown after the style."""
        return iter(())

    @abstractmethod
    def render(self) -> None:
        """Render the element to the spatial plot."""

    def _resolve_data_column(
        self, column: str | None = None, data: SpatialPlotDataGeneric | None = None
    ) -> SpatialPlotDataGeneric:
        """Return ``data`` with ``column`` readable as a column.

        A frame that holds ``column`` as a named index level gets that level reset into
        a column on a new frame; ``self.data`` is never changed. A dask frame resets its
        one index. Nothing to resolve returns ``data`` as is.
        """
        data = self.data if data is None else data

        if not column or column in data.columns:
            return data
        if isinstance(data, dd.DataFrame):
            return data.reset_index()
        return data.reset_index(level=column)
