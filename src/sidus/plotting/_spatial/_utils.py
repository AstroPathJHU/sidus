"""utilities for plotting the shapes."""

import warnings
from typing import Any

from sidus.logging.warnings import WARN, sidus_warning
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._spatial_layers import ImageLayer, PointsLayer, ShapesLayer
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler import ElementHandler


class _SpatialPlotPrettify:
    """Used to pretty print what will be plotted using repr pretty."""

    @staticmethod
    def repr_with_ref(p: Any, ref: str, *, breakable: bool = True) -> None:
        """Print a string representation of a reference section heading."""
        if breakable:
            p.breakable()
        with p.indent(2):
            p.breakable()
            p.text(f"with {ref}:")

    @staticmethod
    def repr_for_element_types(
        p: Any,
        ehandler: ElementHandler,
        element_type: DataElementType,
        layer: ImageLayer | PointsLayer | ShapesLayer,
    ) -> None:
        """Get the repr pritty print for each element to plot."""
        if not ehandler.has_elements(element_type):
            return
        with p.indent(6):
            for _element in ehandler.elements_for(element_type):
                p.breakable()
                p.pretty(_element)
                with p.indent(4):
                    if _element.element_id in layer.renderers:
                        p.breakable()
                        p.pretty(layer.renderers[_element.element_id])

    @staticmethod
    def repr_plot_settings(p: Any, coordinate_system: str, context: PlotContext) -> None:
        """Print a string representation of the plot context."""
        _SpatialPlotPrettify.repr_with_ref(p, ref="Spatial Context")
        #
        with p.indent(6):
            p.breakable()
            p.text(f"|- Coordinate System: '{coordinate_system}'")
            p.breakable()
            p.text("|- BBox: ")
            p.pretty(context.context.bbox)
        #
        _SpatialPlotPrettify.repr_with_ref(p, ref="Settings")
        #
        with p.indent(6):
            for style in [context.fig_style, context.axes_style, context.legend_style]:
                p.breakable()
                p.text("|- ")
                p.pretty(style)
        p.breakable()
        p.text(")")


def _check_imvisible_deprecation(
    *, imvisible: bool | None, elements_to_plot: list[DataElementType]
) -> list[DataElementType]:
    """Used in :class:`~.SpatialPlot` to check if the old ``imvisible`` argument is set.

    Returns:
        The updated list without the image if imvisible is not set.
        It will also raise a deprecation warning.
    """
    if imvisible is None:
        return elements_to_plot
    with sidus_warning():
        warnings.warn(
            WARN.DEPRECATION % ("imvisible", "elements_to_plot"),
            DeprecationWarning,
            stacklevel=2,
        )
        if not imvisible:
            return [et for et in elements_to_plot if et != DataElementType.IMAGES]
        if imvisible and DataElementType.IMAGES not in elements_to_plot:
            elements_to_plot.append(DataElementType.IMAGES)
    return elements_to_plot
