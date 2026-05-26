"""
Methods and classes for visualizing shapes
"""

from collections.abc import MutableMapping
from types import MappingProxyType
from typing import Any

from sidus.logging.warnings import deprecated_arg_name, deprecated_class
from sidus.plotting._spatial._utils import ShapesRendererFactory
from sidus.plotting.viz_base import VizBase

from sidus.plotting._spatial._base_styles import ShapeStyle


class SpatialShapesPlot(VizBase):
    """Composition-based shape plotting API."""

    PLOT_PARENT = "SHAPES"

    def __init__(
        self,
        *args,
        backend: str = "auto",
        shapes_kwargs: MutableMapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #
        backend = backend or self.plot_context.shapes_backend
        legend_kwargs = self.plot_context.legend_style.to_kwargs()
        self._shapes_style = ShapeStyle.from_inputs(
            backend=backend, **legend_kwargs, **shapes_kwargs
        )

    def get_shapes_renderer_factory(self):
        """Helper method to resolve a shapes renderer by ID."""
        #
        return ShapesRendererFactory(
            shapes_handler=self.ehandler.shapes,
            plot_context=self.plot_context,
            style=self._shapes_style,
        )

    def show(self):
        """
        Display the shapes over the image.

        Plots shapes, cells, and annotations using the specified configurations.
        """
        super().show()
        #
        if self.PLOT_PARENT == "SHAPES" and not self.ehandler.shapes:
            raise ValueError(
                f"No shapes found for requested ids: "
                f"{self.ehandler.element_ids}. Please verify input data, "
                "sampleid, and shapes parameters."
            )
        #
        _renderer_factory = self.get_shapes_renderer_factory()
        shapes_data = self.ehandler.shapes.get_shapes()
        #
        for element_id, ganno in shapes_data.items():
            if ganno.empty:
                continue
            render_cls = _renderer_factory.resolve_shape_renderer(
                element_id, ganno
            )
            if render_cls is not None:
                render_cls.render()
        #
        self.plot_context.ax.set(**self.plot_context.axes_style.kwargs)
        self._handle_fonts()


@deprecated_class(SpatialShapesPlot)
class ShowShapes(SpatialShapesPlot):
    """Deprecated wrapper around :class:`.SpatialShapesPlot`."""

    @deprecated_arg_name({"shapes_element_id": "shapes"})
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
