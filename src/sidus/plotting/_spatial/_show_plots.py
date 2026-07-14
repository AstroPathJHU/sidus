"""Methods and classes for visualizing images."""

from sidus.logging.warnings import deprecated_class
from sidus.plotting.spatial_plots import SpatialPlot


@deprecated_class(SpatialPlot)
class ShowImage(SpatialPlot):
    """Deprecated wrapper around :class:`~.SpatialPlot`."""


@deprecated_class(SpatialPlot)
class ShowShapes(SpatialPlot):
    """Deprecated wrapper around :class:`~.SpatialPlot`."""
