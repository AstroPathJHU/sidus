"""Static and interactive plots of :class:`~spatialdata.SpatialData` elements and tables.

Import the package as ``pl``, with ``from sidus import plotting as pl``.
"""

from sidus.plotting._hvplots.hv_save import save_plot
from sidus.plotting._spatial._show_plots import ShowImage, ShowShapes
from sidus.plotting._spatial._style_help import style_help
from sidus.plotting.hv_plot import (
    ensure_backend,
    metrics_plot,
    pca_heatmap,
    ranked_heatmap,
    scatter_plot,
)
from sidus.plotting.spatial_plots import SpatialPlot, SubPlots

__all__ = (
    "ShowImage",
    "ShowShapes",
    "SpatialPlot",
    "SubPlots",
    "ensure_backend",
    "metrics_plot",
    "pca_heatmap",
    "ranked_heatmap",
    "save_plot",
    "scatter_plot",
    "style_help",
)
