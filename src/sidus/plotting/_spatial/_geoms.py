"""
Geometry plotting styles and style resolution for spatial plotting.
"""

from dataclasses import dataclass

from geopandas import GeoDataFrame
from matplotlib.typing import ColorType


from sidus.plotting._spatial._base_styles import LegendStyle, ShapeStyle


@dataclass
class DiscreteGeomLegend(LegendStyle):
    """
    Style for legends of discrete geometry elements in spatial plots.

    Note that the geopandas legend can be in the kwargs as legend_kds,
    but these are the default values for the legend style.

    e.g. `self._geom_kwargs["legend_kwds"] = legend_kwargs`
    """

    ncols: int = 1
    """Number of columns in the legend."""
    loc: str = "center left"
    """Location of the legend on the plot."""
    bbox_to_anchor: tuple[float, float] = (1, 0.5)
    """Bounding box anchor for the legend."""
    framealpha: float = 0.9
    """Alpha value for the legend frame."""
    fancybox: bool = True
    """Whether to use a fancy box for the legend."""
    markerscale: float = 0.6
    """Scale factor for legend markers."""
    fontsize: str | float = "xx-small"
    """Font size for legend text."""


@dataclass
class ContinuousGeomLegend(LegendStyle):
    """
    Style for legends of continuous geometry elements in spatial plots.
    """

    fraction: float = 0.1
    """Fraction of the colorbar to use for the legend."""
    shrink: float = 0.6
    """Shrink factor for the colorbar."""


@dataclass
class GeomStyle(ShapeStyle):
    """
    Style for shape display in spatial plots.

    See the :meth:`geopandas.GeoDataFrame.plot` documentation for
    details on available keyword arguments for shape plotting.
    """

    alpha: float = 0.75
    """
    Alpha (transparency) for shape elements.
    """
    lw: float = 1.0
    """
    Line width for shape elements.
    """
    scheme: str | None = None
    """
    Optional scheme for coloring shape elements.

    Used when a 'color' column is not present.
    """
    column: str | None = None
    """
    Optional column name to use for coloring shape elements.
    """
    color: ColorType | None = None
    """
    Color for shape elements. Used when 'column' is not provided.
    """


@dataclass
class CellsPolygonGeomStyle(GeomStyle):
    """
    Style for cell polygon display in spatial plots.
    """

    alpha: float = 0.25
    """
    Alpha (transparency) for cell polygon elements.
    """
    lw: float = 0.45
    """
    Line width for cell polygon elements.
    """
    edgealpha: float = 0.7
    """
    Alpha (transparency) for edges of cell polygon elements.
    """
    edgelw: float | None = None
    """
    Line width for edges of cell polygon elements.

    If None, uses 'lw' value.
    """


@dataclass
class CellsPointsGeomStyle(GeomStyle):
    """
    Style for cell point display in spatial plots.
    """

    alpha: float = 0.75
    """
    Alpha (transparency) for cell point elements.
    """
    edgecolor: ColorType = "none"
    """
    Edge color for cell point elements.
    """
    lw: float = 0.25
    """
    Line width for cell point elements.
    """
    markersize: float | None = None
    """
    Marker size for cell point elements. If None, uses default size.
    """
    markerscaling: float = 1.0
    """
    Scaling factor for marker size of cell point elements.
    """

    def _set_markersize(self, ganno: GeoDataFrame):
        """
        Set the marker size based on the number of geometries.
        """
        if self.markersize is not None:
            return
        #
        if "radius" in ganno.columns:
            self.markersize = ganno["radius"] * self.markerscaling
            return
        # otherwise, set based on number of geometries
        n = len(ganno)
        #
        if n == 0:
            self.markersize = 1.0
        else:
            # 5 * markerscaling
            self.markersize = max(
                0.5, min(10.0, 100.0 / n * self.markerscaling)
            )


@dataclass
class SpotsGeomsStyle(CellsPointsGeomStyle):
    """
    Style for spot geometry display in spatial plots.

    Inherits from :class:`.GeomStyle` and adds additional styling
    options specific to spot geometries.
    """

    markerscaling: float = 1.25
    """
    Scaling factor for marker size of spot elements.
    """

    def _set_markersize(self, ganno: GeoDataFrame):
        if "radius" in ganno.columns:
            ganno["geometry"] = ganno["geometry"].buffer(
                ganno.radius * self.markerscaling
            )
