"""Geometry plotting styles and style resolution for spatial plotting."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType
from typing import Any

from geopandas import GeoDataFrame
from matplotlib.typing import ColorType

from sidus.plotting._spatial._base_styles import LegendStyle, ShapeStyle


@dataclass(repr=False)
class DiscreteGeomLegend(LegendStyle):
    """Style for legends of discrete geometry elements in spatial plots.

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


@dataclass(repr=False)
class ContinuousGeomLegend(LegendStyle):
    """Style for legends of continuous geometry elements in spatial plots."""

    fraction: float = 0.1
    """Fraction of the colorbar to use for the legend."""
    shrink: float = 0.6
    """Shrink factor for the colorbar."""


@dataclass(repr=False)
class GeomStyle(ShapeStyle):
    """Style for shape display in spatial plots.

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
    edgecolor: ColorType = None
    """
    Edge color for cell point elements.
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
    scheme: str | None = None
    """
    Optional scheme for coloring shape elements.

    Used when a 'color' column is not present.
    """
    legend: bool = False
    """
    Whether to include a legend for the shape elements.

    only works with geopandas.
    """
    legend_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional arguments passed to :meth:`~matplotlib.axes.Axes.legend`.

    These are the arguments passed to the legend kwargs argument.
    """
    legend_kwds: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for legend display related to shapes.

    These are the arguments passed to the legend_kwds argument
    inside the shapes_kwargs argument which is how geopandas receives
    legend kwargs.
    """

    # pylint: disable=arguments-differ
    def __post_init__(
        self,
        as_datashader: bool,
        as_geopandas: bool,
        legend_kwargs: Mapping[str, Any],
    ):
        super().__post_init__(as_datashader, as_geopandas)
        self.legend_kwds = {**legend_kwargs, **self.legend_kwds}
        #
        if self.edgelw is None:
            self.edgelw = self.lw
        if self.edgealpha is None:
            self.edgealpha = self.alpha

    def set_markersize(self, ganno: GeoDataFrame) -> None:
        """Set the marker size based on the number of geometries."""

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        kwargs = super().to_kwargs()
        kwargs.update(
            {
                "alpha": self.alpha,
                "lw": self.lw,
                "scheme": self.scheme,
                "legend_kwds": self.legend_kwds,
            }
        )
        return kwargs


@dataclass(repr=False)
class CellsPolygonGeomStyle(GeomStyle):
    """Style for cell polygon display in spatial plots."""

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


@dataclass(repr=False)
class CellsPointsGeomStyle(GeomStyle):
    """Style for cell point display in spatial plots."""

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

    def set_markersize(self, ganno: GeoDataFrame) -> None:
        """Set the marker size based on the number of geometries."""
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

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting."""
        kwargs = super().to_kwargs()
        kwargs.update(
            {
                "edgecolor": self.edgecolor,
                "markersize": self.markersize,
            }
        )
        return kwargs


@dataclass(repr=False)
class SpotsGeomStyle(CellsPointsGeomStyle):
    """Style for spot geometry display in spatial plots.

    Inherits from :class:`~.GeomStyle` and adds additional styling
    options specific to spot geometries.
    """

    markerscaling: float = 1.25
    """
    Scaling factor for marker size of spot elements.
    """

    def set_markersize(self, ganno: GeoDataFrame) -> None:
        """Set the marker size based on the radius of the geometries."""
        if "radius" in ganno.columns:
            ganno["geometry"] = ganno["geometry"].buffer(
                ganno.radius * self.markerscaling
            )
