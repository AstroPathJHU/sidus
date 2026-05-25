"""
Base Style classes for spatial plotting.
"""

from collections.abc import Mapping

from dataclasses import InitVar, dataclass, field, fields
from types import MappingProxyType
from typing import Any, Literal, Self

from cycler import cycler, Cycler
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.typing import ColorType


from sidus.tools.elements._elements import SpatialContext


@dataclass
class SpatialStyleBase:
    """
    Base Style for spatial plotting.

    Provides common attributes and methods for spatial plot styles.
     - See specific Style classes for details on available styling options.

    .. seealso::

        :class:`.FontSizeStyle`
            - For styling font sizes of plot elements.
        :class:`.SpatialFigure`
            - For styling figure properties like size and resolution.
        :class:`.SpatialAxes`
            - For styling axes properties like visibility and color cycle.
        :class:`.ImageStyle`
            - For styling image display properties in spatial plots.
        :class:`.ShapeStyle` and :class:`.GeomStyle`
            - For styling shape display properties in spatial plots.
        :class:`.DataShadeStyle` and :class:`.DiscreteDataShadeStyle`
            - For styling data shading properties in spatial plots.
    """

    data: Any = None
    """
    Field to hold data relevant to the style.

    e.g. a GeoDataFrame for shape styles or a DataArray
    for image styles.
    """
    kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Field defaults for the plotting style backend.
    """

    @classmethod
    def from_inputs(cls, **kwargs) -> Self:
        """
        Factory method to create a Style instance from user inputs.

        This method can be extended to include logic for resolving styles
        based on user-provided inputs, such as default values or style presets.
        """
        kwargs = dict(kwargs)
        fld_kwargs = {
            f.name: kwargs.pop(f.name) for f in fields(cls) if f.name in kwargs
        }
        fld_kwargs["kwargs"] = kwargs
        return cls(**fld_kwargs)


@dataclass
class FontSizeStyle:
    """
    Font size Style for spatial plots.
    """

    fontsize: int | None = 6
    """
    Base font size for the plot.
    """
    x_large: float | None = None
    """
    Font size for title and legend.
    """
    large: float | None = None
    """
    Font size for axis labels.
    """
    medium: float | None = None
    """
    Font size for tick labels.
    """
    small: float | None = None
    """
    Font size for annotations.
    """
    x_small: float | None = None
    """
    Font size for minor tick labels.
    """
    xx_small: float | None = None
    """
    Font size for very small text elements.
    """
    _used_for: dict[str, str] = field(
        default_factory=lambda: {
            "title": "small",
            "ylabel": "xx_small",
            "xlabel": "xx_small",
            "yticks": "xx_small",
            "xticks": "xx_small",
        }
    )

    def __post_init__(self):
        """
        Set derived font sizes based on the base font size if not provided.
        """
        if self.fontsize is None:
            return
        #
        if self.x_large is None:
            self.x_large = self.fontsize * 1.2
        if self.large is None:
            self.large = self.fontsize * 1.1
        if self.medium is None:
            self.medium = self.fontsize
        if self.small is None:
            self.small = self.fontsize * 0.9
        if self.x_small is None:
            self.x_small = self.fontsize * 0.8
        if self.xx_small is None:
            self.xx_small = self.fontsize * 0.7

    def _set_fontsize(
        self, ax: Axes, element: str, color: ColorType | None = None
    ):
        """
        Set the font size for an element on the given axes.
        """
        fontsize_key = self._used_for.get(element)
        fontsize = getattr(self, fontsize_key) if fontsize_key else None

        if fontsize is None:
            return
        #
        setter = getattr(ax, f"set_{element}", None)
        element_text = getattr(ax, f"get_{element}", None)
        #
        if setter is not None and element_text is not None:
            setter(element_text, fontsize=fontsize, color=color)

    def _handle_tick_fontsize(
        self,
        ax: Axes,
        tick_id: str,
        color: ColorType | None = None,
        max_tick: int | None = None,
    ):
        """
        Handle setting font size for tick labels.
        """
        element = f"{tick_id}ticks"
        #
        tick_min, tick_max = getattr(ax, f"get_{tick_id}lim")()
        # invert if needed
        if tick_max < tick_min:
            tick_min, tick_max = tick_max, tick_min
        # bound to max input
        if max_tick is not None:
            tick_max = max_tick
        # bound to tick limits
        ticks = [
            tick
            for tick in getattr(ax, f"get_{element}")()
            if tick_min <= tick <= tick_max
        ]
        getattr(ax, f"set_{element}")(ticks)

        fontsize_key = self._used_for.get(element)
        fontsize = getattr(self, fontsize_key) if fontsize_key else None

        if fontsize is None:
            return
        #
        ax.tick_params(axis=tick_id, labelsize=fontsize, color=color)

    def handle_fontsizes(
        self,
        ax: Axes,
        color: ColorType | None = None,
        max_tick: int | None = None,
    ):
        """
        Set font sizes for all elements on the given axes.
        """
        for element in self._used_for:
            if element in ["xticks", "yticks"]:
                tick_id = element[0]
                self._handle_tick_fontsize(
                    ax, tick_id, color=color, max_tick=max_tick
                )
            else:
                self._set_fontsize(ax, element, color=color)


@dataclass
class SpatialFigure(SpatialStyleBase):
    """
    Style Style for the figure of spatial plots.
    """

    figsize: tuple[float, float] = (3, 3)
    """
    Figure size in inches (width, height).
    """
    dpi: int = 200
    """
    Dots per inch (resolution) for the figure.
    """
    facecolor: ColorType | None = "black"
    """
    Face color for the figure.
    """
    layout: str = "constrained"
    """
    Layout setting for the figure.
    """

    def create_figure(self) -> Figure:
        """
        Create a Matplotlib Figure with the specified style Style.
        """
        fig = plt.figure(
            figsize=self.figsize,
            dpi=self.dpi,
            facecolor=self.facecolor,
            layout=self.layout,
            **self.kwargs,
        )
        #
        return fig


@dataclass
class SpatialAxes(SpatialStyleBase):
    """
    Style Style for the axes of spatial plots.
    """

    axes_visible: bool = True
    """
    Whether to display axes.
    """
    prop_cycle: Cycler = field(
        default_factory=lambda: cycler(
            color=[
                "#0173b2",
                "tab:orange",
                "#029e73",
                "#D55E00",
                "#cc78bc",
                "#ca9161",
                "#fbafe4",
                "#949494",
                "#ece133",
                "#56b4e9",
                # "#0072B2",
                # "#009E73",
                # "#D55E00",
                # "#CC79A7",
                # "#F0E442",
                # "#56B4E9",
            ],
        ),
    )
    """
    Property cycle for axes, defining default colors for plot elements.
    """


@dataclass
class PlotContext:
    """
    Context for spatial plotting, including coordinate system and bounding box.
    """

    context: SpatialContext
    """
    Resolved spatial context for elements selected.
    Includes coordinate system, bounding box, and total bounds.
    """
    ax: Axes | None = None
    """
    Matplotlib Axes object for plotting.
    """
    figure: Figure | None = field(default_factory=lambda: None, init=False)
    """
    Matplotlib Figure object for plotting.
    """
    fig_style: SpatialFigure = field(default_factory=SpatialFigure, init=False)
    """
    Stored SpatialFigure Style for figure properties.
    """
    axes_style: SpatialAxes = field(default_factory=SpatialAxes, init=False)
    """
    Stored SpatialAxes Style for axes properties.
    """
    fig_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional keyword arguments for figure creation.
    """
    axes_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional keyword arguments for axes creation.
    """
    legend_kwargs: Mapping[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for legend display.
    """
    imshow_kwargs: Mapping[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for image display.
    """
    shapes_kwargs: Mapping[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for shape display.
    """
    points_kwargs: Mapping[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments for point display.
    """
    axes_visible: bool | None = None
    """
    Optional axes visibility override for this plotting context.
    """
    fontsize: InitVar[int | None] = 6
    """
    Base font size for the plot, used to derive other font sizes.
    """
    fontsize_style: FontSizeStyle = field(
        default_factory=FontSizeStyle, init=False
    )
    """
    Stored FontSizeStyle for managing font sizes of plot elements.
    """
    datashader_threshold: int = 5_000
    """
    Threshold for number of geometries to switch to datashader
    """
    shapes_backend: Literal["geopandas", "datashader", "auto"] = "auto"
    """
    Default backend to use for plotting shapes

    Options include 'geopandas', 'datashader', and 'auto',
    which uses datashader if number of geometries exceeds
    """

    def __post_init__(
        self,
        fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
        axes_kwargs: Mapping[str, Any] = MappingProxyType({}),
        fontsize: int | None = 6,
    ):
        self.legend_kwargs = dict(self.legend_kwargs)
        self.imshow_kwargs = dict(self.imshow_kwargs)
        self.shapes_kwargs = dict(self.shapes_kwargs)
        self.points_kwargs = dict(self.points_kwargs)
        self.fig_style = SpatialFigure.from_inputs(**fig_kwargs)
        self.axes_style = SpatialAxes.from_inputs(**axes_kwargs)
        self.fontsize_style = FontSizeStyle(fontsize=fontsize)

    def get_axes(self) -> tuple[Figure, Axes]:
        """
        Create a Matplotlib Axes with the specified style Style.
        """
        if self.ax is not None:
            return self.ax.figure, self.ax
        #
        if self.figure is None:
            self.figure = self.fig_style.create_figure()
        #
        self.ax = self.figure.add_subplot(111)
        return self.figure, self.ax

    @property
    def viewport_size(self) -> tuple[float, float]:
        """
        Compute the viewport size in pixels based on figure size and DPI.

        Returns:
            Tuple of (height, width) in pixels.
        """
        w, h = self.fig_style.figsize
        dpi = self.fig_style.dpi
        #
        return (h * dpi, w * dpi)


@dataclass
class LegendStyle(SpatialStyleBase):
    """
    Style for legends in spatial plots.
    """

    legend_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments passed to :func:`matplotlib.axes.Axes.legend`.
    """


@dataclass
class ShapeStyle(SpatialStyleBase):
    """
    Style for shape display in spatial plots.
    """

    backend: Literal["geopandas", "datashader", "auto"] = "auto"
    """
    Backend to use for plotting shapes.

    Options include 'geopandas' and 'datashader'.
    """
    categorical: bool = False
    """
    Whether to treat shape elements as categorical for coloring.
    """

    shapes_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Additional keyword arguments passed to :func:`matplotlib.axes.Axes.plot`
    for shape elements.
    """

    cmap: str | Colormap | None = None
    """
    Colormap for coloring shape elements.

    Valid Colormaps:

        - a list of colors
        - a valid color map
        - the name of a valid ``matplotlib`` colormap
        - a mapping with keys for ``column`` categories and values
            specifying the colors
        - a :class:`~pandas.DataFrame` with a color column and a column
            the same name as ``column`` input for the categories.

    """
