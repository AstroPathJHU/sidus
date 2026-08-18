"""Base Style classes for spatial plotting."""

import warnings
from collections.abc import Mapping
from dataclasses import InitVar, asdict, dataclass, field, fields
from types import MappingProxyType
from typing import Any, Self

import dask.dataframe as dd
import matplotlib.pyplot as plt
from cycler import Cycler, cycler
from geopandas import GeoDataFrame
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import ColorType
from xarray import DataArray, DataTree

from sidus.logging.warnings import sidus_warning
from sidus.shared._constants.plotconst import SpatialPlotDefaults
from sidus.tools.elements._elements import BaseElement, SpatialContext
from sidus.tools.query._expr import Expr
from sidus.tools.query._query import Query
from sidus.utils._utils import _parse_dataclass_fields


@dataclass(repr=False)
class SpatialStyleBase:
    """Base Style for spatial plotting.

    Provides common attributes and methods for spatial plot styles.
     - See specific Style classes for details on available styling options.

    .. seealso::

        :class:`~.FontSizeStyle`
            - For styling font sizes of plot elements.
        :class:`~.SpatialFigure`
            - For styling figure properties like size and resolution.
        :class:`~.SpatialAxes`
            - For styling axes properties like visibility and color cycle.
        :class:`~.ImageStyle`
            - For styling image display properties in spatial plots.
        :class:`~.ShapeStyle` and :class:`~.GeomStyle`
            - For styling shape display properties in spatial plots.
        :class:`~.DatashaderStyle` and :class:`~.DiscreteDatashaderStyle`
            - For styling data shading properties in spatial plots.
    """

    data: GeoDataFrame | DataArray | DataTree | dd.DataFrame = None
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
    def from_inputs(cls, data: Any | None = None, **kwargs) -> Self:
        """Factory method to create a Style instance from user inputs.

        This method can be extended to include logic for resolving styles
        based on user-provided inputs, such as default values or style presets.
        """
        fld_kwargs = _parse_dataclass_fields(cls, kwargs)
        data, fld_kwargs = cls._resolve_datakey(data, fld_kwargs)
        _ = fld_kwargs.pop("resolved_column", None)
        return cls(data=data, **fld_kwargs)

    @classmethod
    def from_element(
        cls,
        data: Any | None = None,
        element: BaseElement | None = None,
        style: Self | None = None,
        sub_key: str | None = None,
    ) -> Self:
        """Factory method to create a Style from an element and user inputs.

        This method can be used to create a style instance that incorporates
        properties from a data element (e.g. an image or shape element) along
        with additional user-provided styling options.

        Args:
            data: Optional data to be associated with the style.
            element: An optional BaseElement instance to derive style
                properties from.
            style: An optional existing Style instance to merge with.
            sub_key: An optional key to extract specific sub-properties
                from the element or style.
        """
        element_dict = asdict(element) if element is not None else {}
        element_kwargs = element_dict.pop("kwargs", {})
        #
        if sub_key is not None and sub_key in element_kwargs:
            element_kwargs = element_kwargs.get(sub_key)
        #
        style_dict = asdict(style) if style is not None else {}
        style_kwargs = style_dict.pop("kwargs", {})
        if sub_key is not None and sub_key in style_kwargs:
            style_kwargs = style_kwargs.get(sub_key)
        #
        element_kwargs_in_style = {k: v for k, v in element_dict.items() if k in style_dict}
        #
        merged_kwargs = cls._merge_dicts(
            style_dict, style_kwargs, element_kwargs, element_kwargs_in_style
        )
        fld_kwargs = _parse_dataclass_fields(cls, merged_kwargs)
        data, fld_kwargs = cls._resolve_datakey(data, fld_kwargs)
        _ = fld_kwargs.pop("resolved_column", None)
        #
        return cls(data=data, **fld_kwargs)

    @classmethod
    def from_style(cls, style: Self | None = None, **kwargs) -> Self:
        """Factory method to create from an existing style and user inputs.

        This method can be used to create a new style instance that incorporates
        properties from an existing style along with additional user-provided
        styling options.

        Args:
            style: An optional existing Style instance to merge with.
            kwargs: Additional keyword arguments to override or extend the
                existing style properties.
        """
        style_dict = {} if style is None else style.style_update_kwargs()
        style_kwargs = style_dict.pop("kwargs", {})
        #
        merged_kwargs = cls._merge_dicts(style_dict, style_kwargs, kwargs)
        fld_kwargs = _parse_dataclass_fields(cls, merged_kwargs)
        #
        return cls(**fld_kwargs)

    def style_update_kwargs(self) -> dict[str, Any]:
        """Return constructor kwargs that preserve resolved style state."""
        return {fld.name: getattr(self, fld.name) for fld in fields(self) if fld.init}

    @staticmethod
    def _resolve_datakey(
        data: Any | None, fld_kwargs: dict[str, Any]
    ) -> tuple[Any | None, dict[str, Any]]:
        #
        fld_data = fld_kwargs.pop("data", None)
        data = data if data is not None else fld_data
        #
        return data, fld_kwargs

    @staticmethod
    def _merge_dicts(*dicts: Mapping[str, Any]) -> dict[str, Any]:
        """Merge multiple dictionaries, giving precedence to earlier ones."""
        out = {}
        #
        for config in dicts:
            if not config:
                continue
            for key, value in config.items():
                if key in ("where", "column", "query"):
                    if (
                        (isinstance(value, Query) and value.labels)
                        or (isinstance(value, list | tuple) and value)
                        or (isinstance(value, Expr) and value is not None)
                    ):
                        out[key] = value
                elif value is not None:
                    out[key] = value
                #
        return out

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:  # noqa: FBT001
        """Return a detailed string representation of this element."""
        #
        if cycle:
            p.text(f"{self.__class__.__name__}(...)")
            return
        #
        p.text(f"{self.__class__.__name__}(")
        #
        flds_dict = {fld.name: getattr(self, fld.name) for fld in fields(self)}
        valid_flds = {
            k: v
            for k, v in flds_dict.items()
            if v is not None and not (isinstance(v, Mapping) and not v) and k != "data"
        }
        #
        for idx, (fld, value) in enumerate(valid_flds.items()):
            if idx:
                p.text(", ")
            p.text(f"{fld}={value!r}")
        p.text(")")

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting.

        This method can be extended in specific Style subclasses to include
        logic for converting style attributes into the appropriate format for
        the plotting backend.
        """
        return self.kwargs


@dataclass
class FontSizeStyle:
    """Font size Style for spatial plots."""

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

    def __post_init__(self) -> None:
        """Set derived font sizes based on the base font size."""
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

    def _set_fontsize(self, ax: Axes, element: str, color: ColorType | None = None) -> None:
        """Set the font size for an element on the given axes."""
        fontsize_key = self._used_for.get(element)
        fontsize = getattr(self, fontsize_key) if fontsize_key else None

        if fontsize is None:
            return
        #
        setter = getattr(ax, f"set_{element}", None)
        element_text = getattr(ax, f"get_{element}", None)()
        #
        if setter is not None and element_text is not None:
            setter(element_text, fontsize=fontsize, color=color)

    def _handle_tick_fontsize(
        self,
        ax: Axes,
        tick_id: str,
        color: ColorType | None = None,
        max_tick: int | None = None,
    ) -> None:
        """Handle setting font size for tick labels."""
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
            tick for tick in getattr(ax, f"get_{element}")() if tick_min <= tick <= tick_max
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
        xmax_tick: int | None = None,
        ymax_tick: int | None = None,
    ) -> None:
        """Set font sizes for all elements on the given axes."""
        for element in self._used_for:
            if element in ["xticks", "yticks"]:
                tick_id = element[0]
                max_tick = xmax_tick if tick_id == "x" else ymax_tick
                self._handle_tick_fontsize(ax, tick_id, color=color, max_tick=max_tick)
            else:
                self._set_fontsize(ax, element, color=color)

    def add_arial(self) -> None:
        """Add arial font to sys fonts."""
        font_files = font_manager.findSystemFonts(fontpaths=None, fontext="ttf")
        #
        prop = None
        #
        for font_file in font_files:
            if "arial.ttf" in font_file:
                font_manager.fontManager.addfont(font_file)
                prop = font_manager.FontProperties(fname=font_file)
        #
        if prop is None:
            with sidus_warning():
                warnings.warn("No arial font found in system fonts", stacklevel=2)


@dataclass(repr=False)
class SpatialFigure(SpatialStyleBase):
    """Style Style for the figure of spatial plots."""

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
        """Create a Matplotlib Figure with the specified style Style."""
        return plt.figure(
            figsize=self.figsize,
            dpi=self.dpi,
            facecolor=self.facecolor,
            layout=self.layout,
            **self.kwargs,
        )

    @classmethod
    def from_figure(cls, figure: Figure) -> Self:
        """Create a SpatialFigure Style from an existing Matplotlib Figure."""
        return cls(
            figsize=figure.get_size_inches(),
            dpi=figure.dpi,
            facecolor=figure.get_facecolor()[:3],
            layout=figure.get_layout_engine(),
        )


@dataclass(repr=False)
class SpatialAxes(SpatialStyleBase):
    """Style Style for the axes of spatial plots."""

    axes_visible: bool = False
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
    label_color: ColorType | None = None
    """
    Color for axis labels and ticks, determined based on figure facecolor.
    """
    fontsize: InitVar[int | None] = SpatialPlotDefaults.FONTSIZE
    """
    Base font size for the plot, used to derive other font sizes.
    """
    fontsize_style: FontSizeStyle = field(default_factory=FontSizeStyle, init=False)
    """
    Stored FontSizeStyle for managing font sizes of plot elements.
    """
    origin: str = "upper"
    """
    Origin for image display, passed to imshow. 'upper' or 'lower'.
    """

    def __post_init__(self, fontsize: int | None) -> None:
        self.fontsize_style = FontSizeStyle(fontsize=fontsize)

    def style_update_kwargs(self) -> dict[str, Any]:
        """Return constructor kwargs preserving resolved font size state."""
        kwargs = super().style_update_kwargs()
        kwargs["fontsize"] = self.fontsize_style.fontsize
        return kwargs

    def bounds_to_extent(
        self, xmin: float, xmax: float, ymin: float, ymax: float
    ) -> list[float]:
        """Convert bounding box to an extent for the current origin.

        Follows matplotlib ``imshow`` semantics: with ``origin="upper"`` row 0
        of a raster is drawn at the top of the extent, so a raster whose row 0
        sits at ``ymin`` (images and datashader aggregations) needs ``ymin`` in
        the top slot and the y axis runs downward. With ``origin="lower"`` row 0
        is drawn at the bottom and the y axis runs upward. The same extent is
        used for ``ax.set_ylim`` so rasters and vector geometries agree.

        Args:
            xmin: Minimum x-coordinate of the bounding box.
            xmax: Maximum x-coordinate of the bounding box.
            ymin: Minimum y-coordinate of the bounding box.
            ymax: Maximum y-coordinate of the bounding box.

        Returns:
            A list of ``[left, right, bottom, top]`` suitable for imshow extent
            and axis limits.
        """
        if self.origin == "upper":
            return [xmin, xmax, ymax, ymin]
        if self.origin == "lower":
            return [xmin, xmax, ymin, ymax]
        origin_error_msg = f"Invalid origin '{self.origin}'. Must be 'upper' or 'lower'."
        raise ValueError(origin_error_msg)


@dataclass(repr=False)
class LegendStyle(SpatialStyleBase):
    """Style for legends in spatial plots."""

    legend: bool = False
    """
    Whether to display a legend.
    """

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting.

        This method can be extended in specific Style subclasses to include
        logic for converting style attributes into the appropriate format for
        the plotting backend.
        """
        return {"legend": self.legend, "legend_kwargs": self.kwargs}


@dataclass
class PlotContext:
    """Context for spatial plotting, coordinate system and bounding box."""

    context: SpatialContext | None = None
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
    fig_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional keyword arguments for figure creation.
    """
    legend_style: LegendStyle = field(default_factory=LegendStyle, init=False)
    """
    Stored LegendStyle for legend properties.
    """
    legend_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional keyword arguments for legend display.
    """
    axes_style: SpatialAxes = field(default_factory=SpatialAxes, init=False)
    """
    Stored SpatialAxes Style for axes properties.
    """
    axes_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional keyword arguments for axes creation.
    """

    def __post_init__(
        self,
        fig_kwargs: Mapping[str, Any],
        legend_kwargs: Mapping[str, Any],
        axes_kwargs: Mapping[str, Any],
    ) -> None:
        self.fig_style = SpatialFigure.from_inputs(**fig_kwargs)
        self.legend_style = LegendStyle.from_inputs(**legend_kwargs)
        self.axes_style = SpatialAxes.from_inputs(**axes_kwargs)

    @property
    def viewport_size(self) -> tuple[float, float]:
        """Compute the viewport size in pixels based on figure size and DPI.

        Returns:
            Tuple of (height, width) in pixels.
        """
        w, h = self.fig_style.figsize
        dpi = self.fig_style.dpi
        #
        return (h * dpi, w * dpi)

    def update_styles(
        self,
        fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **axes_kwargs,
    ) -> None:
        """Update styles based on provided keyword arguments."""
        if fig_kwargs:
            self.fig_style = SpatialFigure.from_style(self.fig_style, **fig_kwargs)
        if legend_kwargs:
            self.legend_style = LegendStyle.from_style(self.legend_style, **legend_kwargs)
        if axes_kwargs:
            self.axes_style = SpatialAxes.from_style(self.axes_style, **axes_kwargs)

    def toggle_axes_visibility(self) -> None:
        """Toggle axes visibility based on the style setting."""
        if self.axes_style.axes_visible:
            self.ax.axis("on")
        else:
            self.ax.axis("off")

    def create_axes(self) -> None:
        """Create Matplotlib Axes for plotting, applying style settings."""
        if self.ax is not None:
            if self.figure is None:
                self.figure = self.ax.figure
                self.fig_style = SpatialFigure.from_figure(self.figure)
            return
        #
        if self.figure is None:
            self.figure = self.fig_style.create_figure()
        #
        self.ax = self.figure.add_subplot(111)

    def reset_axes(self, ax: Axes | None = None) -> None:
        """Create a New Matplotlib Axes with the specified style Style."""
        self.figure = None
        self.ax = ax

    def _get_label_color(self) -> ColorType:
        """Determine the label color based on figure facecolor."""
        if self.axes_style.label_color is not None:
            return self.axes_style.label_color
        #
        facecolor = self.fig_style.facecolor
        return "white" if facecolor in ["black", "#000000", (0.0, 0.0, 0.0)] else "black"

    def handle_fontsizes(
        self, xmax_tick: int | None = None, ymax_tick: int | None = None
    ) -> None:
        """Set font sizes for all elements on the current axes."""
        self.create_axes()
        label_color = self._get_label_color()
        self.axes_style.fontsize_style.handle_fontsizes(
            self.ax, color=label_color, xmax_tick=xmax_tick, ymax_tick=ymax_tick
        )

    def set_axes_extent(self) -> None:
        """Set the extent of the current axes."""
        self.create_axes()
        extent = self.axes_style.bounds_to_extent(
            self.context.bbox.xmin,
            self.context.bbox.xmax,
            self.context.bbox.ymin,
            self.context.bbox.ymax,
        )
        self.ax.set_xlim(extent[0], extent[1])
        self.ax.set_ylim(extent[2], extent[3])
