"""Base Style classes for spatial plotting."""

import warnings
from collections.abc import Mapping
from dataclasses import InitVar, asdict, dataclass, field, fields
from types import MappingProxyType
from typing import Any, ClassVar, Self

import matplotlib.pyplot as plt
from cycler import Cycler, cycler
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import ColorType

from sidus.logging.warnings import sidus_warning
from sidus.shared._constants.plotconst import SpatialPlotDefaults
from sidus.tools._query._expr import Expr
from sidus.tools._query._query import Query
from sidus.tools.elements._elements import BaseElement, SpatialContext
from sidus.utils._spatial import BBox
from sidus.utils._utils import _parse_dataclass_fields


@dataclass(repr=False)
class SpatialStyleBase:
    """Base Style for spatial plotting.

    .. seealso::

        :class:`~.FontSizeStyle`
            - For styling font sizes of plot elements.
        :class:`~.SpatialFigure`
            - For styling figure properties like size and resolution.
        :class:`~.SpatialAxes`
            - For styling axes properties like visibility and color cycle.
        :class:`~.ImageStyle`
            - For styling image display properties in spatial plots.
        :class:`~.LabelsStyle`
            - For styling label image display properties in spatial plots.
        :class:`~.ShapeStyle` and :class:`~.GeomStyle`
            - For styling shape display properties in spatial plots.
        :class:`~.DatashaderStyle` and :class:`~.DiscreteDatashaderStyle`
            - For styling data shading properties in spatial plots.
    """

    APPLIES_WHEN: ClassVar[str] = ""
    """When a backend style draws an element; empty for a style that always applies."""

    kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Field defaults for the plotting style backend.
    """

    @classmethod
    def from_inputs(cls, **kwargs) -> Self:
        """Factory method to create a Style instance from user inputs.

        This method can be extended to include logic for resolving styles
        based on user-provided inputs, such as default values or style presets.
        """
        fld_kwargs = _parse_dataclass_fields(cls, kwargs)
        init_fields = [fld.name for fld in fields(cls) if not fld.init]
        init_kwargs = {k: v for k, v in fld_kwargs.items() if k not in init_fields}
        return cls(**init_kwargs)

    @classmethod
    def _get_type_kwargs(
        cls, base: BaseElement | Self | None, sub_key: str | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Get the type-specific kwargs from the style's kwargs.

        Args:
            base: The base element or style to get type-specific kwargs from.
            sub_key: The sub-key to use for the type-specific kwargs.

        Returns:
            A dictionary of type-specific kwargs.
        """
        base_dict = asdict(base) if base is not None else {}
        kwargs = dict(base_dict.pop("kwargs", {}))
        general = {k: v for k, v in kwargs.items() if k not in SpatialPlotDefaults.TYPE_KWARGS}
        if sub_key is not None and sub_key in kwargs:
            return base_dict, {**general, **kwargs.get(sub_key, {})}
        return base_dict, general

    @classmethod
    def from_element(
        cls,
        element: BaseElement | None = None,
        style: Self | None = None,
        sub_key: str | None = None,
    ) -> Self:
        """Create a style from an element's config merged over an existing style.

        The element's keys win over the style's.

        Args:
            element: An optional BaseElement instance to derive style properties from.
            style: An optional existing Style instance to merge with.
            sub_key: Name of the element's own per-type mapping. Its keys override the general
                keys of the element and of the style.
        """
        element_dict, element_kwargs = cls._get_type_kwargs(element, sub_key=sub_key)
        style_dict, style_kwargs = cls._get_type_kwargs(style, sub_key=sub_key)
        #
        element_kwargs_in_style = {k: v for k, v in element_dict.items() if k in style_dict}
        #
        merged_kwargs = cls._merge_dicts(
            style_dict, style_kwargs, element_kwargs, element_kwargs_in_style
        )
        return cls.from_inputs(**merged_kwargs)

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
        merged_kwargs = {**cls._merge_dicts(style_dict, style_kwargs), **kwargs}
        fld_kwargs = _parse_dataclass_fields(cls, merged_kwargs)
        return cls(**fld_kwargs)

    def style_update_kwargs(self) -> dict[str, Any]:
        """Return constructor kwargs that preserve resolved style state."""
        return {fld.name: getattr(self, fld.name) for fld in fields(self) if fld.init}

    @staticmethod
    def _merge_dicts(*dicts: Mapping[str, Any]) -> dict[str, Any]:
        """Merge multiple dictionaries, giving precedence to later ones.

        A ``None`` is skipped only when its key is already set, so it never overrides a value.
        """
        out = {}
        #
        for config in dicts:
            if not config:
                continue
            for key, value in config.items():
                if key in out and value is None:
                    continue
                if key in ("where", "column", "query") and (
                    (isinstance(value, Query | list | tuple) and not value)
                    or (isinstance(value, Expr) and value is None)
                ):
                    continue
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
            if v is not None and not (isinstance(v, Mapping) and not v)
        }
        #
        for idx, (fld, value) in enumerate(valid_flds.items()):
            if idx:
                p.text(", ")
            p.text(f"{fld}={value!r}")
        p.text(")")

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting.

        This method can be extended in specific Style subclasses to include logic for
        converting style attributes into the appropriate format for the plotting backend.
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
        getter = getattr(ax, f"get_{element}", None)
        if setter is None or getter is None:
            return
        #
        setter(getter(), fontsize=fontsize)
        if color is not None:
            setter(getter(), color=color)

    def _handle_tick_fontsize(
        self,
        ax: Axes,
        tick_id: str,
        color: ColorType | None = None,
    ) -> None:
        """Handle setting font size for tick labels."""
        element = f"{tick_id}ticks"
        #
        fontsize_key = self._used_for.get(element)
        fontsize = getattr(self, fontsize_key) if fontsize_key else None

        if fontsize is not None:
            ax.tick_params(axis=tick_id, labelsize=fontsize)
        if color is not None:
            ax.tick_params(axis=tick_id, labelcolor=color, color=color)

    def handle_fontsizes(self, ax: Axes, color: ColorType | None = None) -> None:
        """Set font sizes for all elements on the given axes."""
        for element in self._used_for:
            if element in ["xticks", "yticks"]:
                tick_id = element[0]
                self._handle_tick_fontsize(ax, tick_id, color=color)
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
    """Style of the figure a :class:`~.SpatialPlot` creates, set through ``fig_kwargs``.

    A key the style does not declare goes to :func:`~matplotlib.pyplot.figure`. With ``ax``
    given, the plot draws into that axes' figure, and a figure key raises.
    """

    figsize: tuple[float, float] = (3, 3)
    """
    Size of the figure in inches, as ``(width, height)``.

    The default is 3 by 3 inches. With ``dpi`` it sets the pixel count a multiscale raster's
    scale is chosen for when the raster's ``scale`` is ``None``.
    """
    dpi: int = 200
    """
    Resolution of the figure in dots per inch.

    The default is 200. With ``figsize`` it sets the pixel count a multiscale raster's scale
    is chosen for when the raster's ``scale`` is ``None``.
    """
    facecolor: ColorType | None = "black"
    """
    Background color of the figure, any matplotlib color.

    Black, given as ``"black"``, ``"#000000"``, or ``(0, 0, 0)``, turns the default
    ``label_color`` white, and any other color turns it black. ``None`` uses matplotlib's
    ``figure.facecolor`` setting.
    """
    layout: str = "constrained"
    """
    Layout engine that places the axes in the figure, a matplotlib name.

    The names are ``"constrained"``, ``"compressed"``, ``"tight"``, and ``"none"``, which
    places the axes without an engine. The default ``"constrained"`` fits the axes, title,
    and colorbars inside the figure.
    """

    @property
    def viewport_size(self) -> tuple[float, float]:
        """Viewport size in pixels as ``(height, width)``."""
        w, h = self.figsize
        return (h * self.dpi, w * self.dpi)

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
    """Style of the axes a :class:`~.SpatialPlot` draws on, set through bare keywords.

    A key the style does not declare, such as ``aspect`` or ``title``, goes to
    :meth:`~matplotlib.axes.Axes.set`.
    """

    axes_visible: bool = False
    """
    Whether the ticks, tick labels, axis labels, and spines are drawn.

    The axes are hidden by default. Hidden axes still draw the title, and paint a face only
    when ``facecolor`` is set.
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
    Color cycle stored on the axes style, a :class:`~cycler.Cycler`; no layer reads it.
    """
    label_color: ColorType | None = None
    """
    Color of the title, axis labels, tick marks, and tick labels, any matplotlib color.

    ``None`` picks white on a black figure ``facecolor`` and black on any other.
    """
    fontsize: InitVar[int | None] = SpatialPlotDefaults.FONTSIZE
    """
    Base font size in points, from which the title, axis label, and tick label sizes derive.

    The title is drawn at 0.9 times it, and the axis labels and tick labels at 0.7 times.
    The default is 6 points. ``None`` keeps matplotlib's sizes.
    """
    fontsize_style: FontSizeStyle = field(default_factory=FontSizeStyle, init=False)
    """
    Stored FontSizeStyle for managing font sizes of plot elements.
    """
    origin: str = "upper"
    """
    Direction of the y axis, ``"upper"`` or ``"lower"``, for every layer.

    ``"upper"`` puts the smallest y at the top, as an image is displayed, and ``"lower"``
    puts it at the bottom. Any other value raises a ValueError when the plot is shown.
    """
    facecolor: ColorType | None = None
    """
    Color painted behind the layers in the plotting area, whether or not the axes are visible.
    ``None`` keeps the axes' own face color on visible axes and paints no face on hidden axes.
    """

    def __post_init__(self, fontsize: int | None) -> None:
        self.fontsize_style = FontSizeStyle(fontsize=fontsize)

    def style_update_kwargs(self) -> dict[str, Any]:
        """Return constructor kwargs preserving resolved font size state."""
        kwargs = super().style_update_kwargs()
        kwargs["fontsize"] = self.fontsize_style.fontsize
        return kwargs

    def bounds_to_extent(self, bbox: BBox) -> list[float]:
        """Convert bounding box to an extent for the current origin.

        Follows matplotlib ``imshow`` semantics: with ``origin="upper"`` row 0
        of a raster is drawn at the top of the extent, so a raster whose row 0
        sits at ``ymin`` (images and datashader aggregations) needs ``ymin`` in
        the top slot and the y axis runs downward. With ``origin="lower"`` row 0
        is drawn at the bottom and the y axis runs upward. The same extent is
        used for ``ax.set_ylim`` so rasters and vector geometries agree.

        Args:
            bbox: The bounding box to convert to an extent.

        Returns:
            A list of ``[left, right, bottom, top]`` suitable for imshow extent
            and axis limits.
        """
        if self.origin == "upper":
            return [bbox.xmin, bbox.xmax, bbox.ymax, bbox.ymin]
        if self.origin == "lower":
            return [bbox.xmin, bbox.xmax, bbox.ymin, bbox.ymax]
        origin_error_msg = f"Invalid origin '{self.origin}'. Must be 'upper' or 'lower'."
        raise ValueError(origin_error_msg)


@dataclass(repr=False)
class LegendStyle(SpatialStyleBase):
    """Style of the shapes legend, set through ``legend_kwargs``.

    Every shapes layer receives these keys. The keys the legend styles do not declare reach
    the legend or colorbar geopandas draws.
    """

    legend: bool = False
    """
    Whether each shapes layer the geopandas backend draws shows a legend of its color column.

    By default no legend is drawn. A continuous column shows a colorbar. Images, label
    images, points, and shapes drawn by datashader show no legend. A ``legend`` key in
    ``shapes_kwargs`` overrides it.
    """

    def to_kwargs(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for plotting.

        This method can be extended in specific Style subclasses to include
        logic for converting style attributes into the appropriate format for
        the plotting backend.
        """
        return {"legend": self.legend, "legend_kwargs": self.kwargs}

    def to_legend_kwds(self) -> dict[str, Any]:
        """Convert to a dictionary of keyword arguments for legend display.

        This method can be extended in specific Style subclasses to include
        logic for converting style attributes into the appropriate format for
        the plotting backend.
        """
        kwargs = {k: v for k, v in asdict(self).items() if k not in ["kwargs", "legend"]}
        return {**kwargs, **self.kwargs}


@dataclass
class PlotContext:
    """Context for spatial plotting, coordinate system and bounding box."""

    context: SpatialContext = field(default_factory=SpatialContext)
    """
    Spatial context for elements selected.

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

    def _get_label_color(self) -> ColorType:
        """Determine the label color based on figure facecolor."""
        if self.axes_style.label_color is not None:
            return self.axes_style.label_color
        #
        facecolor = self.fig_style.facecolor
        return "white" if facecolor in ["black", "#000000", (0.0, 0.0, 0.0)] else "black"

    def handle_fontsizes(self) -> None:
        """Set font sizes for all elements on the current axes."""
        self.create_axes()
        label_color = self._get_label_color()
        self.axes_style.fontsize_style.handle_fontsizes(self.ax, color=label_color)

    def toggle_axes_visibility(self) -> None:
        """Show or hide the ticks, tick labels, spines, and axis labels, and paint a set face.

        Hidden axes still draw the title, and draw their face only when a facecolor is set.
        """
        visible = self.axes_style.axes_visible
        facecolor = self.axes_style.facecolor
        self.ax.axis("on")
        for artist in (self.ax.xaxis, self.ax.yaxis, *self.ax.spines.values()):
            artist.set_visible(visible)
        #
        self.ax.patch.set_visible(visible or facecolor is not None)
        if facecolor is not None:
            self.ax.set_facecolor(facecolor)

    def create_axes(self) -> None:
        """Create Matplotlib `Axes` for plotting, applying style settings."""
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

    def set_axes_extent(self) -> None:
        """Set the extent of the current axes."""
        self.create_axes()
        extent = self.axes_style.bounds_to_extent(self.context.bounds)
        self.ax.set_xlim(extent[0], extent[1])
        self.ax.set_ylim(extent[2], extent[3])

    def set_axes(self, ax: Axes | None = None) -> None:
        """Sets the Matplotlib `Axes` if provided as `ax` or `None` otherwise.

        If an `Axes` is provided, it will be used for plotting, nothing is cleared the axes is
        taken to be one that should be added to and managed externally. The figure is picked
        up in :meth:`~.create_axes` which reads the figure from the axes if set.

        If not provided, it sets `Axes` to `None` so that the :meth:`~.create_axes` method
        can create a new `figure` and axes for plotting.
        """
        self.figure = None
        self.ax = ax

    def viewport_differs(self, ax: Axes | None, fig_kwargs: Mapping[str, Any]) -> bool:
        """Whether an external axes' figure implies a different viewport size."""
        if "figsize" in fig_kwargs or "dpi" in fig_kwargs:
            return True
        if ax is None:
            return False
        test = SpatialFigure.from_figure(ax.figure).viewport_size
        return test != self.fig_style.viewport_size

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
