"""
Base Style classes for spatial plotting.
"""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field, asdict
from types import MappingProxyType
from typing import Any, Literal, Self
import warnings

from cycler import cycler, Cycler
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.typing import ColorType

from sidus.logging.warnings import WARN, sidus_warning
from sidus.tools.elements._elements import (
    SpatialContext,
    BaseElement,
    TargetConfig,
    _parse_dataclass_fields,
)
from sidus.tools._utils import _get_std_title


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
    def from_inputs(cls, data: Any | None = None, **kwargs) -> Self:
        """
        Factory method to create a Style instance from user inputs.

        This method can be extended to include logic for resolving styles
        based on user-provided inputs, such as default values or style presets.
        """
        fld_kwargs = _parse_dataclass_fields(cls, kwargs)
        data, fld_kwargs = cls._resolve_datakey(data, fld_kwargs)
        return cls(data=data, **fld_kwargs)

    @classmethod
    def from_element(
        cls,
        data: Any | None = None,
        element: BaseElement | None = None,
        style: Self | None = None,
        sub_key: str | None = None,
    ) -> Self:
        """
        Factory method to create a Style from an element and user inputs.

        This method can be used to create a style instance that incorporates
        properties from a data element (e.g. an image or shape element) along
        with additional user-provided styling options.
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
        element_kwargs_in_style = {
            k: v for k, v in element_dict.items() if k in style_dict
        }
        #
        merged_kwargs = cls._merge_dicts(
            style_dict, style_kwargs, element_kwargs, element_kwargs_in_style
        )
        fld_kwargs = _parse_dataclass_fields(cls, merged_kwargs)
        data, fld_kwargs = cls._resolve_datakey(data, fld_kwargs)
        #
        return cls(data=data, **fld_kwargs)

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
                if (
                    key in out
                    and key == "column"
                    and isinstance(value, Mapping)
                    and next(iter(value)) == "index"
                ):
                    continue
                if value:
                    out[key] = value
        return out

    def to_kwargs(self) -> dict[str, Any]:
        """
        Convert to a dictionary of keyword arguments for plotting.

        This method can be extended in specific Style subclasses to include
        logic for converting style attributes into the appropriate format for
        the plotting backend.
        """
        return self.kwargs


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
        xmax_tick: int | None = None,
        ymax_tick: int | None = None,
    ):
        """
        Set font sizes for all elements on the given axes.
        """
        for element in self._used_for:
            if element in ["xticks", "yticks"]:
                tick_id = element[0]
                max_tick = xmax_tick if tick_id == "x" else ymax_tick
                self._handle_tick_fontsize(
                    ax, tick_id, color=color, max_tick=max_tick
                )
            else:
                self._set_fontsize(ax, element, color=color)

    def add_arial(self):
        """
        add arial font to sys fonts
        """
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
                warnings.warn(
                    "No arial font found in system fonts", stacklevel=2
                )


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
class LegendStyle(SpatialStyleBase):
    """
    Style for legends in spatial plots.
    """

    legend: bool = False
    """
    Whether to display a legend.
    """

    def to_kwargs(self) -> dict[str, Any]:
        """
        Convert to a dictionary of keyword arguments for plotting.

        This method can be extended in specific Style subclasses to include
        logic for converting style attributes into the appropriate format for
        the plotting backend.
        """
        return {"legend": self.legend, "legend_kwargs": self.kwargs}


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
    fig_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional keyword arguments for figure creation.
    """
    axes_style: SpatialAxes = field(default_factory=SpatialAxes, init=False)
    """
    Stored SpatialAxes Style for axes properties.
    """
    axes_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
    """
    Additional keyword arguments for axes creation.
    """
    legend_style: LegendStyle = field(default_factory=LegendStyle, init=False)
    """
    Stored LegendStyle for legend properties.
    """
    legend_kwargs: InitVar[Mapping[str, Any]] = MappingProxyType({})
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
    axes_visible: InitVar[bool | None] = None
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
        legend_kwargs: Mapping[str, Any] = MappingProxyType({}),
        axes_visible: bool | None = None,
        fontsize: int | None = 6,
    ):
        self.imshow_kwargs = dict(self.imshow_kwargs)
        self.shapes_kwargs = dict(self.shapes_kwargs)
        self.points_kwargs = dict(self.points_kwargs)
        #
        self.legend_style = LegendStyle.from_inputs(**legend_kwargs)
        self.fig_style = SpatialFigure.from_inputs(**fig_kwargs)
        self.axes_style = SpatialAxes.from_inputs(
            axes_visible=axes_visible, **axes_kwargs
        )
        self.fontsize_style = FontSizeStyle(fontsize=fontsize)

    def _toggle_axes_visibility(self):
        """
        Toggle axes visibility based on the style setting.
        """
        if self.axes_style.axes_visible:
            self.ax.axis("on")
        else:
            self.ax.axis("off")

    def create_axes(self) -> None:
        """
        Create Matplotlib Axes for plotting, applying style settings.
        """
        if self.ax is not None:
            self._toggle_axes_visibility()
            if self.figure is None:
                self.figure = self.ax.figure
            return
        #
        if self.figure is None:
            self.figure = self.fig_style.create_figure()
        #
        self.ax = self.figure.add_subplot(111)
        self._toggle_axes_visibility()

    def get_axes(self) -> tuple[Figure, Axes]:
        """
        Create a Matplotlib Axes with the specified style Style.
        """
        self.create_axes()
        #
        return self.figure, self.ax

    def handle_fontsizes(
        self, xmax_tick: int | None = None, ymax_tick: int | None = None
    ):
        """
        Set font sizes for all elements on the current axes based on the
        FontSizeStyle.
        """
        self.create_axes()
        #
        facecolor = self.fig_style.facecolor
        color = "white" if facecolor in ["black", "#000000"] else "black"
        #
        self.fontsize_style.handle_fontsizes(
            self.ax, color=color, xmax_tick=xmax_tick, ymax_tick=ymax_tick
        )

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
class ShapeStyle(SpatialStyleBase):
    """
    Style for shape display in spatial plots.
    """

    backend: Literal["geopandas", "datashader", "auto"] = "auto"
    """
    Backend to use for plotting shapes.

    Options include 'geopandas', 'datashader', and 'auto'.
    """
    as_datashader: InitVar[bool] = False
    """
    Deprecated use `backend` instead.
    """
    as_geopandas: InitVar[bool] = False
    """
    Deprecated use `backend` instead.
    """
    categorical: bool | None = None
    """
    Whether to treat shape elements as categorical for coloring.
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
    column: str | None = None
    """
    Optional column name to use for coloring shape elements.
    """
    groups: dict[str, TargetConfig] = field(default_factory=dict)
    """
    Optional dictionary of group filters to apply to the shape data.

    Keys are column names and values are TargetConfig instances defining
    the filter values.
    """
    color: ColorType | None = None
    """
    Color for shape elements. Used when 'column' is not provided.
    """

    def __post_init__(
        self, as_datashader: bool = False, as_geopandas: bool = False
    ):
        #
        for name, val in [
            ("datashader", as_datashader),
            ("geopandas", as_geopandas),
        ]:
            if val:
                with sidus_warning():
                    warnings.warn(
                        WARN.DEPRECATION % (f"as_{name}", "backend"),
                        DeprecationWarning,
                        stacklevel=2,
                    )
                self.backend = name

    def _get_filter_label(self, filter_dict: dict[str, TargetConfig]) -> str:
        #
        column, column_values = next(iter(filter_dict.items()))
        sub_values = column_values.vals
        #
        if sub_values is None:
            return str(column)
        #
        if isinstance(sub_values, (list, tuple)):
            values_str = ", ".join(map(str, sub_values))
        else:
            values_str = str(sub_values)
        #
        return f"{column}: {values_str}"

    def plot_title(
        self, elements: list[BaseElement], samples: list[str] | None = None
    ) -> str:
        """
        The title for a plot based on the elements being plotted

        Uses the input values to create a descriptive title based on input
        values.
        """
        # if self.PLOT_PARENT == "RATIOHEATMAP":
        #    return
        #
        plot_name = []
        #
        for element in elements:
            #
            column = element.column
            groups = element.groups
            #
            ganno_label = _get_std_title(element.element_id)
            #
            if column and next(iter(column.keys())) is not None:
                column_label = _get_std_title(self._get_filter_label(column))
                ganno_label += f" -\n color by: {column_label}"
            #
            if groups:
                ganno_label += "; filtered on: "
                filter_labels = []
                for group_key, group_val in groups.items():
                    filter_labels.append(
                        self._get_filter_label({group_key: group_val})
                    )
                ganno_label += _get_std_title("; ".join(filter_labels))
            #
            plot_name.append(ganno_label)
        #
        if not plot_name and samples is not None:
            plot_name.append(f"Sample ID: {samples}")
        #
        if plot_name:
            title = "\n".join(plot_name)
        else:
            title = None
        #
        return title

    def to_kwargs(self) -> dict[str, Any]:
        """
        Convert to a dictionary of keyword arguments for plotting.
        """
        # shape_type_keys = ["cells_kwargs", "annos_kwargs", "spots_kwargs"]
        # kwargs = {
        #    k: v for k, v in self.kwargs.items() if k not in shape_type_keys
        # }
        #
        return {
            "categorical": self.categorical,
            "cmap": self.cmap,
            "column": self.column,
            "color": self.color,
            **self.kwargs,
        }
