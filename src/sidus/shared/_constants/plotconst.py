"""plotting constants for defaults and things."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import panel as pn


@dataclass(frozen=True)
class SpatialPlotDefaults:
    """options for showing shapes."""

    FONTSIZE: ClassVar[int] = 6
    CELLS_AS_POINTS_THRESHOLD: ClassVar[int] = 5_000
    DATASHADER_THRESHOLD: ClassVar[int] = 5_000
    MIN_EXTENT_PIXELS: ClassVar[int] = 2
    DEGENERATE_EXTENT_EXPANDER: ClassVar[float] = 0.05


@dataclass(frozen=True)
class PlotOptions:
    """dataclass for the metric plot option defaults."""

    OVERLAY: ClassVar[dict[str, int]] = {"width": 800, "height": 600}

    BASE: ClassVar[dict[str, bool]] = {"framewise": True}

    #
    COLORBAR: ClassVar[dict[str, bool | dict[str, int]]] = {
        "colorbar": True,
        "colorbar_opts": {"width": 15},
    }
    CATEGORICAL_LEGEND: ClassVar[dict[str, dict[str, str | int]]] = {
        "legend_opts": {
            "label_text_font_size": "11px",
            "label_standoff": 3,
            "spacing": 1,
            "margin": 1,
            "padding": 0,
        }
    }
    #
    BASE_METRICS_OPTIONS: ClassVar[dict[str, bool | dict[str, int]]] = BASE.copy()
    BASE_METRICS_OPTIONS.update(CATEGORICAL_LEGEND.copy())
    HISTOGRAM: ClassVar[dict[str, bool | dict[str, int]]] = BASE_METRICS_OPTIONS.copy()
    HISTOGRAM.update({"alpha": 0.45})
    VIOLIN: ClassVar[dict[str, bool | dict[str, int]]] = BASE_METRICS_OPTIONS.copy()
    VIOLIN.update({"violin_fill_alpha": 0.75, "inner": None})
    BAR: ClassVar[dict[str, bool | dict[str, int]]] = BASE_METRICS_OPTIONS.copy()
    BAR.update({"alpha": 0.75})
    # scatter options (also previously used width and height of 400).
    SCATTER: ClassVar[dict[str, bool | dict[str, int]]] = BASE.copy()
    SCATTER.update(COLORBAR.copy())
    SCATTER.update(CATEGORICAL_LEGEND.copy())
    SCATTER.update({"legend_offset": (10, 100), "legend_position": "right"})
    #
    DYNAMIC_SCATTER: ClassVar[dict[str, bool | dict[str, int]]] = BASE.copy()
    #
    RATIO: ClassVar[dict[str, bool | dict[str, int]]] = BASE.copy()
    RATIO.update(CATEGORICAL_LEGEND.copy())
    RATIO.update({"size": 10, "line_width": 2, "xrotation": 45, "legend_position": "top_left"})
    #
    CATEGORY: ClassVar[dict[str, bool | dict[str, int]]] = SCATTER.copy()
    CONTINOUS: ClassVar[dict[str, bool | dict[str, int]]] = SCATTER.copy()
    #
    HEATMAP: ClassVar[dict[str, bool | dict[str, int]]] = {
        "framewise": True,
        "xaxis": "bare",
        "height": 400,
        "width": 800,
        "cmap": "Viridis",
        "margin": 0,
        "labelled": [],
    }
    HEATMAP.update(COLORBAR.copy())
    #
    HEATMAP_DENDROGRAM: ClassVar[dict[str, bool | dict[str, int]]] = HEATMAP.copy()
    HEATMAP_DENDROGRAM.update({"xaxis": None, "border": 0})
    #
    DENDROGRAM: ClassVar[dict[str, bool | dict[str, int]]] = {
        "xlabel": "",
        "ylabel": "",
        "xaxis": None,
        "yaxis": None,
        "show_frame": False,
        "default_tools": [],
        "toolbar": None,
        "margin": 0,
        "shared_axes": False,
        "line_width": 2,
        "line_alpha": 0.6,
        "line_color": "black",
        "border": 0,
    }
    #
    # line_cap: round or square work best, butt is too sharp
    # line_join does not seem to have effect
    # line_dash as "solid" seems to improve visibility of overlaid labels
    #
    CATEGORY_SEGMENTS: ClassVar[dict[str, bool | dict[str, int]]] = {
        "show_legend": False,
        "line_dash": "solid",
        "line_width": 20,
    }
    CATEGORY_LABELS: ClassVar[dict[str, str | int]] = {
        "text_font_size": "10pt",
        "text_color": "black",
    }
    BAR_AGGERGATE_OPTIONS: ClassVar[dict[str, np.ufunc]] = {
        "mean": np.mean,
        "median": np.median,
        "sum": np.sum,
    }
    #
    SAMPLING_N_ROWS = 100000
    DATASHADER_THRESHOLD = 10000
    HEATMAP_OBS_MAX = 10000
    HEATMAP_VAR_MAX = 1000


@dataclass(frozen=True)
class PlotWidgets:
    """define the widgets for the plotting."""

    SELECTOR: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.Select,
        "align": "center",
        "sizing_mode": "stretch_width",
    }
    AUTOCOMPLETE: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.AutocompleteInput,
        "align": "center",
        "case_sensitive": False,
        "sizing_mode": "stretch_width",
    }

    MULTI_SELECT: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.MultiSelect,
        "size": 2,
        "min_width": 10,
        "max_width": 200,
        "width": 125,
        "align": "center",
    }
    INT_INPUT: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.IntInput,
        "width": 125,
        "align": "center",
    }
    CHECKBOX: ClassVar[dict[str, str | int]] = {"type": pn.widgets.Checkbox}
    FLOAT_INPUT: ClassVar[dict[str, str | int]] = {"type": pn.widgets.FloatInput, "width": 125}
    MULTI_CHOICE_PARAMS: ClassVar[dict[str, str | int]] = {
        "label": "Column",
        "option_limit": 5,
        "search_option_limit": 5,
        "placeholder": "Select...",
        "max_width": 300,
        "max_height": 100,
        "sizing_mode": "stretch_width",
        "align": "center",
    }
    DEBUG_STYLES: ClassVar[dict[str, str]] = {
        "background": "#332E2E",
        "padding": "20px",
        "border": "1px solid black",
        "box-shadow": "5px 5px 5px #bcbcbc",
    }


@dataclass(frozen=True)
class MetricWidgets:
    """define the widgets for the metric plotting."""

    TOP: ClassVar[dict[str, str | int]] = {
        "table_name": PlotWidgets.SELECTOR,
        "basis": {
            "type": pn.widgets.RadioButtonGroup,
            "align": "center",
            "color": "primary",
            "height": 30,
        },
    }
    #
    BOTTOM_LEFT: ClassVar[dict[str, str | int]] = {
        "var_column": PlotWidgets.SELECTOR,
        "colorby": PlotWidgets.SELECTOR,
        "colorby_groups": PlotWidgets.MULTI_SELECT,
    }
    #
    BOTTOM_RIGHT: ClassVar[dict[str, str | int]] = {
        "layer": PlotWidgets.SELECTOR,
        "groupby": PlotWidgets.SELECTOR,
        "groupby_groups": PlotWidgets.MULTI_SELECT,
    }
    BOTTOM_RIGHT_HISTOGRAM: ClassVar[dict[str, str | int]] = {
        "layer": PlotWidgets.SELECTOR,
        "kde": {
            "type": pn.widgets.Checkbox,
        },
        "step_size": {
            "type": pn.widgets.FloatInput,
            "width": 125,
        },
    }


@dataclass(frozen=True)
class RatioWidgets:
    """define the widgets for the ratio plotting."""

    ANY: ClassVar[str] = "any"
    HELD: ClassVar[str] = "+"
    NOT_HELD: ClassVar[str] = "\N{MINUS SIGN}"
    STATE: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.RadioButtonGroup,
        "options": [ANY, HELD, NOT_HELD],
        "color": "primary",
        "variant": "outline",
        "width": 110,
        "height": 28,
        "margin": (2, 5),
    }
    """A phenotype's toggle: ignored, held, or not held by the cells counted."""
    STATE_NAME: ClassVar[dict[str, str | int]] = {"width": 100, "margin": (6, 5, 0, 5)}
    COMPARTMENT: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.Select,
        "sizing_mode": "stretch_width",
    }
    BUFFER: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.FloatInput,
        "step": 10,
        "sizing_mode": "stretch_width",
    }
    AREA: ClassVar[dict[str, str | int]] = {"type": pn.widgets.Checkbox}
    SYNC: ClassVar[dict[str, str | int]] = {"type": pn.widgets.Checkbox}
    INTERVALS: ClassVar[dict[str, str | int]] = {"type": pn.widgets.Checkbox}
    SHOW_AS: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.RadioButtonGroup,
        "align": "center",
        "color": "primary",
        "height": 30,
    }
    """Whether a share of the denominator's cells shows as a percent or as odds."""
    SHOW_AS_NOTE: ClassVar[dict[str, str | int]] = {
        "margin": (0, 10),
        "styles": {"color": "#666666"},
    }
    ENDPOINT: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.Select,
        "sizing_mode": "stretch_width",
    }
    #
    SCALE: ClassVar[dict[str, str | int]] = {
        "scale": {
            "type": pn.widgets.RadioButtonGroup,
            "align": "center",
            "color": "primary",
            "height": 30,
        },
    }
    COUNT_SETTINGS: ClassVar[dict[str, str | int]] = {
        "min_denominator": PlotWidgets.INT_INPUT,
        "pseudocount": PlotWidgets.FLOAT_INPUT,
    }


@dataclass(frozen=True)
class ScatterWidgets:
    """define the widgets for the scatter plotting."""

    TOP_LEFT: ClassVar[dict[str, str | int]] = {
        "table_name": PlotWidgets.SELECTOR,
        "layer": PlotWidgets.SELECTOR,
        "x_dimension": PlotWidgets.SELECTOR,
    }
    #
    TOP_RIGHT: ClassVar[dict[str, str | int]] = {
        "basis": PlotWidgets.SELECTOR,
        "var_column": PlotWidgets.SELECTOR,
        "y_dimension": PlotWidgets.SELECTOR,
    }
    #
    BOTTOM_LEFT: ClassVar[dict[str, str | int]] = {
        "colorby": PlotWidgets.SELECTOR,
        "uselog": {
            "type": pn.widgets.Checkbox,
        },
    }
    #
    BOTTOM_RIGHT: ClassVar[dict[str, str | int]] = {
        "colorby_groups": PlotWidgets.MULTI_SELECT,
    }


@dataclass(frozen=True)
class HeatmapWidgets:
    """define the widgets for the heatmap plotting."""

    TOP_LEFT: ClassVar[dict[str, str | int]] = {
        "table_name": PlotWidgets.SELECTOR,
        "layer": PlotWidgets.SELECTOR,
        "groupby": PlotWidgets.SELECTOR,
    }
    #
    TOP_RIGHT: ClassVar[dict[str, str | int]] = {
        "var_column": PlotWidgets.SELECTOR,
        "var_names": PlotWidgets.SELECTOR,
    }
    #
    BOTTOM_LEFT: ClassVar[dict[str, str | int]] = {
        "rank_obs_by": PlotWidgets.SELECTOR,
        "rank_var_by": PlotWidgets.SELECTOR,
        "rank_key": PlotWidgets.SELECTOR,
    }
    #
    BOTTOM_RIGHT: ClassVar[dict[str, str | int]] = {
        "n_obs": {"type": pn.widgets.IntSlider},
        "n_var": {"type": pn.widgets.IntSlider},
        "uselog": {"type": pn.widgets.Checkbox},
        "invert_axes": {"type": pn.widgets.Checkbox},
    }


@dataclass(frozen=True)
class PCAHeatmapWidgets:
    """define the widgets for the PCA heatmap plotting."""

    TOP_LEFT: ClassVar[dict[str, str | int]] = {
        "table_name": PlotWidgets.SELECTOR,
        "dimension": PlotWidgets.INT_INPUT,
    }
    #
    TOP_RIGHT: ClassVar[dict[str, str | int]] = {
        "layer": PlotWidgets.SELECTOR,
        "uselog": {"type": pn.widgets.Checkbox},
    }
    #
    BOTTOM_LEFT: ClassVar[dict[str, str | int]] = {"n_obs": PlotWidgets.INT_INPUT}
    #
    BOTTOM_RIGHT: ClassVar[dict[str, str | int]] = {"n_var": PlotWidgets.INT_INPUT}


@dataclass(frozen=True)
class SavePlotTemplates:
    """define the templates for the save_plot function."""

    PAGE_TEMPLATE: ClassVar[str] = """\
    {% block preamble %}
    <style>
    html, body {
        box-sizing: border-box;
        width: max-content;
        height: max-content;
        margin: 0;
        border: 0;
        padding: 0;
        overflow: hidden;
        background: white;
    }
    </style>
    {% endblock %}
    """
    # The page shrinks to its content, so a plot wider or taller than the browser window
    # is laid out and captured whole, over a white page.
