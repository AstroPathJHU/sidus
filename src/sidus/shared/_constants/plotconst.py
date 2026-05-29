"""plotting constants for defaults and things."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import panel as pn


@dataclass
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
    BASE_METRICS_OPTIONS: ClassVar[dict[str, bool | dict[str, int]]] = (
        BASE.copy()
    )
    BASE_METRICS_OPTIONS.update(CATEGORICAL_LEGEND.copy())
    HISTOGRAM: ClassVar[dict[str, bool | dict[str, int]]] = (
        BASE_METRICS_OPTIONS.copy()
    )
    HISTOGRAM.update({"alpha": 0.45})
    VIOLIN: ClassVar[dict[str, bool | dict[str, int]]] = (
        BASE_METRICS_OPTIONS.copy()
    )
    VIOLIN.update({"violin_fill_alpha": 0.75, "inner": None})
    BAR: ClassVar[dict[str, bool | dict[str, int]]] = (
        BASE_METRICS_OPTIONS.copy()
    )
    BAR.update({"alpha": 0.75})
    # scatter options (also previously used width and height of 400).
    SCATTER: ClassVar[dict[str, bool | dict[str, int]]] = BASE.copy()
    SCATTER.update(COLORBAR.copy())
    SCATTER.update(CATEGORICAL_LEGEND.copy())
    SCATTER.update({"legend_offset": (10, 100), "legend_position": "right"})
    #
    DYNAMIC_SCATTER: ClassVar[dict[str, bool | dict[str, int]]] = BASE.copy()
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
    HEATMAP_DENDROGRAM: ClassVar[dict[str, bool | dict[str, int]]] = (
        HEATMAP.copy()
    )
    HEATMAP_DENDROGRAM.update(
        {
            "xaxis": None,
            "border": 0,
        }
    )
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


@dataclass
class PlotDocs:
    """plot docstrings."""

    BASIS = (
        "The basis for the plot, either 'obs', 'var', or 'var_columns'. Only "
        "one ``basis`` can be provided at a time."
    )
    COLORBY = (
        "A column from ``obs`` to use to color the plot by. The default is "
        "``None``."
    )
    COLUMN = (
        "A column or list of column names to plot. If multiple columns are "
        "provided multiple plots will be rendered."
    )
    DIMENSIONS = (
        "A tuple or list of tuples to plot. If ``basis`` is 'var' the "
        "``dimensions`` should indicate ``var_names`` or, if ``var_column`` "
        "is provided, correspond to categories in the ``var_column``. If "
        "``basis`` is 'var_columns' the ``dimensions`` should indicate the "
        "columns from ``var`` to use. If the ``basis`` is a field from 'obsm',"
        " the ``dimensions`` should be integers corresponding to which "
        "``dimensions`` to use. If a list of tuples is passed, multiple plots "
        "will be rendered."
    )
    DYNAMIC = (
        "Whether or not to return a DynamicMap with buttons for changing "
        "plotted elements or the plot element itself (only valid if a single "
        "plot is to be rendered)."
    )
    GROUPS = (
        "Groups from the ``colorby`` column to plot (only valid if the "
        "``colorby`` column is categorical (defined as having ``dtypes`` "
        " of integer or string or having less than 50 elements). ``groups`` "
        "will be cast to all plots."
    )
    GROUPBY = (
        "A column from ``obs`` to use to group the plot by. The default is "
        "``None``. For histograms, each group is rendered in a separate plot. "
        "For other plots the groups are rendered in the same plot."
    )
    KDE = (
        "When plotting a histogram, whether or not to plot the density or "
        "frequency of observations."
    )
    KIND = (
        "The kind of plot to make, options are 'histogram', 'bar', and "
        "'violin'. More may be added."
    )
    LAYER = (
        "A layer from the :attr:`~anndata.AnnData.layers` attribute of the "
        "``table_name`` to plot. Defaults to use ``X``."
    )
    SDATA = "The ``SpatialData`` instance containing tables to plot."
    TABLE_NAME = (
        "The table or list of tables from the ``sdata`` to plot. If multiple "
        "table names are provided multiple plots will be rendered."
    )
    USELOG = (
        "Plot as log, option added to allow for natural log plus 1 and "
        "changing for log in dynamic mode. Options are ``False``, 'logx', "
        "'logy', 'log', 'log1p', 'log1px', 'log1py'."
    )
    VAR_COLUMN = (
        "A column from the ``var`` table to use for the ``dimensions``, for "
        "example alternative 'gene names'. Similar to ``basis`` only one "
        "``var_column`` can be provided at a time."
    )

    BASIC: ClassVar[dict[str, str]] = {
        "BASIS": BASIS,
        "COLORBY": COLORBY,
        "COLUMN": COLUMN,
        "DIMENSIONS": DIMENSIONS,
        "DYNAMIC": DYNAMIC,
        "GROUPS": GROUPS,
        "GROUPBY": GROUPBY,
        "KDE": KDE,
        "KIND": KIND,
        "LAYER": LAYER,
        "SDATA": SDATA,
        "TABLE_NAME": TABLE_NAME,
        "USELOG": USELOG,
        "VAR_COLUMN": VAR_COLUMN,
    }


@dataclass
class PlotWidgets:
    """define the widgets for the plotting."""

    SELECTOR: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.Select,
        "align": "center",
        "sizing_mode": "scale_both",
    }
    AUTOCOMPLETE: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.AutocompleteInput,
        "align": "center",
        "case_sensitive": False,
        "sizing_mode": "scale_both",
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
    CHECKBOX: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.Checkbox,
    }
    FLOAT_INPUT: ClassVar[dict[str, str | int]] = {
        "type": pn.widgets.FloatInput,
        "width": 125,
    }
    MULTI_CHOICE_PARAMS: ClassVar[dict[str, str | int]] = {
        "name": "Column",
        "option_limit": 5,
        "search_option_limit": 5,
        "placeholder": "Select...",
        "max_width": 300,
        "max_height": 100,
        "sizing_mode": "scale_both",
        "align": "center",
    }
    DEBUG_STYLES: ClassVar[dict[str, str]] = {
        "background": "#332E2E",
        "padding": "20px",
        "border": "1px solid black",
        "box-shadow": "5px 5px 5px #bcbcbc",
    }


@dataclass
class MetricWidgets:
    """define the widgets for the metric plotting."""

    TOP: ClassVar[dict[str, str | int]] = {
        "table_name": PlotWidgets.SELECTOR,
        "basis": {
            "type": pn.widgets.RadioButtonGroup,
            "align": "center",
            "button_type": "primary",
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


@dataclass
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


@dataclass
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
        "n_obs": {
            "type": pn.widgets.IntSlider,
        },
        "n_var": {
            "type": pn.widgets.IntSlider,
        },
        "uselog": {
            "type": pn.widgets.Checkbox,
        },
        "invert_axes": {
            "type": pn.widgets.Checkbox,
        },
    }


@dataclass
class PCAHeatmapWidgets:
    """define the widgets for the PCA heatmap plotting."""

    TOP_LEFT: ClassVar[dict[str, str | int]] = {
        "table_name": PlotWidgets.SELECTOR,
        "dimension": PlotWidgets.INT_INPUT,
    }
    #
    TOP_RIGHT: ClassVar[dict[str, str | int]] = {
        "layer": PlotWidgets.SELECTOR,
        "uselog": {
            "type": pn.widgets.Checkbox,
        },
    }
    #
    BOTTOM_LEFT: ClassVar[dict[str, str | int]] = {
        "n_obs": PlotWidgets.INT_INPUT,
    }
    #
    BOTTOM_RIGHT: ClassVar[dict[str, str | int]] = {
        "n_var": PlotWidgets.INT_INPUT,
    }


@dataclass
class SpatialPlotDefaults:
    """options for showing shapes."""

    FONTSIZE = 6
    CELLS_AS_POINTS_THRESHOLD = 5000
