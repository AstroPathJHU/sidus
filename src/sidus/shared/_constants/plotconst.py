"""plotting constants for defaults and things"""

from dataclasses import dataclass


@dataclass
class PlotOptions:
    """
    dataclass for the metric plot option defaults
    """

    OVERLAY = {"width": 800, "height": 600}

    BASE_OPTIONS = {"framewise": True}

    HISTOGRAM = BASE_OPTIONS.copy()
    HISTOGRAM.update({"alpha": 0.45})
    VIOLIN = BASE_OPTIONS.copy()
    VIOLIN.update({"violin_fill_alpha": 0.75, "inner": None})
    BAR = BASE_OPTIONS.copy()
    BAR.update({"alpha": 0.75})
    #
    COLORBAR = {"colorbar": True, "colorbar_opts": {"width": 15}}
    CATEGORICAL_LEGEND = {
        "legend_opts": {
            "label_text_font_size": "11px",
            "label_standoff": 3,
            "spacing": 1,
            "margin": 1,
            "nrows": 2,
            "padding": 0,
        }
    }
    #
    SCATTER = BASE_OPTIONS.copy()
    SCATTER.update(COLORBAR.copy())
    SCATTER.update(CATEGORICAL_LEGEND.copy())
    SCATTER.update({"width": 400, "height": 400})
    #
    CATEGORY = SCATTER.copy()
    CONTINOUS = SCATTER.copy()
    #
    HEATMAP = {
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
    HEATMAP_DENDROGRAM = HEATMAP.copy()
    HEATMAP_DENDROGRAM.update(
        {
            "xaxis": None,
            "border": 0,
        }
    )
    #
    DENDROGRAM = {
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
