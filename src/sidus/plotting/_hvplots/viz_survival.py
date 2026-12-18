"""Draw the Kaplan-Meier curves of samples split at a value's median, and its ROC curve."""

from collections.abc import Mapping

import holoviews as hv
import numpy as np
from bokeh.models import HoverTool
from holoviews import opts

from sidus.analysis.survival import EventROC, SurvivalSplit
from sidus.shared._constants import SurvivalCONST

GROUP_COLORS = {SurvivalCONST.LOW: "#257de0", SurvivalCONST.HIGH: "#f47230"}
"""Blue for the low group and orange for the high group, a colorblind-safe pair."""
CUT_COLOR = "#666666"
ROC_COLOR = "#333333"
"""A dark grey for the ROC curve, which is neither group."""
_MARKERS = {1: "diamond", 0: "cross"}
"""Samples whose time ends in the event are diamonds; censored samples are crosses."""
EVENT_SYMBOL = "\N{BLACK DIAMOND}"
"""The symbol that explains the event's marker in an axis title."""
DIAMOND_SCALE = 1.4
"""A diamond's size over a circle's, so the narrower diamond looks as large."""
_SIZE = 10
_SIZES = {1: _SIZE * DIAMOND_SCALE, 0: _SIZE}
_TIME_PADDING = 1.04
"""The time axis runs this far past the last time, so its marker is not clipped."""
_MAX_LISTED = 6
"""Excluded samples listed by name before the rest are counted."""


def _number(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{value:.3g}"


def excluded_words(excluded: Mapping[str, str]) -> str:
    """Return the samples left out of the split with their reasons, a few by name."""
    if not excluded:
        return ""
    named = [f"{sample} ({reason})" for sample, reason in list(excluded.items())[:_MAX_LISTED]]
    more = len(excluded) - len(named)
    return "excluded: " + ", ".join(named) + (f", +{more} more" if more else "")


def _group_elements(
    split: SurvivalSplit, group: str, endpoint: str, time_label: str
) -> list[hv.Element]:
    """Return one group's step curve and its samples' points, none for an empty group."""
    steps = split.curves[split.curves[SurvivalCONST.GROUP] == group]
    if steps.empty:
        return []
    members = split.samples[split.samples[SurvivalCONST.GROUP] == group]
    side = ">" if group == SurvivalCONST.HIGH else "\N{LESS-THAN OR EQUAL TO}"
    color = GROUP_COLORS[group]
    elements = [
        hv.Curve(
            steps,
            kdims=[hv.Dimension(SurvivalCONST.TIME, label=time_label)],
            vdims=[hv.Dimension(SurvivalCONST.SURVIVAL, label=f"{endpoint} probability")],
            label=f"{group}: {side} cut (n = {len(members)})",
        ).opts(interpolation="steps-post", color=color, line_width=2)
    ]
    points = members.rename_axis("sample").reset_index()
    points["sample"] = points["sample"].astype(str)
    for event, marker in _MARKERS.items():
        chosen = points[points[SurvivalCONST.EVENT] == event]
        if not chosen.empty:
            elements.append(
                hv.Scatter(
                    chosen,
                    kdims=[SurvivalCONST.TIME],
                    vdims=[SurvivalCONST.SURVIVAL, "sample", SurvivalCONST.VALUE],
                ).opts(color=color, marker=marker, size=_SIZES[event], line_width=2)
            )
    return elements


def survival_overlay(
    split: SurvivalSplit,
    *,
    endpoint: str,
    time_label: str,
    unit: str,
    excluded: Mapping[str, str],
    width: int,
    height: int,
) -> hv.Overlay:
    """Draw each group's Kaplan-Meier curve with its samples as points on it.

    Args:
        split: The split from :func:`~sidus.analysis.median_split_survival`.
        endpoint: The endpoint's name, for the title and the y axis.
        time_label: The x axis label, such as the time column's name.
        unit: The unit of the split value, for the cut in the title.
        excluded: Each sample left out of the split and why, listed under the x axis.
        width: Width of the graph in pixels.
        height: Height of the graph in pixels.

    Returns:
        The curves and points, titled with the log-rank p-value and the cut.
    """
    elements = [
        element
        for group in SurvivalCONST.GROUPS
        for element in _group_elements(split, group, endpoint, time_label)
    ]
    last = float(split.samples[SurvivalCONST.TIME].max()) if len(split.samples) else 0.0
    if not elements:
        elements.append(hv.Text(0.5, 0.5, "no sample to split"))
    words = excluded_words(excluded)
    title = (
        f"{endpoint}: log-rank p = {_number(split.pvalue)}, "
        f"cut at median {_number(split.cut)} {unit}"
    )
    hover = HoverTool(
        tooltips=[
            ("sample", "@sample"),
            ("value", "@value{0.00}"),
            ("time", "@time{0.0}"),
            (f"{endpoint} probability", "@survival{0.00}"),
        ]
    )
    return hv.Overlay(elements).opts(
        opts.Scatter(tools=[hover]),
        opts.Overlay(
            width=width,
            height=height,
            title=title,
            xlabel=f"{time_label} ({EVENT_SYMBOL} event, + censored)"
            + (f"\n{words}" if words else ""),
            ylabel=f"{endpoint} probability",
            ylim=(-0.05, 1.05),
            xlim=(0, last * _TIME_PADDING if last > 0 else 1),
            legend_position="bottom_left",
            show_grid=True,
        ),
    )


def roc_overlay(
    roc: EventROC,
    *,
    concordance: float,
    event: str,
    time_label: str,
    shortest: float,
    unit: str,
    size: int,
) -> hv.Overlay:
    """Draw a value's ROC curve for a yes/no event, titled with its area, U test, and C.

    Args:
        roc: The curve from :func:`~sidus.analysis.event_roc`.
        concordance: Harrell's C of the same samples, from
            :func:`~sidus.analysis.concordance_index`.
        event: The event column's name, for the title and the notes.
        time_label: The time column's label, for the shortest follow-up.
        shortest: The shortest time among the samples without the event, noted under the
            x axis since the event ignores how long each sample was followed.
        unit: The unit of the value, for the thresholds in the hover.
        size: Width and height of the square graph in pixels.

    Returns:
        The dashed chance diagonal and the curve with a point per threshold.
    """
    chance = hv.Curve([(0, 0), (1, 1)]).opts(color=CUT_COLOR, line_dash="dashed", line_width=1)
    elements: list[hv.Element] = [chance]
    if np.isnan(roc.auc):
        elements.append(hv.Text(0.5, 0.5, f"needs samples with and without '{event}'"))
    else:
        dims = {
            "kdims": [SurvivalCONST.FALSE_POSITIVE_RATE],
            "vdims": [SurvivalCONST.TRUE_POSITIVE_RATE, SurvivalCONST.THRESHOLD],
        }
        elements.append(hv.Curve(roc.curve, **dims).opts(color=ROC_COLOR, line_width=2))
        called = roc.curve[np.isfinite(roc.curve[SurvivalCONST.THRESHOLD])]
        elements.append(hv.Scatter(called, **dims).opts(color=ROC_COLOR, size=7))
    notes = [
        f"{roc.n_events} {event}, {roc.n_none} not; p: Mann-Whitney U",
        f"AUC > 0.5: higher values without {event}",
        f"Harrell's C (uses time) > 0.5: higher values, later {event}",
    ]
    if np.isfinite(shortest):
        notes.append(
            f"follow-up without the event \N{GREATER-THAN OR EQUAL TO} {_number(shortest)} "
            f"{time_label}"
        )
    hover = HoverTool(
        tooltips=[
            (f"called {event} at \N{LESS-THAN OR EQUAL TO}", f"@threshold{{0.00}} {unit}"),
            ("false positive rate", "@false_positive_rate{0.00}"),
            ("true positive rate", "@true_positive_rate{0.00}"),
        ]
    )
    return hv.Overlay(elements).opts(
        opts.Scatter(tools=[hover]),
        opts.Overlay(
            width=size,
            height=size,
            title=(
                f"{event}: AUC = {_number(roc.auc)} (p = {_number(roc.pvalue)}), "
                f"C = {_number(concordance)}"
            ),
            xlabel="False positive rate\n" + "\n".join(notes),
            ylabel="True positive rate",
            xlim=(-0.02, 1.02),
            ylim=(-0.02, 1.02),
            show_grid=True,
        ),
    )
