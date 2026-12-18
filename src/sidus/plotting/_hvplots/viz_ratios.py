"""Plot a ratio of compartment counts, one point per sample, and survival split by it."""

from collections.abc import Mapping
from typing import Any

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import HoverTool
from holoviews import opts
from pandas import DataFrame

from sidus.analysis.compartments import CompartmentCounts
from sidus.analysis.ratios import count_ratio, describe_term, is_share, ratio_interval
from sidus.analysis.survival import (
    SurvivalSplit,
    concordance_index,
    event_roc,
    median_split_survival,
)
from sidus.logging.exceptions import RatioPlotInputError
from sidus.plotting._hvplots.hv_base import HVRenderBase, ParamPlotBase
from sidus.plotting._hvplots.viz_survival import (
    CUT_COLOR,
    DIAMOND_SCALE,
    EVENT_SYMBOL,
    GROUP_COLORS,
    roc_overlay,
    survival_overlay,
)
from sidus.shared._constants import CompartmentCONST, SurvivalCONST
from sidus.shared._constants.plotconst import RatioWidgets

_VALUE_COLOR = "#1f77b4"
_NO_VALUE_COLOR = "#7f7f7f"
_BAR_COLOR = "#b0b0b0"
"""A light grey for the interval bars, drawn under the points."""
_POINT_OPTIONS = frozenset(
    {"size", "line_width", "marker", "alpha", "line_alpha", "framewise"}
)
"""Plot options set on the points; the others are set on the overlay."""
_DEFAULT_SIZE = 10
"""The points' size when the plot options give none."""
_ROLES = (CompartmentCONST.NUMERATOR, CompartmentCONST.DENOMINATOR)
_AXIS_LINE = 40
"""Labels longer than this many characters put the denominator on a second line."""
_SURVIVAL_HEIGHT = 0.8
"""The survival graph's height as a share of the ratio graph's."""
_LEFT_OUT = {
    CompartmentCONST.FLAG_LOW_COUNT: "low count",
    CompartmentCONST.FLAG_NO_LAYER: "no value",
    CompartmentCONST.FLAG_ZERO_DENOMINATOR: "no value",
    CompartmentCONST.FLAG_ALL_NUMERATOR: "no value",
    SurvivalCONST.NO_CLINICAL: "no clinical data",
    SurvivalCONST.NO_VALUE: "no value",
}
"""Why a sample is left out of the survival split, by its flag or exclusion reason."""
_MARKERS = {0: "circle", 1: "diamond"}
"""A sample without the endpoint's event is a circle, one with it a diamond. Circles come
first, so a group's legend entry is a circle when the group has one."""
_SIZE_SCALES = {0: 1.0, 1: DIAMOND_SCALE}
"""Each marker's size as a multiple of the points' size."""
_PERCENT, _ODDS = "percent", "odds"
"""How a share of the denominator's cells shows."""


def _axis_label(label: str) -> str:
    """Put a long ratio's denominator on a second line, so it fits beside the axis."""
    if len(label) <= _AXIS_LINE:
        return label
    return (
        label.replace(" / ", "\n/ ", 1)
        .replace(" : ", "\n: ", 1)
        .replace(" per mm² of ", "\nper mm² of ", 1)
    )


class RatioPlot(ParamPlotBase, HVRenderBase):
    """Plot one ratio of compartment counts per sample, samples sorted by the ratio.

    Each sample is a point. Samples flagged ``low_count`` are hollow; samples without a
    value (``no_layer``, ``zero_denominator``, or ``all_numerator``), and zero ratios on a
    log scale, are
    hollow and grey on a strip below the others. A grey bar through each point spans its
    95% interval from counting noise alone, from :func:`~sidus.analysis.ratio_interval`;
    on a log scale a bar reaching zero stops at the strip. Hovering a point shows the
    sample, the numerator, the denominator, the ratio, its interval, and the flag.

    A ratio whose numerator's cells are all among the denominator's, a share of them, can
    show as odds instead of a percent: the numerator's cells over the rest of the
    denominator's. Odds rise with the percent, so the order of the samples, the survival
    split, and the ROC curve do not change. Any other ratio of counts is already odds of
    two groups of cells, and a density has none, so for those the choice is disabled.

    With ``dynamic=True`` the plot is a panel. Each term has a toggle per phenotype: any,
    + (held), or minus (not held), all ANDed, all "any" counting every cell; a compartment;
    and a buffer in microns that moves the compartment layer's edge. The denominator can
    be the area instead. Syncing the buffers replaces both buffer boxes with one, applied
    to each term whose compartment takes a buffer. Further widgets set the scale, percent
    or odds, the low-count minimum, the pseudocount, and whether the interval bars show.

    Given a clinical table and endpoints, a second graph below compares survival between
    the samples above the ratio's median and those at or below it, each group a
    Kaplan-Meier curve with its samples as points, titled with the log-rank p-value. Only
    samples flagged ``ok`` are split: those with a low count or no value, and those
    without the endpoint's time or event, are left out and listed under the graph. A
    dashed line marks the median on the ratio graph, and a selector picks the endpoint.
    Points are diamonds where the sample had the endpoint's event. A third graph gives the
    ratio's ROC curve for the event itself, time ignored, on the split's samples, titled
    with its area, the Mann-Whitney p-value, and Harrell's C, which uses the times.

    Args:
        counts: The counts from :func:`~sidus.analysis.count_compartments`.
        numerator: The term counted above the line, ``(phenotypes, compartment)`` or
            ``(phenotypes, compartment, buffer)``; ``None`` takes the last phenotype in
            the first compartment.
        denominator: The term counted below the line, or ``("area", compartment[,
            buffer])`` for a density; ``None`` takes all cells where the numerator is
            counted.
        clinical: One row per sample, indexed by sample, holding the endpoints' columns;
            ``None`` draws no survival graph.
        endpoints: Each endpoint's name and its (time column, event column) in
            ``clinical``; the first is shown first.
        plot_options: Custom HoloViews options for the points or the overlay.
        **params: Values of the plot parameters, such as ``min_denominator``,
            ``pseudocount``, ``show_as`` (``"percent"`` or ``"odds"``), ``scale``, and
            ``endpoint``, and ``dynamic`` and ``debug`` for :class:`.HVRenderBase`.

    Raises:
        RatioPlotInputError: If only one of ``clinical`` and ``endpoints`` is given, an
            endpoint is not a pair of columns, or ``endpoint`` names none of them.
        CompartmentInputError: If a term cannot be counted, or a static plot asks for odds
            of a ratio that is not a share of the denominator's cells.
        SurvivalInputError: If an endpoint's column is absent from ``clinical`` or a
            sample is in it twice.
    """

    kind = param.Selector(default="ratio", objects=["ratio"])
    height = param.Integer(default=450)
    width = param.Integer(default=700)
    numerator_phenotypes = param.List(default=[], item_type=str)
    numerator_compartment = param.Selector(default=None, objects=[], label="in")
    numerator_buffer = param.Number(default=0.0, label="buffer (µm, <0 inward)")
    denominator_area = param.Boolean(default=False, label="area instead (cells per mm²)")
    denominator_phenotypes = param.List(default=[], item_type=str)
    denominator_compartment = param.Selector(default=None, objects=[], label="in")
    denominator_buffer = param.Number(default=0.0, label="buffer (µm, <0 inward)")
    sync_buffers = param.Boolean(default=False, label="sync numerator and denominator buffer")
    shared_buffer = param.Number(default=0.0, label="buffer for both (µm, <0 inward)")
    scale = param.Selector(default="linear", objects=["linear", "log"], label="Scale")
    min_denominator = param.Integer(
        default=CompartmentCONST.DEFAULT_MIN_DENOMINATOR,
        bounds=(0, None),
        label="Low count below",
    )
    pseudocount = param.Number(default=0.0, bounds=(0, None), label="Pseudocount")
    show_as = param.Selector(default=_PERCENT, objects=[_PERCENT, _ODDS], label="Show as")
    show_intervals = param.Boolean(default=True, label="show 95% intervals (counting noise)")
    endpoint = param.Selector(default=None, objects=[], label="Survival endpoint")

    def __init__(
        self,
        counts: CompartmentCounts,
        numerator: tuple[Any, ...] | None = None,
        denominator: tuple[Any, ...] | None = None,
        *,
        clinical: DataFrame | None = None,
        endpoints: Mapping[str, tuple[str, str]] | None = None,
        plot_options: dict[str, Any] | None = None,
        **params: Any,
    ) -> None:
        self.counts = counts
        self.clinical = clinical
        self.endpoints = self._checked_endpoints(clinical, endpoints)
        self._start = (numerator, denominator)
        self._inputs: dict[str, dict[str, Any]] = {}
        self._moving_toggles = False
        self._choices = [
            name for name in counts.phenotypes if name != CompartmentCONST.ALL_CELLS
        ]
        super().__init__(plot_options=plot_options, **params)

    @staticmethod
    def _checked_endpoints(
        clinical: DataFrame | None, endpoints: Mapping[str, tuple[str, str]] | None
    ) -> dict[str, tuple[str, str]]:
        """Return the endpoints as a dict, once each is a pair of the table's columns."""
        if clinical is None:
            if endpoints:
                raise RatioPlotInputError(RatioPlotInputError.NO_CLINICAL)
            return {}
        if not endpoints:
            raise RatioPlotInputError(RatioPlotInputError.NO_ENDPOINTS, endpoints)
        checked = {}
        for name, columns in endpoints.items():
            if isinstance(columns, str) or len(columns) != 2:  # noqa: PLR2004
                raise RatioPlotInputError(RatioPlotInputError.BAD_ENDPOINT, name, columns)
            time, event = columns
            # raises for an absent column or a sample given twice
            median_split_survival(pd.Series(dtype=float), clinical, time, event)
            checked[name] = (time, event)
        return checked

    @property
    def as_layout(self) -> bool:
        """A ratio plot is always a single graph, with survival below it when asked."""
        return False

    @property
    def numerator(self) -> tuple[list[str], str, float]:
        """The selected (phenotypes, compartment, buffer) above the line."""
        return (
            list(self.numerator_phenotypes),
            self.numerator_compartment,
            self._buffer(CompartmentCONST.NUMERATOR),
        )

    @property
    def denominator(self) -> tuple[Any, str, float]:
        """The selected (phenotypes, compartment, buffer) below the line, or the area."""
        phenotypes = (
            CompartmentCONST.AREA_NAME
            if self.denominator_area
            else list(self.denominator_phenotypes)
        )
        return (
            phenotypes,
            self.denominator_compartment,
            self._buffer(CompartmentCONST.DENOMINATOR),
        )

    def _takes_buffer(self, role: str) -> bool:
        return self.counts.compartments[getattr(self, f"{role}_compartment")].takes_buffer

    def _buffer(self, role: str) -> float:
        """Return a term's buffer: while synced, the shared one where its compartment takes one."""
        if not self.sync_buffers:
            return getattr(self, f"{role}_buffer")
        return self.shared_buffer if self._takes_buffer(role) else 0.0

    @property
    def widgets(self) -> pn.Column:
        """Return the widgets: terms, scale, percent or odds, count settings, and bars."""
        sections = [self._term_section(role) for role in _ROLES]
        sync = self._widget("sync_buffers", RatioWidgets.SYNC)
        shared = self._widget("shared_buffer", RatioWidgets.BUFFER)
        self._inputs["shared"] = {"buffer": shared}
        show_as = self._widget("show_as", RatioWidgets.SHOW_AS)
        note = pn.pane.HTML("", **RatioWidgets.SHOW_AS_NOTE)
        self._inputs["show_as"] = {"choice": show_as, "note": note}
        self._sync_inputs()
        settings = ({name: widget} for name, widget in RatioWidgets.COUNT_SETTINGS.items())
        survival = [self._widget("endpoint", RatioWidgets.ENDPOINT)] if self.endpoints else []
        return pn.Column(
            *sections,
            sync,
            shared,
            self._widget_param(RatioWidgets.SCALE),
            show_as,
            note,
            self._build_widgets_row(*settings),
            self._widget("show_intervals", RatioWidgets.INTERVALS),
            *survival,
        )

    def _widget(self, name: str, spec: dict[str, Any]) -> pn.widgets.Widget:
        """Build the widget of one parameter from a ``{"type": ..., **options}`` spec."""
        options = dict(spec)
        return options.pop("type").from_param(self.param[name], **options)

    def _term_section(self, role: str) -> pn.Column:
        """Return one term's phenotype toggles, compartment, and buffer; keep its inputs."""
        toggles = {name: self._state_toggle(role, name) for name in self._choices}
        compartment = self._widget(f"{role}_compartment", RatioWidgets.COMPARTMENT)
        buffer = self._widget(f"{role}_buffer", RatioWidgets.BUFFER)
        self._inputs[role] = {"toggles": toggles, "buffer": buffer}
        place = [compartment, buffer]
        if role == CompartmentCONST.DENOMINATOR:
            place.insert(0, self._widget("denominator_area", RatioWidgets.AREA))
        title = pn.pane.Markdown(
            f"**{role.title()}**: + must have, {RatioWidgets.NOT_HELD} must not have, any"
            " ignored; all any = all cells",
            margin=(0, 5),
        )
        rows = [
            pn.Row(pn.pane.HTML(name, **RatioWidgets.STATE_NAME), toggle)
            for name, toggle in toggles.items()
        ]
        return pn.Column(title, pn.Row(pn.Column(*rows), pn.Column(*place)))

    def _state(self, role: str, name: str) -> str:
        """Return whether a term asks for a phenotype held, not held, or either."""
        chosen = getattr(self, f"{role}_phenotypes")
        if name in chosen:
            return RatioWidgets.HELD
        if CompartmentCONST.NEGATION + name in chosen:
            return RatioWidgets.NOT_HELD
        return RatioWidgets.ANY

    def _state_toggle(self, role: str, name: str) -> pn.widgets.RadioButtonGroup:
        """Build a phenotype's toggle, which rewrites the term's phenotypes when changed."""
        options = dict(RatioWidgets.STATE)
        toggle = options.pop("type")(value=self._state(role, name), **options)
        toggle.param.watch(lambda _: self._on_toggle(role), "value")
        return toggle

    def _on_toggle(self, role: str) -> None:
        """Set a term's phenotypes from its toggles, ``~`` before those not held.

        Ignored while :meth:`_sync_toggles` moves the toggles, so a half-moved set of
        toggles never rewrites the phenotypes.
        """
        if self._moving_toggles:
            return
        chosen = []
        for name, toggle in self._inputs[role]["toggles"].items():
            if toggle.value == RatioWidgets.HELD:
                chosen.append(name)
            elif toggle.value == RatioWidgets.NOT_HELD:
                chosen.append(CompartmentCONST.NEGATION + name)
        if chosen != getattr(self, f"{role}_phenotypes"):
            setattr(self, f"{role}_phenotypes", chosen)

    def _sync_toggles(self, role: str) -> None:
        """Show a term's phenotypes on its toggles after they are set some other way."""
        self._moving_toggles = True
        try:
            for name, toggle in self._inputs.get(role, {}).get("toggles", {}).items():
                state = self._state(role, name)
                if toggle.value != state:
                    toggle.value = state
        finally:
            self._moving_toggles = False

    def _on_numerator_phenotypes_change(self) -> None:
        self._sync_toggles(CompartmentCONST.NUMERATOR)
        self._sync_inputs()

    def _on_denominator_phenotypes_change(self) -> None:
        self._sync_toggles(CompartmentCONST.DENOMINATOR)
        self._sync_inputs()

    def _on_numerator_buffer_change(self) -> None:
        self._sync_inputs()

    def _on_denominator_buffer_change(self) -> None:
        self._sync_inputs()

    def _on_shared_buffer_change(self) -> None:
        self._sync_inputs()

    def _sync_inputs(self) -> None:
        """Show the shared or per-term buffers, and disable inputs that cannot apply.

        A buffer is disabled where its compartment takes none, the denominator's toggles
        while it is an area, and the choice of percent or odds, with a note saying why,
        while the ratio is not a share of the denominator's cells.
        """
        for role in _ROLES:
            if role not in self._inputs:
                continue
            buffer = self._inputs[role]["buffer"]
            buffer.visible = not self.sync_buffers
            buffer.disabled = not self._takes_buffer(role)
            if role == CompartmentCONST.DENOMINATOR:
                for toggle in self._inputs[role]["toggles"].values():
                    toggle.disabled = self.denominator_area
        if "shared" in self._inputs:
            shared = self._inputs["shared"]["buffer"]
            shared.visible = self.sync_buffers
            shared.disabled = not any(self._takes_buffer(role) for role in _ROLES)
        if "show_as" in self._inputs:
            reason = self._no_odds_reason()
            self._inputs["show_as"]["choice"].disabled = bool(reason)
            self._inputs["show_as"]["note"].object = reason

    def _no_odds_reason(self) -> str:
        """Return why the ratio cannot show as odds, or ``""`` when it can."""
        if self.denominator_area:
            return "no odds for a density"
        if not is_share(self.counts, self.numerator, self.denominator):
            return "already odds: the numerator's cells are not part of the denominator"
        return ""

    def _shows_odds(self) -> bool:
        """Return whether the ratio shows as odds: asked for, and a share of the cells."""
        return self.show_as == _ODDS and not self._no_odds_reason()

    def _initialize_params(self) -> None:
        """Set the options of every selector and the starting terms."""
        compartments = list(self.counts.compartments)
        numerator, denominator = self._start
        numerator = numerator or (self._choices[-1:], compartments[0])
        denominator = denominator or ([], *numerator[1:])
        # raises for terms the counts cannot count, before any selector is set
        count_ratio(self.counts, numerator, denominator)
        for role in _ROLES:
            self.param[f"{role}_compartment"].objects = compartments
        self._set_term(CompartmentCONST.NUMERATOR, numerator)
        self._set_term(CompartmentCONST.DENOMINATOR, denominator)
        if not self._dynamic and self.show_as == _ODDS:
            # a static plot asked for odds raises when the ratio has none
            count_ratio(self.counts, numerator, denominator, odds=True)
        if self.endpoints:
            chosen = self.endpoint
            if chosen is not None and chosen not in self.endpoints:
                raise RatioPlotInputError(
                    RatioPlotInputError.UNKNOWN_ENDPOINT, chosen, list(self.endpoints)
                )
            self.param["endpoint"].objects = list(self.endpoints)
            self.endpoint = chosen or next(iter(self.endpoints))

    def _set_term(self, role: str, term: tuple[Any, ...]) -> None:
        """Set one term's selectors from ``(phenotypes, compartment[, buffer])``."""
        phenotypes, compartment = term[0], term[1]
        buffer = term[2] if len(term) > 2 else 0.0  # noqa: PLR2004
        if role == CompartmentCONST.DENOMINATOR:
            self.denominator_area = phenotypes == CompartmentCONST.AREA_NAME
            if self.denominator_area:
                phenotypes = []
        setattr(self, f"{role}_phenotypes", list(self.counts.combination(phenotypes)))
        setattr(self, f"{role}_compartment", compartment)
        setattr(self, f"{role}_buffer", float(buffer))

    def _on_compartment_change(self, role: str) -> None:
        """Clear the buffer of a compartment that takes none."""
        compartment = self.counts.compartments[getattr(self, f"{role}_compartment")]
        if not compartment.takes_buffer:
            setattr(self, f"{role}_buffer", 0.0)
        self._sync_inputs()

    def _on_numerator_compartment_change(self) -> None:
        self._on_compartment_change(CompartmentCONST.NUMERATOR)

    def _on_denominator_compartment_change(self) -> None:
        self._on_compartment_change(CompartmentCONST.DENOMINATOR)

    def _on_denominator_area_change(self) -> None:
        self._sync_inputs()

    def _on_sync_buffers_change(self) -> None:
        """Start the shared buffer from the terms' buffers, or hand it back to them."""
        if self.sync_buffers:
            takes = [role for role in _ROLES if self._takes_buffer(role)]
            self.shared_buffer = getattr(self, f"{takes[0]}_buffer") if takes else 0.0
        else:
            for role in _ROLES:
                if self._takes_buffer(role):
                    setattr(self, f"{role}_buffer", self.shared_buffer)
        self._sync_inputs()

    def _get_data_df(self) -> DataFrame:
        """Return the ratio per sample, sorted, with each point's y and marker group.

        For odds, ``share`` holds each sample's percent, with the pseudocount, for the hover.
        """
        odds = self._shows_odds()
        ratio = count_ratio(
            self.counts,
            self.numerator,
            self.denominator,
            min_denominator=self.min_denominator,
            pseudocount=self.pseudocount,
            odds=odds,
        )
        interval = ratio_interval(self.counts, self.numerator, self.denominator, odds=odds)
        df = ratio.rename(columns={self.counts.sampleid_key: "sample"})
        for column in (CompartmentCONST.INTERVAL_LOW, CompartmentCONST.INTERVAL_HIGH):
            df[column] = interval[column].to_numpy()
        df["numerator"] = df["numerator"].astype(float)
        df["denominator"] = df["denominator"].astype(float)
        if odds:
            pseudo = self.pseudocount
            share = 100 * (df["numerator"] + pseudo) / (df["denominator"] + pseudo)
            df["share"] = share.where(df["ratio"].notna())
        hidden = df["ratio"].isna()
        if self.scale == "log":
            hidden |= df["ratio"] <= 0
        df["group"] = np.where(
            hidden,
            "no value",
            np.where(df["flag"] == CompartmentCONST.FLAG_LOW_COUNT, "low count", "ok"),
        )
        df = df.assign(_hidden=hidden).sort_values(["_hidden", "ratio"], kind="stable")
        df = df.drop(columns="_hidden").reset_index(drop=True)
        shown = df["group"] != "no value"
        floor = df.loc[shown, "ratio"]
        if self.show_intervals:
            lows = df.loc[shown, CompartmentCONST.INTERVAL_LOW]
            floor = pd.concat([floor, lows[lows > 0]])
        strip = self._strip_y(floor)
        df["x"] = np.arange(len(df))
        df["y"] = df["ratio"].where(shown, strip)
        low = df[CompartmentCONST.INTERVAL_LOW]
        if self.scale == "log":
            low = low.where(low > 0, strip)
        df["bar_low"] = low.where(shown)
        high = df[CompartmentCONST.INTERVAL_HIGH].where(shown)
        finite = pd.concat([df.loc[shown, "ratio"], high[np.isfinite(high)]])
        # an infinite end, odds of a share whose interval reaches 1, stops at the top
        df["bar_high"] = high.where(~np.isinf(high), finite.max() if len(finite) else np.nan)
        df.attrs[CompartmentCONST.INTERVAL_METHOD] = interval.attrs[
            CompartmentCONST.INTERVAL_METHOD
        ]
        return df

    def _strip_y(self, shown: Any) -> float:
        """Return the height of the strip of samples without a value, below the others.

        On a log scale ``shown`` also holds the interval bars' lower ends above zero, so the
        strip lies below every bar.
        """
        if self.scale == "log":
            return float(shown.min()) / 2 if len(shown) else 1.0
        top = float(shown.max()) if len(shown) else 0.0
        return -0.05 * top if top > 0 else -1.0

    def _hover(self, label: str, *, odds: bool = False) -> HoverTool:
        density = self.denominator_area
        share = [("as a percent", "@share{0.00} %")] if odds else []
        return HoverTool(
            tooltips=[
                ("sample", "@sample"),
                (describe_term(self.numerator), "@numerator{0}"),
                (
                    f"{describe_term(self.denominator)} (mm²)"
                    if density
                    else describe_term(self.denominator),
                    "@denominator{0.0000}" if density else "@denominator{0}",
                ),
                (label, "@ratio{0.000}" if odds else "@ratio{0.00}"),
                *share,
                ("95% interval", "@interval_low{0.00} \N{EN DASH} @interval_high{0.00}"),
                ("flag", "@flag"),
            ]
        )

    @staticmethod
    def _title(df: DataFrame) -> str:
        counted = {
            group: int((df["group"] == group).sum()) for group in ("low count", "no value")
        }
        parts = [f"{len(df)} samples", *(f"{n} {group}" for group, n in counted.items() if n)]
        return ", ".join(parts)

    def survival(self, df: DataFrame | None = None) -> tuple[SurvivalSplit, dict[str, str]]:
        """Split the samples flagged ``ok`` at the ratio's median for the chosen endpoint.

        Args:
            df: The ratio per sample from the plot's data; ``None`` computes it.

        Returns:
            The split, and each sample left out of it with the reason in words.
        """
        df = self._get_data_df() if df is None else df
        time, event = self.endpoints[self.endpoint]
        kept = df["flag"] == CompartmentCONST.FLAG_OK
        values = df.loc[kept].set_index(df.loc[kept, "sample"].astype(str))["ratio"]
        split = median_split_survival(values, self.clinical, time, event)
        left_out = {
            str(sample): _LEFT_OUT[flag]
            for sample, flag in zip(
                df.loc[~kept, "sample"], df.loc[~kept, "flag"], strict=True
            )
        }
        left_out |= {
            str(sample): _LEFT_OUT[reason] for sample, reason in split.excluded.items()
        }
        return split, left_out

    @param.depends("_nrenders", watch=False)
    def render_graph(self) -> hv.Overlay | hv.Layout:
        """Render the samples as points sorted by the ratio, and survival split by it."""
        df = self._get_data_df()
        label = df.attrs[CompartmentCONST.LABEL]
        axis_label = _axis_label(label)
        unit = df["unit"].iloc[0] if len(df) else ""
        vdims = [
            hv.Dimension("y", label=label),
            "sample",
            "numerator",
            "denominator",
            "ratio",
            CompartmentCONST.INTERVAL_LOW,
            CompartmentCONST.INTERVAL_HIGH,
            "flag",
            *(["share"] if "share" in df else []),
        ]
        split, left_out = self.survival(df) if self.endpoints else (None, {})
        xlabel = "Sample (sorted by ratio)"
        df["marker"] = _MARKERS[0]
        if split is not None:
            df["group"] = self._split_groups(df, split)
            df["marker"] = self._event_markers(df)
            event = self.endpoints[self.endpoint][1]
            xlabel = f"Sample (sorted by ratio; {EVENT_SYMBOL} {event})"
        points: list[hv.Element] = [*self._bars(df), *self._points(df, vdims)]
        if self.show_intervals:
            method = df.attrs[CompartmentCONST.INTERVAL_METHOD]
            xlabel += f"\nbars: 95% interval from counting noise, {method}"
        if split is not None and self._shows_cut(split.cut):
            points.append(
                hv.HLine(split.cut).opts(color=CUT_COLOR, line_dash="dashed", line_width=1)
            )
        point_options = {
            k: v for k, v in self.plot_options.items() if k in _POINT_OPTIONS and k != "size"
        }
        overlay_options = {
            "width": self.width,
            "height": self.height,
            "title": self._title(df),
            "xlabel": xlabel,
            "ylabel": axis_label,
            "logy": self.scale == "log",
            "xticks": list(zip(df["x"].tolist(), df["sample"].astype(str), strict=True)),
            **{k: v for k, v in self.plot_options.items() if k not in _POINT_OPTIONS},
        }
        ratio = hv.Overlay(points).opts(
            opts.Scatter(
                tools=[self._hover(f"ratio ({unit})", odds="share" in df)], **point_options
            ),
            opts.Overlay(**overlay_options),
        )
        if split is None:
            return ratio
        height = int(overlay_options["height"] * _SURVIVAL_HEIGHT)
        time = self.endpoints[self.endpoint][0]
        curves = survival_overlay(
            split,
            endpoint=self.endpoint,
            time_label=time,
            unit=unit,
            excluded=left_out,
            width=overlay_options["width"],
            height=height,
        )
        return (
            hv.Layout([ratio, curves, self._roc_graph(split, unit, overlay_options["height"])])
            .cols(1)
            .opts(shared_axes=False)
        )

    def _roc_graph(self, split: SurvivalSplit, unit: str, size: int) -> hv.Overlay:
        """Return the ratio's ROC curve and C for the endpoint, on the split's samples."""
        time, event = self.endpoints[self.endpoint]
        samples = split.samples
        none = samples[SurvivalCONST.EVENT] == 0
        return roc_overlay(
            event_roc(samples[SurvivalCONST.VALUE], samples[SurvivalCONST.EVENT]),
            concordance=concordance_index(
                samples[SurvivalCONST.VALUE],
                samples[SurvivalCONST.TIME],
                samples[SurvivalCONST.EVENT],
            ),
            event=event,
            time_label=time,
            shortest=float(samples.loc[none, SurvivalCONST.TIME].min()),
            unit=unit,
            size=size,
        )

    def _bars(self, df: DataFrame) -> list[hv.Segments]:
        """Return each shown point's interval as a vertical bar, none when they are hidden."""
        if not self.show_intervals:
            return []
        drawn = df.dropna(subset=["bar_low", "bar_high"])
        segments = pd.DataFrame(
            {
                "x0": drawn["x"],
                "y0": drawn["bar_low"],
                "x1": drawn["x"],
                "y1": drawn["bar_high"],
            }
        )
        return [
            hv.Segments(segments, kdims=["x0", "y0", "x1", "y1"]).opts(
                color=_BAR_COLOR, line_width=1.5
            )
        ]

    def _points(self, df: DataFrame, vdims: list[Any]) -> list[hv.Scatter]:
        """Return the points, one element per marker group and shape.

        Only a group's first element carries its legend entry, circles first, so each
        group is listed once; the axis title explains the shapes.
        """
        styles, legend = self._styles(), self._legend()
        size = self.plot_options.get("size", _DEFAULT_SIZE)
        points = []
        for group, style in styles.items():
            label = legend[group]
            for event, marker in _MARKERS.items():
                chosen = df[(df["group"] == group) & (df["marker"] == marker)]
                if chosen.empty:
                    continue
                points.append(
                    hv.Scatter(chosen, kdims=[hv.Dimension("x", label="Sample")], vdims=vdims)
                    .relabel(label)
                    .opts(**style, marker=marker, size=size * _SIZE_SCALES[event])
                )
                label = ""
        return points

    def _event_markers(self, df: DataFrame) -> np.ndarray:
        """Return each point's marker: a diamond when its sample had the endpoint's event.

        Every sample with clinical data is marked, those left out of the split too; a sample
        without the event, or without a single clinical row, is a circle.
        """
        event = self.endpoints[self.endpoint][1]
        events = self.clinical[event].set_axis(self.clinical.index.astype(str))
        events = events[~events.index.duplicated(keep=False)]
        happened = df["sample"].astype(str).map(events).eq(1).to_numpy()
        return np.where(happened, _MARKERS[1], _MARKERS[0])

    @staticmethod
    def _styles() -> dict[str, dict[str, Any]]:
        """Return each marker group's style."""
        filled, hollow = {"fill_alpha": 1.0}, {"fill_alpha": 0.0}
        return {
            "ok": {"color": _VALUE_COLOR, **filled},
            SurvivalCONST.LOW: {"color": GROUP_COLORS[SurvivalCONST.LOW], **filled},
            SurvivalCONST.HIGH: {"color": GROUP_COLORS[SurvivalCONST.HIGH], **filled},
            _LEFT_OUT[SurvivalCONST.NO_CLINICAL]: {"color": _NO_VALUE_COLOR, **filled},
            "low count": {"color": _VALUE_COLOR, **hollow},
            "no value": {"color": _NO_VALUE_COLOR, **hollow},
        }

    def _legend(self) -> dict[str, str]:
        """Return each marker group's legend entry.

        Filled points of a single color need no entry; the hollow markers, and the
        survival groups' colors, are explained.
        """
        return {
            "ok": "",
            SurvivalCONST.LOW: "low (\N{LESS-THAN OR EQUAL TO} median)",
            SurvivalCONST.HIGH: "high (> median)",
            _LEFT_OUT[SurvivalCONST.NO_CLINICAL]: _LEFT_OUT[SurvivalCONST.NO_CLINICAL],
            "low count": f"low count (< {self.min_denominator})",
            "no value": "no value",
        }

    @staticmethod
    def _split_groups(df: DataFrame, split: SurvivalSplit) -> pd.Series:
        """Return each point's marker group with the ``ok`` points given their split group."""
        groups = df["sample"].astype(str).map(split.samples[SurvivalCONST.GROUP])
        missing = _LEFT_OUT[SurvivalCONST.NO_CLINICAL]
        return df["group"].where(df["group"] != "ok", groups.fillna(missing))

    def _shows_cut(self, cut: float) -> bool:
        """Return whether the cut can be drawn: a number, and above zero on a log scale."""
        return bool(np.isfinite(cut)) and (self.scale != "log" or cut > 0)

    def render_layout(self) -> hv.Overlay | hv.Layout:
        """A ratio plot has no layout; render the single graph."""
        return self.render_graph()
