"""Plot a ratio of compartment counts, one point per sample."""

from typing import Any

import holoviews as hv
import numpy as np
import panel as pn
import param
from bokeh.models import HoverTool
from holoviews import opts
from pandas import DataFrame

from sidus.analysis.compartments import CompartmentCounts
from sidus.analysis.ratios import count_ratio, describe_term
from sidus.plotting._hvplots.hv_base import HVRenderBase, ParamPlotBase
from sidus.shared._constants import CompartmentCONST
from sidus.shared._constants.plotconst import RatioWidgets

_VALUE_COLOR = "#1f77b4"
_NO_VALUE_COLOR = "#7f7f7f"
_POINT_OPTIONS = frozenset(
    {"size", "line_width", "marker", "alpha", "line_alpha", "framewise"}
)
"""Plot options set on the points; the others are set on the overlay."""
_ROLES = (CompartmentCONST.NUMERATOR, CompartmentCONST.DENOMINATOR)
_AXIS_LINE = 40
"""Labels longer than this many characters put the denominator on a second line."""


def _axis_label(label: str) -> str:
    """Put a long ratio's denominator on a second line, so it fits beside the axis."""
    if len(label) <= _AXIS_LINE:
        return label
    return label.replace(" / ", "\n/ ", 1).replace(" per mm² of ", "\nper mm² of ", 1)


class RatioPlot(ParamPlotBase, HVRenderBase):
    """Plot one ratio of compartment counts per sample, samples sorted by the ratio.

    Each sample is a point. Samples flagged ``low_count`` are hollow; samples without a
    value (``no_layer`` or ``zero_denominator``), and zero ratios on a log scale, are
    hollow and grey on a strip below the others. Hovering a point shows the sample, the
    numerator, the denominator, the ratio, and the flag.

    With ``dynamic=True`` the plot is a panel. Each term has a toggle per phenotype: any,
    + (held), or minus (not held), all ANDed, all "any" counting every cell; a compartment;
    and a buffer in microns that moves the compartment layer's edge. The denominator can
    be the area instead. Syncing the buffers replaces both buffer boxes with one, applied
    to each term whose compartment takes a buffer. Further widgets set the scale, the
    low-count minimum, and the pseudocount.

    Args:
        counts: The counts from :func:`~sidus.analysis.count_compartments`.
        numerator: The term counted above the line, ``(phenotypes, compartment)`` or
            ``(phenotypes, compartment, buffer)``; ``None`` takes the last phenotype in
            the first compartment.
        denominator: The term counted below the line, or ``("area", compartment[,
            buffer])`` for a density; ``None`` takes all cells where the numerator is
            counted.
        plot_options: Custom HoloViews options for the points or the overlay.
        **params: Values of the plot parameters, such as ``min_denominator``,
            ``pseudocount``, ``percent``, and ``scale``, and ``dynamic`` and ``debug``
            for :class:`.HVRenderBase`.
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
    percent = param.Boolean(default=True, doc="Whether a ratio of counts is a percent.")

    def __init__(
        self,
        counts: CompartmentCounts,
        numerator: tuple[Any, ...] | None = None,
        denominator: tuple[Any, ...] | None = None,
        *,
        plot_options: dict[str, Any] | None = None,
        **params: Any,
    ) -> None:
        self.counts = counts
        self._start = (numerator, denominator)
        self._inputs: dict[str, dict[str, Any]] = {}
        self._moving_toggles = False
        self._choices = [
            name for name in counts.phenotypes if name != CompartmentCONST.ALL_CELLS
        ]
        super().__init__(plot_options=plot_options, **params)

    @property
    def as_layout(self) -> bool:
        """A ratio plot is always a single graph."""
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
        """Return the widgets: both terms, the scale, and the count settings."""
        sections = [self._term_section(role) for role in _ROLES]
        sync = self._widget("sync_buffers", RatioWidgets.SYNC)
        shared = self._widget("shared_buffer", RatioWidgets.BUFFER)
        self._inputs["shared"] = {"buffer": shared}
        self._sync_inputs()
        settings = ({name: widget} for name, widget in RatioWidgets.COUNT_SETTINGS.items())
        return pn.Column(
            *sections,
            sync,
            shared,
            self._widget_param(RatioWidgets.SCALE),
            self._build_widgets_row(*settings),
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

    def _on_denominator_phenotypes_change(self) -> None:
        self._sync_toggles(CompartmentCONST.DENOMINATOR)

    def _sync_inputs(self) -> None:
        """Show the shared or per-term buffers, and disable inputs that cannot apply.

        A buffer is disabled where its compartment takes none, and the denominator's toggles
        while it is an area.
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
        """Return the ratio per sample, sorted, with each point's y and marker group."""
        ratio = count_ratio(
            self.counts,
            self.numerator,
            self.denominator,
            min_denominator=self.min_denominator,
            pseudocount=self.pseudocount,
            percent=self.percent,
        )
        df = ratio.rename(columns={self.counts.sampleid_key: "sample"})
        df["numerator"] = df["numerator"].astype(float)
        df["denominator"] = df["denominator"].astype(float)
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
        df["x"] = np.arange(len(df))
        df["y"] = df["ratio"].where(shown, self._strip_y(df.loc[shown, "ratio"]))
        return df

    def _strip_y(self, shown: Any) -> float:
        """Return the height of the strip of samples without a value, below the others."""
        if self.scale == "log":
            return float(shown.min()) / 2 if len(shown) else 1.0
        top = float(shown.max()) if len(shown) else 0.0
        return -0.05 * top if top > 0 else -1.0

    def _hover(self, label: str) -> HoverTool:
        density = self.denominator_area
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
                (label, "@ratio{0.00}"),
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

    @param.depends("_nrenders", watch=False)
    def render_graph(self) -> hv.Overlay:
        """Render the samples as points sorted by the ratio."""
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
            "flag",
        ]
        styles = {
            "ok": {"color": _VALUE_COLOR, "fill_alpha": 1.0},
            "low count": {"color": _VALUE_COLOR, "fill_alpha": 0.0},
            "no value": {"color": _NO_VALUE_COLOR, "fill_alpha": 0.0},
        }
        # filled points need no legend entry; only the hollow markers are explained
        legend = {
            "ok": "",
            "low count": f"low count (< {self.min_denominator})",
            "no value": "no value",
        }
        points = [
            hv.Scatter(
                df[df["group"] == group],
                kdims=[hv.Dimension("x", label="Sample")],
                vdims=vdims,
            )
            .relabel(legend[group])
            .opts(**style)
            for group, style in styles.items()
            if (df["group"] == group).any()
        ]
        point_options = {k: v for k, v in self.plot_options.items() if k in _POINT_OPTIONS}
        overlay_options = {
            "width": self.width,
            "height": self.height,
            "title": self._title(df),
            "xlabel": "Sample (sorted by ratio)",
            "ylabel": axis_label,
            "logy": self.scale == "log",
            "xticks": list(zip(df["x"].tolist(), df["sample"].astype(str), strict=True)),
            **{k: v for k, v in self.plot_options.items() if k not in _POINT_OPTIONS},
        }
        return hv.Overlay(points).opts(
            opts.Scatter(tools=[self._hover(f"ratio ({unit})")], **point_options),
            opts.Overlay(**overlay_options),
        )

    def render_layout(self) -> hv.Overlay:
        """A ratio plot has no layout; render the single graph."""
        return self.render_graph()
