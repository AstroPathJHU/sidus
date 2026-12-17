"""Tests for the HoloViews ratio plot.

The ``ratio_counts`` samples give MANA cells over CD8 cells in the tumor as ``a`` 25 %,
``d`` 60 %, and ``b`` 100 % from a single CD8 cell; ``c`` has no tumor. A buffer of
-10 um keeps only the cell at x = 50: CD8 in ``a`` and ``d``, not in ``b``.
"""

import holoviews as hv
import numpy as np
import panel as pn
import pytest
from bokeh.models import HoverTool

from sidus import plotting as pl
from sidus.logging.exceptions import CompartmentInputError
from sidus.plotting._hvplots import RatioPlot

TERMS = (("MANA", "tumor"), ("CD8", "tumor"))
BUFFER_LABEL = "buffer (µm, <0 inward)"
NOT_HELD = "\N{MINUS SIGN}"


def _points(graph: hv.Overlay) -> dict:
    """Return each marker group's samples, keyed by its legend label."""
    return {element.label: element.data["sample"].tolist() for element in graph}


def _plot_options(graph: hv.Overlay) -> dict:
    return hv.Store.lookup_options("bokeh", graph, "plot").kwargs


class TestRatioPlot:
    """Tests for `viz_ratios.RatioPlot`."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load the bokeh backend."""
        pl.ensure_backend()

    def test_samples_are_sorted_with_missing_values_last_on_a_strip(self, ratio_counts):
        """Ratios sort upward; the sample without a tumor sits last, below the others."""
        plot = RatioPlot(ratio_counts, *TERMS, min_denominator=2, dynamic=False)

        df = plot._get_data_df()  # pylint: disable=protected-access

        assert df["sample"].tolist() == ["a", "d", "b", "c"]
        np.testing.assert_allclose(df["y"], [25, 60, 100, -5])
        assert df["group"].tolist() == ["ok", "ok", "low count", "no value"]
        assert df["x"].tolist() == [0, 1, 2, 3]

    def test_flagged_samples_are_hollow_and_missing_ones_grey(self, ratio_counts):
        """Low-count points have no fill; points without a value are grey and hollow."""
        graph = RatioPlot(
            ratio_counts, *TERMS, min_denominator=2, dynamic=False
        ).render_graph()

        assert _points(graph) == {"": ["a", "d"], "low count (< 2)": ["b"], "no value": ["c"]}
        fills = [
            hv.Store.lookup_options("bokeh", e, "style").kwargs["fill_alpha"] for e in graph
        ]
        assert fills == [1.0, 0.0, 0.0]

    def test_legend_explains_only_the_hollow_markers(self, ratio_counts):
        """Filled points have no legend entry; low-count and no-value points do."""
        graph = RatioPlot(
            ratio_counts, *TERMS, min_denominator=2, dynamic=False
        ).render_graph()

        figure = hv.render(graph, backend="bokeh")

        labels = [item.label["value"] for item in figure.legend[0].items]
        assert labels == ["low count (< 2)", "no value"]

    def test_axis_title_and_hover_describe_the_ratio(self, ratio_counts):
        """The y label writes the ratio out; the title counts flags; hover names the terms."""
        graph = RatioPlot(
            ratio_counts, *TERMS, min_denominator=2, dynamic=False
        ).render_graph()
        hover = next(
            tool
            for tool in hv.Store.lookup_options("bokeh", graph.get(0), "plot").kwargs["tools"]
            if isinstance(tool, HoverTool)
        )

        assert _plot_options(graph)["ylabel"] == "MANA in tumor / CD8 in tumor (%)"
        assert _plot_options(graph)["title"] == "4 samples, 1 low count, 1 no value"
        assert _plot_options(graph)["xticks"] == [(0, "a"), (1, "d"), (2, "b"), (3, "c")]
        assert [label for label, _ in hover.tooltips] == [
            "sample",
            "MANA in tumor",
            "CD8 in tumor",
            "ratio (%)",
            "flag",
        ]

    def test_long_axis_label_puts_the_denominator_on_a_second_line(self, ratio_counts):
        """With buffers the label is long, so the denominator starts a new line."""
        plot = RatioPlot(
            ratio_counts, ("MANA", "tumor", -10), ("CD8", "tumor", -10), dynamic=False
        )

        assert _plot_options(plot.render_graph())["ylabel"] == (
            "MANA in tumor (buffer -10 µm)\n/ CD8 in tumor (buffer -10 µm) (%)"
        )

    def test_density_hover_shows_the_area(self, ratio_counts):
        """A density's hover reads the area in mm²; its label is cells per mm²."""
        plot = RatioPlot(ratio_counts, ("CD8", "tumor"), ("area", "tumor"), dynamic=False)
        graph = plot.render_graph()
        tools = hv.Store.lookup_options("bokeh", graph.get(0), "plot").kwargs["tools"]

        assert tools[0].tooltips[2] == ("area of tumor (mm²)", "@denominator{0.0000}")
        assert _plot_options(graph)["ylabel"] == "CD8 per mm² of tumor"

    def test_log_scale_moves_zero_ratios_to_the_strip(self, ratio_counts):
        """On a log scale a zero ratio cannot show, so it joins the strip at half the least."""
        plot = RatioPlot(
            ratio_counts,
            ("MANA", "stroma"),
            ("all_cells", "good tissue"),
            scale="log",
            dynamic=False,
        )

        df = plot._get_data_df()  # pylint: disable=protected-access
        graph = plot.render_graph()

        assert set(df["group"]) == {"no value"}
        assert _plot_options(graph)["logy"] is True

    def test_defaults_take_the_last_phenotype_over_all_cells(self, ratio_counts):
        """Without terms the plot shows the last phenotype over all cells in the tumor."""
        plot = RatioPlot(ratio_counts, dynamic=False)

        assert plot.numerator == (["MANA"], "tumor", 0.0)
        assert plot.denominator == ([], "tumor", 0.0)
        # lineage values in the order the table first holds them, then used columns
        assert plot._choices == [  # pylint: disable=protected-access
            "Other",
            "CD8",
            "MANApos_global",
            "MANA",
        ]

    def test_static_terms_take_combinations_and_buffers(self, ratio_counts):
        """A static plot's terms tick several phenotypes and set each buffer."""
        plot = RatioPlot(
            ratio_counts,
            (["MANApos_global", "CD8"], "tumor", -10),
            ("area", "tumor", -10),
            dynamic=False,
        )

        assert plot.numerator == (["CD8", "MANApos_global"], "tumor", -10.0)
        assert plot.denominator == ("area", "tumor", -10.0)
        assert plot.denominator_area is True

    def test_unknown_term_raises_before_plotting(self, ratio_counts):
        """A term the counts cannot count raises the ratio's error."""
        with pytest.raises(CompartmentInputError, match="'CD4' is not a counted phenotype"):
            RatioPlot(ratio_counts, ("CD4", "tumor"), ("CD8", "tumor"), dynamic=False)

    def test_widget_changes_rerender_the_ratio(self, ratio_counts):
        """Ticking new phenotypes replots; the minimum relabels the legend."""
        plot = RatioPlot(ratio_counts, *TERMS)
        plot.render_output()

        plot.numerator_phenotypes = ["CD8"]
        plot.denominator_phenotypes = []
        plot.min_denominator = 6

        graph = plot.render_graph()
        assert _plot_options(graph)["ylabel"] == "CD8 in tumor / all cells in tumor (%)"
        assert "low count (< 6)" in _points(graph)

    def test_phenotypes_set_together_must_all_hold(self, ratio_counts):
        """CD8 and MANApos_global both + give the same ratio as the MANA phenotype."""
        plot = RatioPlot(ratio_counts, *TERMS)
        plot.render_output()
        named = plot._get_data_df()  # pylint: disable=protected-access

        plot.numerator_phenotypes = ["CD8", "MANApos_global"]
        ticked = plot._get_data_df()  # pylint: disable=protected-access

        np.testing.assert_allclose(ticked["ratio"], named["ratio"])
        assert ticked.attrs["label"] == "CD8+ MANApos_global+ in tumor / CD8 in tumor (%)"

    def test_buffers_recount_each_term(self, ratio_counts):
        """At -10 um only the cell at x = 50 is counted: CD8 in a and d, not in b."""
        plot = RatioPlot(ratio_counts, ("CD8", "tumor"), ("all_cells", "tumor"))
        plot.render_output()

        plot.numerator_buffer = -10.0
        plot.denominator_buffer = -10.0
        deeper = plot._get_data_df()  # pylint: disable=protected-access

        assert deeper["sample"].tolist() == ["b", "a", "d", "c"]
        assert deeper["denominator"].iloc[:3].tolist() == [1, 1, 1]
        np.testing.assert_allclose(deeper["ratio"].iloc[:3], [0, 100, 100])

    def test_analysis_area_clears_and_disables_the_buffer(self, ratio_counts):
        """Choosing a compartment that takes no buffer resets it to 0 and disables its box."""
        plot = RatioPlot(ratio_counts, ("CD8", "tumor", -10), ("all_cells", "tumor"))
        plot.render_output()
        buffer = plot._inputs["numerator"]["buffer"]  # pylint: disable=protected-access

        enabled_before = not buffer.disabled
        plot.numerator_compartment = "good tissue"

        assert enabled_before
        assert plot.numerator_buffer == 0.0
        assert buffer.disabled

    def test_area_toggle_disables_the_denominator_toggles(self, ratio_counts):
        """With the area on, the denominator is the compartment's area, not its cells."""
        plot = RatioPlot(ratio_counts, *TERMS)
        plot.render_output()
        toggles = plot._inputs["denominator"]["toggles"]  # pylint: disable=protected-access

        plot.denominator_area = True

        assert all(toggle.disabled for toggle in toggles.values())
        assert plot.denominator == ("area", "tumor", 0.0)
        assert _plot_options(plot.render_graph())["ylabel"] == "MANA per mm² of tumor"

    def test_panel_has_a_toggle_per_phenotype_and_a_buffer_for_each_term(self, ratio_counts):
        """Each term has one toggle per phenotype, showing its term, and a buffer box."""
        plot = RatioPlot(
            ratio_counts, ("MANA", "tumor"), (["CD8", "~MANApos_global"], "tumor")
        )
        widgets = plot.widgets

        toggles = [
            w
            for w in widgets.select(pn.widgets.RadioButtonGroup)
            if isinstance(w, pn.widgets.RadioButtonGroup)
            and w.options == ["any", "+", NOT_HELD]
        ]
        buffers = [w for w in widgets.select(pn.widgets.FloatInput) if w.name == BUFFER_LABEL]

        assert [t.value for t in toggles] == [
            *("any", "any", "any", "+"),
            *("any", "+", NOT_HELD, "any"),
        ]
        assert len(buffers) == 2
        assert pn.panel(widgets).get_root() is not None

    def test_toggles_set_the_phenotypes_held_and_not_held(self, ratio_counts):
        """Toggling CD8 + and MANApos_global minus counts CD8 cells that are not MANA."""
        plot = RatioPlot(ratio_counts, *TERMS)
        plot.render_output()
        toggles = plot._inputs["numerator"]["toggles"]  # pylint: disable=protected-access

        toggles["MANA"].value = "any"
        toggles["CD8"].value = "+"
        toggles["MANApos_global"].value = NOT_HELD
        df = plot._get_data_df()  # pylint: disable=protected-access

        assert plot.numerator_phenotypes == ["CD8", "~MANApos_global"]
        assert df.attrs["label"] == "CD8+ MANApos_global- in tumor / CD8 in tumor (%)"
        # a: 3 of 4 tumor CD8 cells are not MANA; d: 2 of 5; b: 0 of 1
        np.testing.assert_allclose(
            df.set_index("sample")["ratio"].loc[["a", "d", "b"]], [75, 40, 0]
        )

    def test_setting_phenotypes_moves_the_toggles(self, ratio_counts):
        """Phenotypes set in code show on the toggles."""
        plot = RatioPlot(ratio_counts, *TERMS)
        plot.render_output()
        toggles = plot._inputs["denominator"]["toggles"]  # pylint: disable=protected-access

        plot.denominator_phenotypes = ["~CD8"]

        assert toggles["CD8"].value == NOT_HELD
        assert {toggles[name].value for name in ("Other", "MANApos_global", "MANA")} == {"any"}

    def test_synced_buffer_applies_to_both_terms(self, ratio_counts):
        """Synced, one buffer of -10 um recounts both terms: CD8 in a and d, not in b."""
        plot = RatioPlot(ratio_counts, ("CD8", "tumor"), ("all_cells", "tumor"))
        plot.render_output()

        plot.sync_buffers = True
        plot.shared_buffer = -10.0
        deeper = plot._get_data_df()  # pylint: disable=protected-access

        assert plot.numerator == (["CD8"], "tumor", -10.0)
        assert plot.denominator == ([], "tumor", -10.0)
        np.testing.assert_allclose(deeper["ratio"].iloc[:3], [0, 100, 100])

    def test_syncing_starts_from_and_hands_back_the_term_buffers(self, ratio_counts):
        """Ticking takes the numerator's buffer; unticking gives the shared one to both."""
        plot = RatioPlot(ratio_counts, ("CD8", "tumor", -10), ("all_cells", "tumor"))
        plot.render_output()

        plot.sync_buffers = True
        started = plot.shared_buffer
        plot.shared_buffer = -20.0
        plot.sync_buffers = False

        assert started == -10.0
        assert (plot.numerator_buffer, plot.denominator_buffer) == (-20.0, -20.0)

    def test_synced_buffer_skips_a_compartment_that_takes_none(self, ratio_counts):
        """With the analysis area below the line, only the numerator takes the buffer."""
        plot = RatioPlot(ratio_counts, ("CD8", "tumor"), ("all_cells", "good tissue"))
        plot.render_output()

        plot.sync_buffers = True
        plot.shared_buffer = -10.0

        assert plot.numerator == (["CD8"], "tumor", -10.0)
        assert plot.denominator == ([], "good tissue", 0.0)

    def test_syncing_shows_one_buffer_box(self, ratio_counts):
        """Synced, the term buffer boxes hide and the shared one shows."""
        plot = RatioPlot(ratio_counts, *TERMS)
        plot.render_output()
        inputs = plot._inputs  # pylint: disable=protected-access

        hidden_before = not inputs["shared"]["buffer"].visible
        plot.sync_buffers = True

        assert hidden_before
        assert inputs["shared"]["buffer"].visible
        assert not inputs["numerator"]["buffer"].visible
        assert not inputs["denominator"]["buffer"].visible
