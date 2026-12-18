"""Tests for the Kaplan-Meier and ROC graphs in `sidus.plotting._hvplots.viz_survival`."""

import holoviews as hv
import pandas as pd
import pytest

from sidus import plotting as pl
from sidus.analysis import event_roc, median_split_survival
from sidus.plotting._hvplots.viz_survival import (
    excluded_words,
    roc_overlay,
    survival_overlay,
)

OPTIONS = {"endpoint": "RFS", "time_label": "months", "unit": "%", "width": 500, "height": 300}


@pytest.fixture(autouse=True)
def setup():
    """Load the bokeh backend."""
    pl.ensure_backend()


def test_each_group_is_a_step_curve_with_its_samples_as_points():
    """Two groups give two labeled curves; events are diamonds, censored samples crosses."""
    values = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
    clinical = pd.DataFrame({"t": [5, 6, 7, 8], "e": [1, 0, 1, 0]}, index=list("abcd"))
    split = median_split_survival(values, clinical, "t", "e")

    graph = survival_overlay(split, excluded={}, **OPTIONS)

    curves = [e for e in graph if isinstance(e, hv.Curve)]
    markers = [
        hv.Store.lookup_options("bokeh", e, "style").kwargs["marker"]
        for e in graph
        if isinstance(e, hv.Scatter)
    ]
    assert [c.label for c in curves] == [
        "low: \N{LESS-THAN OR EQUAL TO} cut (n = 2)",
        "high: > cut (n = 2)",
    ]
    assert markers == ["diamond", "cross", "diamond", "cross"]
    assert graph.opts.get().kwargs["title"] == "RFS: log-rank p = 0.317, cut at median 2.5 %"


def test_no_sample_to_split_shows_a_note():
    """With no sample left the graph says so, and the p-value and cut read n/a."""
    split = median_split_survival(
        pd.Series([float("nan")], index=["a"]),
        pd.DataFrame({"t": [5], "e": [1]}, index=["a"]),
        "t",
        "e",
    )

    graph = survival_overlay(split, excluded={"a": "no value"}, **OPTIONS)

    assert [type(e) for e in graph] == [hv.Text]
    assert "p = n/a, cut at median n/a" in graph.opts.get().kwargs["title"]
    assert graph.opts.get().kwargs["xlabel"].endswith("\nexcluded: a (no value)")


def test_long_exclusion_lists_name_six_samples_and_count_the_rest():
    """Eight excluded samples list six by name and count two more."""
    words = excluded_words({f"s{i}": "low count" for i in range(8)})

    assert words.startswith("excluded: s0 (low count), ")
    assert words.endswith("s5 (low count), +2 more")
    assert excluded_words({}) == ""


ROC_OPTIONS = {"event": "recurred", "time_label": "months", "unit": "%", "size": 400}


def test_roc_graph_is_titled_with_the_area_and_notes_the_follow_up():
    """The title gives the area, p, and C; the notes count samples and give the follow-up."""
    roc = event_roc(pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([1, 0, 1, 0]))

    graph = roc_overlay(roc, concordance=0.8, shortest=12.0, **ROC_OPTIONS)

    kwargs = graph.opts.get().kwargs
    points = next(e for e in graph if isinstance(e, hv.Scatter))
    assert kwargs["title"] == "recurred: AUC = 0.75 (p = 0.667), C = 0.8"
    assert kwargs["xlabel"].splitlines() == [
        "False positive rate",
        "2 recurred, 2 not; p: Mann-Whitney U",
        "AUC > 0.5: higher values without recurred",
        "Harrell's C (uses time) > 0.5: higher values, later recurred",
        "follow-up without the event \N{GREATER-THAN OR EQUAL TO} 12 months",
    ]
    assert points.data["threshold"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_roc_graph_without_both_kinds_of_sample_shows_a_note():
    """With no event the area is undefined, so the graph says so and skips the follow-up."""
    roc = event_roc(pd.Series([1.0, 2.0]), pd.Series([0, 0]))

    graph = roc_overlay(roc, concordance=float("nan"), shortest=float("nan"), **ROC_OPTIONS)

    texts = [e.text for e in graph if isinstance(e, hv.Text)]
    assert texts == ["needs samples with and without 'recurred'"]
    assert graph.opts.get().kwargs["title"] == "recurred: AUC = n/a (p = n/a), C = n/a"
    assert len(graph.opts.get().kwargs["xlabel"].splitlines()) == 4
