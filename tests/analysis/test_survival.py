"""Tests for the median split and survival comparison in `sidus.analysis.survival`.

Six samples a-f take values 1-6, so the median is 3.5: a, b, c are ``low`` and d, e, f
``high``. The low group's times are 2 (event), 4 (censored), 6 (event), so its
Kaplan-Meier curve drops to 2/3 at 2 and to 0 at 6. The high group's times are 3 (event),
5 (event), 7 (censored), so its curve drops to 2/3 at 3 and 1/3 at 5 and runs flat to 7.
Worked by hand, the log-rank test gives observed 2 and expected 26/15 low-group events
with variance 0.9622, a chi-square of 0.0739.
"""

import numpy as np
import pandas as pd
import pytest

from sidus.analysis import concordance_index, event_roc, median_split_survival
from sidus.logging.exceptions import SurvivalInputError

SAMPLES = list("abcdef")
MONTHS = {"a": 2, "b": 4, "c": 6, "d": 3, "e": 5, "f": 7}
RECURRED = {"a": 1, "b": 0, "c": 1, "d": 1, "e": 1, "f": 0}
LOG_RANK = 0.0739


def values(*numbers: float, index: list | None = None) -> pd.Series:
    """Return values by sample, a-f by default."""
    return pd.Series(numbers, index=index or SAMPLES[: len(numbers)], dtype=float)


def clinical(**columns: dict) -> pd.DataFrame:
    """Return the clinical table of samples a-f, with columns replaced or added."""
    return pd.DataFrame({"months": MONTHS, "recurred": RECURRED} | columns)


def split(numbers=(1, 2, 3, 4, 5, 6), table=None, **kwargs):
    """Return the split of the values, a-f by default, against the clinical table."""
    return median_split_survival(
        values(*numbers, **kwargs),
        clinical() if table is None else table,
        "months",
        "recurred",
    )


def test_samples_above_the_median_are_high():
    """Values 1-6 have median 3.5: a, b, c are low and d, e, f high."""
    result = split()
    assert result.cut == 3.5
    assert result.samples["group"].to_dict() == dict(
        zip(SAMPLES, ["low"] * 3 + ["high"] * 3, strict=True)
    )


def test_ties_at_the_median_are_low():
    """The three samples at the median 2 join the low group: 4 low, 2 high."""
    result = split((1, 2, 2, 2, 3, 3))
    assert result.cut == 2
    assert result.samples["group"].tolist() == ["low"] * 4 + ["high"] * 2


def test_curves_step_down_at_each_event_and_end_at_the_last_time():
    """Each curve starts at 1, drops at its events, and runs to its last time."""
    curves = split().curves
    low = curves[curves["group"] == "low"]
    high = curves[curves["group"] == "high"]
    np.testing.assert_allclose(low["time"], [0, 2, 6])
    np.testing.assert_allclose(low["survival"], [1, 2 / 3, 0])
    np.testing.assert_allclose(high["time"], [0, 3, 5, 7])
    np.testing.assert_allclose(high["survival"], [1, 2 / 3, 1 / 3, 1 / 3])


def test_each_sample_sits_on_its_group_curve_at_its_time():
    """Each sample's survival is its group's estimate just after its time."""
    samples = split().samples
    np.testing.assert_allclose(samples["survival"], [2 / 3, 2 / 3, 0, 2 / 3, 1 / 3, 1 / 3])
    assert samples["time"].tolist() == [MONTHS[s] for s in SAMPLES]
    assert samples["event"].tolist() == [RECURRED[s] for s in SAMPLES]


def test_log_rank_matches_the_test_worked_by_hand():
    """The log-rank chi-square is 0.0739, as worked by hand."""
    result = split()
    assert result.statistic == pytest.approx(LOG_RANK, abs=1e-4)
    assert result.pvalue == pytest.approx(0.786, abs=1e-3)


def test_samples_match_clinical_rows_by_label_as_text():
    """Sample "1500" matches clinical row 1500."""
    table = clinical().set_axis([1500, 1501, 1502, 1503, 1504, 1505])
    result = split(table=table, index=["1500", "1501", "1502", "1503", "1504", "1505"])
    assert result.samples.index.tolist() == ["1500", "1501", "1502", "1503", "1504", "1505"]
    assert result.statistic == pytest.approx(LOG_RANK, abs=1e-4)


def test_samples_without_a_value_or_clinical_data_are_left_out():
    """Sample a has no value, b no time, c no row: the median is over d, e, f."""
    table = clinical(months=MONTHS | {"b": np.nan}).drop(index="c")
    result = split((np.nan, 2, 3, 4, 5, 6), table=table)
    assert result.excluded.to_dict() == {
        "a": "no_value",
        "b": "no_clinical_data",
        "c": "no_clinical_data",
    }
    assert result.samples.index.tolist() == ["d", "e", "f"]
    assert result.cut == 5


def test_true_false_events_count_as_one_and_zero():
    """True/false events give the same test as 1/0."""
    table = clinical(recurred={s: bool(r) for s, r in RECURRED.items()})
    assert split(table=table).statistic == pytest.approx(LOG_RANK, abs=1e-4)


def test_one_group_or_no_event_leaves_the_test_undefined():
    """All values tied, or no event, leave the log-rank test NaN; curves stay at 1."""
    one_group = split((2, 2, 2, 2, 2, 2))
    assert set(one_group.samples["group"]) == {"low"}
    assert np.isnan(one_group.pvalue)
    no_event = split(table=clinical(recurred=dict.fromkeys(SAMPLES, 0)))
    assert np.isnan(no_event.statistic)
    np.testing.assert_allclose(no_event.curves["survival"], 1)
    assert no_event.curves.groupby("group")["time"].max().to_dict() == {"high": 7, "low": 6}


def test_events_with_one_sample_at_risk_leave_the_test_undefined():
    """The only event is the last sample's, alone at risk: the test has no variance."""
    table = clinical(recurred={s: int(s == "f") for s in SAMPLES})

    result = split(table=table)

    assert np.isnan(result.statistic)
    assert np.isnan(result.pvalue)


def test_no_sample_left_gives_empty_curves():
    """With no value at all, every sample is excluded and nothing is estimated."""
    result = split((np.nan,) * 6)
    assert np.isnan(result.cut)
    assert result.samples.empty
    assert result.curves.empty
    assert len(result.excluded) == len(SAMPLES)


@pytest.mark.parametrize(
    ("numbers", "table", "fragment"),
    [
        ((1, 2), clinical().drop(columns="months"), "Column 'months' is absent"),
        ((1, 2), clinical().set_axis(list("aacdef")), "clinical table give samples"),
        ((1, 2), clinical(months=MONTHS | {"a": -1}), "non-negative times"),
        ((1, 2), clinical(months=MONTHS | {"b": "soon"}), "non-negative times"),
        ((1, 2), clinical(recurred=RECURRED | {"a": "Yes"}), "true/false or 1/0"),
        ((1, 2), clinical(recurred=RECURRED | {"a": 2}), "true/false or 1/0"),
    ],
)
def test_unusable_clinical_tables_raise(numbers, table, fragment):
    """Absent columns, repeated rows, and bad times or events raise."""
    with pytest.raises(SurvivalInputError, match=fragment):
        split(numbers, table=table)


def test_repeated_samples_and_values_that_are_not_numbers_raise():
    """Repeated samples and text values raise."""
    with pytest.raises(SurvivalInputError, match="values give samples"):
        split((1, 2), index=["a", "a"])
    with pytest.raises(SurvivalInputError, match="must be numbers"):
        median_split_survival(pd.Series(["x"], index=["a"]), clinical(), "months", "recurred")


def test_roc_area_is_the_chance_an_event_ranks_lower():
    """Events at 1, 2, 4 and none at 3, 5, 6: 8 of 9 pairs put the event lower."""
    roc = event_roc(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), pd.Series([1, 1, 0, 1, 0, 0]))

    assert roc.auc == pytest.approx(8 / 9)
    assert roc.pvalue == pytest.approx(0.2)
    assert (roc.n_events, roc.n_none) == (3, 3)
    assert roc.curve["threshold"].tolist() == [-np.inf, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert roc.curve["true_positive_rate"].tolist() == pytest.approx(
        [0, 1 / 3, 2 / 3, 2 / 3, 1, 1, 1]
    )
    assert roc.curve["false_positive_rate"].tolist() == pytest.approx(
        [0, 0, 0, 1 / 3, 1 / 3, 2 / 3, 1]
    )


def test_roc_ties_count_half_and_match_the_curve_area():
    """A tie at 5 counts half: 9.5 of 12 pairs, the same as the area under the curve."""
    roc = event_roc(
        pd.Series([3.0, 5.0, 6.0, 1.0, 2.0, 4.0, 5.0]),
        pd.Series([False, False, False, True, True, True, True]),
    )
    curve = roc.curve

    assert roc.auc == pytest.approx(9.5 / 12)
    assert np.trapezoid(curve["true_positive_rate"], curve["false_positive_rate"]) == (
        pytest.approx(9.5 / 12)
    )


def test_roc_without_both_kinds_of_sample_is_undefined():
    """With no event the area, the p-value, and the true positive rates are NaN."""
    roc = event_roc(pd.Series([1.0, 2.0]), pd.Series([0, 0]))

    assert np.isnan(roc.auc)
    assert np.isnan(roc.pvalue)
    assert roc.curve["true_positive_rate"].isna().all()


C_TIMES = pd.Series([2, 4, 4, 6, 3])
C_EVENTS = pd.Series([1, 1, 0, 0, 1])


def test_concordance_counts_pairs_whose_shorter_time_is_an_event():
    """Nine pairs compare: the events at 2 and 4 rank lower in 6; the one at 3 in none of 3.

    The event at 4 compares with the sample censored at 4, which counts as the longer.
    """
    assert concordance_index(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), C_TIMES, C_EVENTS) == (
        pytest.approx(6 / 9)
    )


def test_concordance_counts_equal_values_half():
    """Giving the sample at 6 the value 2, like the event at 4, makes that pair a half."""
    tied = pd.Series([1.0, 2.0, 3.0, 2.0, 5.0])

    assert concordance_index(tied, C_TIMES, C_EVENTS) == pytest.approx(5.5 / 9)


def test_concordance_without_an_event_is_undefined():
    """With every sample censored no pair compares, so C is NaN."""
    assert np.isnan(
        concordance_index(pd.Series([1.0, 2.0]), pd.Series([2, 4]), pd.Series([0, 0]))
    )
