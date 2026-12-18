"""Compare survival between samples split at the median of a value.

Samples above the median are ``high``, and samples at or below it, ties included, are
``low``. Each group gets a Kaplan-Meier curve, and the two groups are compared with a
log-rank test, both from :mod:`statsmodels`. :func:`event_roc` asks instead how well the
value itself, unsplit, tells samples with an event from those without, and
:func:`concordance_index` how well it orders their times to the event.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from sidus.logging.exceptions import SurvivalInputError
from sidus.shared._constants import SurvivalCONST


@dataclass(frozen=True)
class SurvivalSplit:
    """Samples split at a value's median, with each group's survival.

    Attributes:
        samples: One row per sample in the split, indexed as the values were, with the
            value, its group, the time, the event (1 for an event, 0 for censored), and
            the Kaplan-Meier estimate of the sample's group at the sample's time.
        curves: Each group's Kaplan-Meier curve as steps: rows of group, time, and
            survival, starting at time 0 with survival 1 and ending at the group's
            last time.
        cut: The median of the values; ``NaN`` when no sample is left.
        statistic: The log-rank chi-square statistic; ``NaN`` unless both groups hold a
            sample and the events vary in which group they fall, as they cannot when the
            only events fall while one sample is at risk.
        pvalue: The log-rank p-value, ``NaN`` with the statistic.
        excluded: The reason each sample left out of the split was left out, indexed as
            the values were: ``no_value`` or ``no_clinical_data``.
    """

    samples: pd.DataFrame
    curves: pd.DataFrame
    cut: float
    statistic: float
    pvalue: float
    excluded: pd.Series


def median_split_survival(
    values: pd.Series, clinical: pd.DataFrame, time: str, event: str
) -> SurvivalSplit:
    """Split samples at the median of a value and compare the two groups' survival.

    Samples are matched to rows of the clinical table by their labels written as text, so
    sample ``"1500"`` matches clinical row ``1500``. A sample with no value, or with no
    time or event in the clinical table, is left out before the median is taken.

    Args:
        values: One value per sample, indexed by sample.
        clinical: One row per sample, indexed by sample, holding the time and event
            columns.
        time: The column of times to an event or to censoring.
        event: The column holding whether each time ends in the event: true/false or 1/0.

    Returns:
        The split, each group's Kaplan-Meier curve, and the log-rank test.

    Raises:
        SurvivalInputError: If a column is absent, a sample is given twice, the values are
            not numbers, a time is negative or not a number, or an event is not
            true/false or 1/0.

    Examples:
        Six samples split at their median, 3.5; each group has two events in three
        samples, and the log-rank test finds no difference:

        .. code-block:: python

            import pandas as pd

            from sidus.analysis import median_split_survival

            values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=list("abcdef"))
            clinical = pd.DataFrame(
                {"months": [2, 4, 6, 3, 5, 7], "recurred": [1, 0, 1, 1, 1, 0]},
                index=list("abcdef"),
            )
            split = median_split_survival(values, clinical, "months", "recurred")
            split.cut
            # 3.5
            split.samples["group"].to_dict()
            # {'a': 'low', 'b': 'low', 'c': 'low', 'd': 'high', 'e': 'high', 'f': 'high'}
            round(split.pvalue, 3)
            # 0.786
    """
    for column in (time, event):
        if column not in clinical.columns:
            raise SurvivalInputError(
                SurvivalInputError.MISSING_COLUMN, column, list(clinical.columns)
            )
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        raise SurvivalInputError(SurvivalInputError.NOT_NUMBERS, values.dtype)
    table = _matched(values, clinical, time, event)
    excluded = pd.Series(
        np.select(
            [table[SurvivalCONST.VALUE].isna(), table[[time, event]].isna().any(axis=1)],
            [SurvivalCONST.NO_VALUE, SurvivalCONST.NO_CLINICAL],
            "",
        ),
        index=table.index,
        name=SurvivalCONST.REASON,
    )
    table = table[excluded == ""]
    excluded = excluded[excluded != ""]
    times, events = _checked(table, time, event)
    cut = float(table[SurvivalCONST.VALUE].median()) if len(table) else float("nan")
    samples = pd.DataFrame(
        {
            SurvivalCONST.VALUE: table[SurvivalCONST.VALUE].astype(float),
            SurvivalCONST.GROUP: np.where(
                table[SurvivalCONST.VALUE] > cut, SurvivalCONST.HIGH, SurvivalCONST.LOW
            ),
            SurvivalCONST.TIME: times,
            SurvivalCONST.EVENT: events,
            SurvivalCONST.SURVIVAL: np.nan,
        },
        index=table.index,
    )
    curves = []
    for group in SurvivalCONST.GROUPS:
        members = samples[SurvivalCONST.GROUP] == group
        if not members.any():
            continue
        steps, at_times = _kaplan_meier(
            samples.loc[members, SurvivalCONST.TIME].to_numpy(),
            samples.loc[members, SurvivalCONST.EVENT].to_numpy(),
        )
        samples.loc[members, SurvivalCONST.SURVIVAL] = at_times
        curves.append(steps.assign(**{SurvivalCONST.GROUP: group}))
    statistic, pvalue = _log_rank(samples)
    columns = [SurvivalCONST.GROUP, SurvivalCONST.TIME, SurvivalCONST.SURVIVAL]
    return SurvivalSplit(
        samples=samples,
        curves=(
            pd.concat(curves, ignore_index=True)[columns]
            if curves
            else pd.DataFrame(columns=columns)
        ),
        cut=cut,
        statistic=statistic,
        pvalue=pvalue,
        excluded=excluded,
    )


def _matched(values: pd.Series, clinical: pd.DataFrame, time: str, event: str) -> pd.DataFrame:
    """Return the values with each sample's time and event, matched by label as text."""
    for what, index in (("values", values.index), ("clinical table", clinical.index)):
        text = index.astype(str)
        repeated = text[text.duplicated()].unique().tolist()
        if repeated:
            raise SurvivalInputError(SurvivalInputError.DUPLICATE_SAMPLES, what, repeated)
    rows = clinical[[time, event]].set_axis(clinical.index.astype(str))
    table = rows.reindex(values.index.astype(str)).set_axis(values.index)
    table.insert(0, SurvivalCONST.VALUE, values)
    return table


def _checked(table: pd.DataFrame, time: str, event: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the times as floats and the events as 0/1 integers, once checked."""
    times = pd.to_numeric(table[time], errors="coerce")
    bad = times.isna() | (times < 0)
    if bad.any():
        raise SurvivalInputError(
            SurvivalInputError.BAD_TIME,
            time,
            table.index[bad].tolist(),
            table.loc[bad, time].tolist(),
        )
    raw = table[event]
    events = pd.to_numeric(raw.astype(object).map(_as_number), errors="coerce")
    bad = ~events.isin(SurvivalCONST.EVENT_VALUES)
    if bad.any():
        raise SurvivalInputError(
            SurvivalInputError.BAD_EVENT,
            event,
            table.index[bad].tolist(),
            raw[bad].tolist(),
        )
    return times.to_numpy(dtype=float), events.to_numpy(dtype=int)


def _as_number(value: object) -> object:
    """Return a true/false value as 1.0/0.0, and any other value as it is."""
    return float(value) if isinstance(value, bool | np.bool_) else value


def _kaplan_meier(times: np.ndarray, events: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a group's Kaplan-Meier steps and its estimate at each of its samples' times.

    The steps start at time 0 with survival 1, drop at each event time, and end at the
    group's last time, censored or not.
    """
    fit = SurvfuncRight(times, events)
    drop_times = np.asarray(fit.surv_times, dtype=float)
    drop_survival = np.asarray(fit.surv_prob, dtype=float)
    step_times = np.concatenate([[0.0], drop_times])
    step_survival = np.concatenate([[1.0], drop_survival])
    if times.max() > step_times[-1]:
        step_times = np.append(step_times, times.max())
        step_survival = np.append(step_survival, step_survival[-1])
    steps = pd.DataFrame(
        {SurvivalCONST.TIME: step_times, SurvivalCONST.SURVIVAL: step_survival}
    )
    at_times = np.concatenate([[1.0], drop_survival])[
        np.searchsorted(drop_times, times, side="right")
    ]
    return steps, at_times


def _log_rank(samples: pd.DataFrame) -> tuple[float, float]:
    """Return the log-rank statistic and p-value, or ``NaN`` when they are undefined.

    The test is undefined with one group, with no event, and with no variance, as when
    every event falls while only one sample is still at risk.
    """
    groups = samples[SurvivalCONST.GROUP]
    if groups.nunique() < len(SurvivalCONST.GROUPS) or not samples[SurvivalCONST.EVENT].any():
        return float("nan"), float("nan")
    try:
        statistic, pvalue = survdiff(
            samples[SurvivalCONST.TIME].to_numpy(),
            samples[SurvivalCONST.EVENT].to_numpy(),
            (groups == SurvivalCONST.HIGH).to_numpy(dtype=int),
        )
    except np.linalg.LinAlgError:
        return float("nan"), float("nan")
    return float(statistic), float(pvalue)


@dataclass(frozen=True)
class EventROC:
    """How well a value tells samples with an event from those without, time ignored.

    Attributes:
        curve: The ROC curve as rows of threshold, false positive rate, and true positive
            rate. Each threshold calls the samples at or below it events; the curve runs
            from no sample called, at a threshold of minus infinity, to every sample
            called.
        auc: The area under the curve: the chance that a sample with the event has a
            lower value than one without, ties counting half. Above 0.5, higher values go
            with the event's absence; below it, with the event. ``NaN`` unless both kinds
            of sample are present.
        pvalue: The two-sided Mann-Whitney U test's p-value, ``NaN`` with the area.
        n_events: The samples with the event.
        n_none: The samples without it.
    """

    curve: pd.DataFrame
    auc: float
    pvalue: float
    n_events: int
    n_none: int


def event_roc(values: pd.Series, events: pd.Series) -> EventROC:
    """Return the ROC curve of a value for a yes/no event, its area, and the U test.

    Low values call the event, so a value that is high where the event is absent, such as
    a protective cell's share, has an area above 0.5. The event is taken as it stands,
    without its time: a sample censored early counts as without the event. The area is the
    Mann-Whitney U statistic of the samples without the event over the product of the two
    groups' sizes, so its test is the U test, from
    :func:`scipy.stats.mannwhitneyu`: exact for small samples without ties, otherwise its
    normal approximation.

    Args:
        values: One number per sample.
        events: Whether each sample had the event, as 1/0 or true/false, in the order of
            ``values``.

    Returns:
        The curve, its area, the p-value, and the number of samples of each kind.

    Examples:
        Two of three samples with the event rank below all three without it:

        .. code-block:: python

            import pandas as pd

            from sidus.analysis import event_roc

            values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            events = pd.Series([1, 1, 0, 1, 0, 0])
            roc = event_roc(values, events)
            round(roc.auc, 3)
            # 0.889
    """
    numbers = np.asarray(values, dtype=float)
    happened = np.asarray(events, dtype=float) == 1
    with_event, without = numbers[happened], numbers[~happened]
    thresholds = np.concatenate([[-np.inf], np.unique(numbers)])
    called = numbers[None, :] <= thresholds[:, None]
    curve = pd.DataFrame(
        {
            SurvivalCONST.THRESHOLD: thresholds,
            SurvivalCONST.FALSE_POSITIVE_RATE: _share(called[:, ~happened]),
            SurvivalCONST.TRUE_POSITIVE_RATE: _share(called[:, happened]),
        }
    )
    auc, pvalue = float("nan"), float("nan")
    if len(with_event) and len(without):
        test = mannwhitneyu(without, with_event, alternative="two-sided")
        auc = float(test.statistic) / (len(with_event) * len(without))
        pvalue = float(test.pvalue)
    return EventROC(
        curve=curve, auc=auc, pvalue=pvalue, n_events=len(with_event), n_none=len(without)
    )


def concordance_index(values: pd.Series, times: pd.Series, events: pd.Series) -> float:
    """Return Harrell's C: how often the higher value goes with the later event.

    A pair of samples is comparable when the one with the shorter time had the event, so
    the other is known to have outlasted it; a censored sample whose time ties an event's
    counts as the longer. Within a comparable pair, the sample with the event having the
    lower value is concordant, and equal values count half. Above 0.5, higher values go
    with later events or none, as for the area of :func:`event_roc`, which C extends to
    times and censoring.

    Args:
        values: One number per sample.
        times: Each sample's time to the event or to censoring, in the order of
            ``values``.
        events: Whether each time ends in the event, as 1/0 or true/false.

    Returns:
        The share of comparable pairs that are concordant; ``NaN`` without such a pair.

    Examples:
        The sample with the lowest value recurs first, and the next recurrence, at 7,
        has a lower value than the sample still free at 8:

        .. code-block:: python

            import pandas as pd

            from sidus.analysis import concordance_index

            values = pd.Series([1.0, 2.0, 3.0, 4.0])
            months = pd.Series([5, 6, 7, 8])
            recurred = pd.Series([1, 0, 1, 0])
            concordance_index(values, months, recurred)
            # 1.0
    """
    numbers = np.asarray(values, dtype=float)
    time = np.asarray(times, dtype=float)
    happened = np.asarray(events, dtype=float) == 1
    shorter = time[:, None] < time[None, :]
    tied_censored = (time[:, None] == time[None, :]) & ~happened[None, :]
    comparable = happened[:, None] & (shorter | tied_censored)
    if not comparable.any():
        return float("nan")
    lower = numbers[:, None] < numbers[None, :]
    equal = numbers[:, None] == numbers[None, :]
    return float((lower[comparable].sum() + 0.5 * equal[comparable].sum()) / comparable.sum())


def _share(called: np.ndarray) -> np.ndarray:
    """Return the share of samples called at each threshold, ``NaN`` with no sample."""
    if called.shape[1] == 0:
        return np.full(called.shape[0], np.nan)
    return called.mean(axis=1)
