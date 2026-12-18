"""Divide compartment counts by other counts or by areas, sample by sample.

A term of a ratio is ``(phenotypes, compartment)`` or ``(phenotypes, compartment, buffer)``.
The phenotypes are one name or several that must all hold, a ``~`` before one the cells
must not hold, ``all_cells`` or an empty sequence counting every cell; below the line,
``"area"`` divides by the compartment's area instead. The buffer, in microns, moves the
compartment layer's edge, negative inward. A share of the denominator's cells can be
given as odds instead, the numerator's cells over the rest. :func:`ratio_interval` gives
each ratio a range from counting noise alone.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from sidus.analysis.compartments import CompartmentCounts, phenotype_label
from sidus.logging.exceptions import CompartmentInputError
from sidus.shared._constants import CompartmentCONST

Term = tuple[Any, ...]
"""``(phenotypes, compartment)`` or ``(phenotypes, compartment, buffer)``."""


def _split(term: Term, role: str = "term") -> tuple[Any, str, float]:
    """Return a term's phenotypes, compartment, and buffer, 0 when it has none."""
    if isinstance(term, str) or not isinstance(term, Sequence) or len(term) not in (2, 3):
        raise CompartmentInputError(CompartmentInputError.RATIO_TERM, role, term)
    return term[0], term[1], term[2] if len(term) == 3 else 0.0  # noqa: PLR2004


def _is_area(phenotypes: Any) -> bool:
    return isinstance(phenotypes, str) and phenotypes == CompartmentCONST.AREA_NAME


def _phenotype_words(phenotypes: Any) -> str:
    names = [phenotypes] if isinstance(phenotypes, str) else list(phenotypes)
    label = phenotype_label(names)
    return "all cells" if label == CompartmentCONST.ALL_CELLS else label


def _place_words(compartment: str, buffer: float) -> str:
    words = compartment.replace("_", " ")
    return f"{words} (buffer {buffer:+g} µm)" if buffer else words


def describe_term(term: Term) -> str:
    """Return a ratio term in words.

    Args:
        term: ``(phenotypes, compartment)`` or ``(phenotypes, compartment, buffer)``.

    Returns:
        A description such as ``"CD8+ CXCL13- in tumor (buffer -100 µm)"``, or
        ``"area of tumor (buffer -100 µm)"`` for an area.
    """
    phenotypes, compartment, buffer = _split(term)
    place = _place_words(compartment, buffer)
    if _is_area(phenotypes):
        return f"area of {place}"
    return f"{_phenotype_words(phenotypes)} in {place}"


def ratio_label(
    numerator: Term, denominator: Term, *, percent: bool = True, odds: bool = False
) -> str:
    """Return a ratio written out in words, with its unit.

    Args:
        numerator: The term counted above the line.
        denominator: The term counted below the line, or ``("area", compartment[,
            buffer])`` for a density.
        percent: Whether a ratio of counts is a percent rather than a fraction.
        odds: Whether a ratio of counts is the odds of the numerator's cells against the
            rest of the denominator's; ``percent`` is then ignored.

    Returns:
        A label such as ``"MANA in tumor (buffer -100 µm) / CD8 in tumor (buffer -100 µm)
        (%)"``, ``"MANA in tumor : rest of CD8 in tumor (odds)"``, or ``"CD8 per mm² of
        tumor"``.
    """
    top_phenotypes, top_compartment, top_buffer = _split(numerator)
    bottom_phenotypes, bottom_compartment, bottom_buffer = _split(denominator)
    if _is_area(bottom_phenotypes):
        same_place = (top_compartment, top_buffer) == (bottom_compartment, bottom_buffer)
        where_counted = (
            "" if same_place else f" in {_place_words(top_compartment, top_buffer)}"
        )
        return (
            f"{_phenotype_words(top_phenotypes)}{where_counted} per mm² of "
            f"{_place_words(bottom_compartment, bottom_buffer)}"
        )
    if odds:
        return (
            f"{describe_term(numerator)} : rest of {describe_term(denominator)} "
            f"({CompartmentCONST.UNIT_ODDS})"
        )
    unit = CompartmentCONST.UNIT_PERCENT if percent else CompartmentCONST.UNIT_FRACTION
    return f"{describe_term(numerator)} / {describe_term(denominator)} ({unit})"


def count_ratio(
    counts: CompartmentCounts,
    numerator: Term,
    denominator: Term,
    *,
    min_denominator: float = CompartmentCONST.DEFAULT_MIN_DENOMINATOR,
    pseudocount: float = 0,
    percent: bool = True,
    odds: bool = False,
) -> pd.DataFrame:
    """Divide one count by another count or an area, sample by sample.

    A term is ``(phenotypes, compartment)`` or ``(phenotypes, compartment, buffer)``: the
    cells holding every phenotype given, in the compartment once its layer's edge is moved
    by the buffer in microns. A ratio of counts is a percent, or a fraction with
    ``percent=False``; a count over an area is a density in cells/mm². When every
    numerator cell is also a denominator cell (see :func:`is_share`), ``odds=True`` gives
    the odds instead: the numerator's count over the rest of the denominator's, each with
    the pseudocount. Each sample is flagged:

    - ``no_layer``: the sample lacks a compartment's layer or any analysis area, so a count
      or area is missing; the ratio is ``NaN``.
    - ``zero_denominator``: the denominator is zero after the pseudocount; the ratio is
      ``NaN``.
    - ``all_numerator``: for odds, every denominator cell is a numerator cell and the
      pseudocount is zero, so the odds are infinite; the ratio is ``NaN``.
    - ``low_count``: a count denominator, before the pseudocount, is below
      ``min_denominator``; the ratio is kept.
    - ``ok``: otherwise.

    Args:
        counts: The counts from :func:`~sidus.analysis.count_compartments`.
        numerator: The term counted above the line.
        denominator: The term counted below the line, or ``("area", compartment[,
            buffer])`` for a density.
        min_denominator: The smallest count denominator not flagged ``low_count``.
        pseudocount: Added to each count, never to an area, before dividing.
        percent: Whether a ratio of counts is a percent rather than a fraction.
        odds: Whether to give a share of the denominator's cells as odds; ``percent`` is
            then ignored.

    Returns:
        One row per sample with the numerator count, the denominator count or area in mm²,
        the ratio, its unit, and its flag. The frame's ``attrs`` hold the two terms, each
        as (phenotypes named as in :attr:`~CompartmentCounts.counts`, compartment,
        buffer), and the ratio written out in words under ``label``.

    Raises:
        CompartmentInputError: If a term is not a term, the numerator is an area, a
            phenotype or compartment is unknown, a buffer cannot be used,
            ``min_denominator`` or ``pseudocount`` is negative, or ``odds`` is asked of a
            ratio that is not a share of the denominator's cells.

    Examples:
        The samples of :func:`~sidus.analysis.count_compartments`: 2.5 microns inside the
        tumor edge, 1 of 2 CD8 cells is MANA-like, and the 2 CD8 cells lie in 0.0004 mm²:

        .. code-block:: python

            from sidus.analysis import count_compartments, count_ratio
            from sidus.testing import CompartmentConfig, create_compartment_sdata

            sdata = create_compartment_sdata(
                CompartmentConfig(
                    obs={
                        "phenotype": [
                            "CD8",
                            "Other",
                            "CD8",
                            "CD8",
                            "Other",
                            "Other",
                            "CD8",
                        ],
                        "MANApos_global": [False, False, False, True, True, False, False],
                    }
                )
            )
            result = count_compartments(
                sdata,
                {"MANA": "CD8 & MANApos_global"},
                tables="merged_mIF",
                analysis_area={"include": ["good tissue"]},
            )
            count_ratio(result, ("MANA", "tumor", -2.5), ("CD8", "tumor", -2.5))
            #   sampleid  numerator  denominator  ratio unit       flag
            # 0       s1          1            2   50.0    %  low_count
            # 1       s2          1            2   50.0    %  low_count
            count_ratio(result, ("CD8", "tumor", -2.5), ("area", "tumor", -2.5))
            #   sampleid  numerator  denominator   ratio       unit flag
            # 0       s1          2       0.0004  5000.0  cells/mm²   ok
            # 1       s2          2       0.0004  5000.0  cells/mm²   ok
            count_ratio(result, ("MANA", "tumor", -2.5), ("CD8", "tumor", -2.5), odds=True)
            #   sampleid  numerator  denominator  ratio  unit       flag
            # 0       s1          1            2    1.0  odds  low_count
            # 1       s2          1            2    1.0  odds  low_count
    """
    for name, value in (("min_denominator", min_denominator), ("pseudocount", pseudocount)):
        if value < 0:
            raise CompartmentInputError(CompartmentInputError.NEGATIVE_SETTING, name, value)
    top, bottom, counted_top, counted_bottom = _term_values(counts, numerator, denominator)
    density = counted_bottom[0] == CompartmentCONST.AREA_NAME
    if odds:
        _check_share(counts, numerator, denominator)
    if density:
        unit = CompartmentCONST.UNIT_DENSITY
    elif odds:
        unit = CompartmentCONST.UNIT_ODDS
    else:
        unit = CompartmentCONST.UNIT_PERCENT if percent else CompartmentCONST.UNIT_FRACTION
    top_values = top.to_numpy(dtype=float, na_value=np.nan)
    bottom_values = bottom.to_numpy(dtype=float, na_value=np.nan)
    ratio, flag = _divide(
        top_values,
        bottom_values,
        pseudocount=pseudocount,
        min_denominator=None if density else min_denominator,
    )
    if odds:
        ratio, flag = _odds(top_values, bottom_values, flag, pseudocount=pseudocount)
    if unit == CompartmentCONST.UNIT_PERCENT:
        ratio *= 100
    result = pd.DataFrame(
        {
            counts.sampleid_key: counts.samples,
            CompartmentCONST.NUMERATOR: top.array,
            CompartmentCONST.DENOMINATOR: bottom.array,
            CompartmentCONST.RATIO: ratio,
            CompartmentCONST.UNIT: unit,
            CompartmentCONST.FLAG: flag,
        }
    )
    result.attrs = {
        CompartmentCONST.NUMERATOR: counted_top,
        CompartmentCONST.DENOMINATOR: counted_bottom,
        CompartmentCONST.LABEL: ratio_label(
            counted_top, counted_bottom, percent=percent, odds=odds
        ),
    }
    return result


def _term_values(
    counts: CompartmentCounts, numerator: Term, denominator: Term
) -> tuple[pd.Series, pd.Series, Term, Term]:
    """Return both terms' values by sample, and the terms as counted.

    A term as counted is (phenotypes named as in the counts table, compartment, buffer).
    """
    top_phenotypes, top_compartment, top_buffer = _split(numerator, CompartmentCONST.NUMERATOR)
    if _is_area(top_phenotypes):
        raise CompartmentInputError(CompartmentInputError.AREA_NUMERATOR, numerator)
    bottom_phenotypes, bottom_compartment, bottom_buffer = _split(
        denominator, CompartmentCONST.DENOMINATOR
    )
    top = counts.count(top_phenotypes, top_compartment, top_buffer)
    if _is_area(bottom_phenotypes):
        bottom = counts.area(bottom_compartment, bottom_buffer)
        bottom_name = CompartmentCONST.AREA_NAME
    else:
        bottom = counts.count(bottom_phenotypes, bottom_compartment, bottom_buffer)
        bottom_name = bottom.name
    counted = (
        (top.name, top_compartment, counts.resolve(top_compartment, top_buffer)[1]),
        (
            bottom_name,
            bottom_compartment,
            counts.resolve(bottom_compartment, bottom_buffer)[1],
        ),
    )
    return top, bottom, *counted


def _divide(
    top: np.ndarray, bottom: np.ndarray, *, pseudocount: float, min_denominator: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return each ratio and its flag; ``min_denominator`` is ``None`` for an area.

    The pseudocount is added to counts only, and the low-count check reads the
    denominator before it.
    """
    is_area = min_denominator is None
    divisor = bottom if is_area else bottom + pseudocount
    missing = np.isnan(top) | np.isnan(bottom)
    zero = ~missing & (divisor == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (top + pseudocount) / divisor
    ratio[missing | zero] = np.nan
    low = np.zeros_like(missing) if is_area else ~missing & ~zero & (bottom < min_denominator)
    flag = np.select(
        [missing, zero, low],
        [
            CompartmentCONST.FLAG_NO_LAYER,
            CompartmentCONST.FLAG_ZERO_DENOMINATOR,
            CompartmentCONST.FLAG_LOW_COUNT,
        ],
        CompartmentCONST.FLAG_OK,
    )
    return ratio, flag


def _odds(
    top: np.ndarray, bottom: np.ndarray, flag: np.ndarray, *, pseudocount: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the odds of the numerator's cells against the rest, and the flags.

    A sample whose ratio has a value but whose rest is zero after the pseudocount is
    flagged ``all_numerator`` and left without a value.
    """
    rest = bottom - top + pseudocount
    has_value = np.isin(flag, [CompartmentCONST.FLAG_OK, CompartmentCONST.FLAG_LOW_COUNT])
    every = has_value & (rest == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = (top + pseudocount) / rest
    odds[~has_value | every] = np.nan
    return odds, np.where(every, CompartmentCONST.FLAG_ALL_NUMERATOR, flag)


def ratio_interval(
    counts: CompartmentCounts,
    numerator: Term,
    denominator: Term,
    *,
    level: float = 0.95,
    percent: bool = True,
    odds: bool = False,
) -> pd.DataFrame:
    """Return each sample's interval for a ratio from counting noise alone.

    The interval treats the cells counted as a random sample, so it leaves out how
    unevenly cells lie in the tissue and how well they were called: the real uncertainty
    is larger. It uses the counts without a pseudocount, in the ratio's unit:

    - When every numerator cell is also a denominator cell, as for CD8+ MANA+ over CD8 in
      the same place, the ratio is a share of the denominator's cells, and the interval
      is the Wilson score interval of a binomial proportion; for odds, its ends p are
      turned into p / (1 - p), the upper one infinite when it reaches a share of 1.
    - When the two counts are of different cells, each is a Poisson count. Given their
      sum, the numerator is binomial with probability ratio / (1 + ratio), so the Wilson
      interval of that probability is turned back into one for the ratio.
    - A count over an area takes the exact Poisson interval of the count over the area,
      the area taken as exact.

    Args:
        counts: The counts from :func:`~sidus.analysis.count_compartments`.
        numerator: The term counted above the line.
        denominator: The term counted below the line, or ``("area", compartment[,
            buffer])`` for a density.
        level: The interval's coverage, between 0 and 1.
        percent: Whether a ratio of counts is a percent rather than a fraction.
        odds: Whether the ratio is a share of the denominator's cells given as odds;
            ``percent`` is then ignored.

    Returns:
        One row per sample with the interval's low and high ends, ``NaN`` where the ratio
        has no value or no cell was counted below the line. The frame's ``attrs`` name the
        method under ``interval_method``.

    Raises:
        CompartmentInputError: If a term is not a term, the numerator is an area, a
            phenotype or compartment is unknown, or ``odds`` is asked of a ratio that is
            not a share of the denominator's cells.
        ValueError: If ``level`` is not between 0 and 1.

    Examples:
        With ``result`` from :func:`count_ratio`'s example, 1 of 2 CD8 cells inside the
        tumor edge is MANA-like, a share that two cells pin down only to 9-91 %:

        .. code-block:: python

            interval = ratio_interval(
                result, ("MANA", "tumor", -2.5), ("CD8", "tumor", -2.5)
            )
            interval.round(2)
            #   sampleid  interval_low  interval_high
            # 0       s1          9.45          90.55
            # 1       s2          9.45          90.55
            interval.attrs["interval_method"]
            # 'binomial (Wilson)'
    """
    if not 0 < level < 1:
        msg = f"'level' must be between 0 and 1, not {level}."
        raise ValueError(msg)
    top, bottom, _, counted_bottom = _term_values(counts, numerator, denominator)
    if odds:
        _check_share(counts, numerator, denominator)
    k = top.to_numpy(dtype=float, na_value=np.nan)
    n = bottom.to_numpy(dtype=float, na_value=np.nan)
    z = float(norm.ppf(0.5 + level / 2))
    if counted_bottom[0] == CompartmentCONST.AREA_NAME:
        method = CompartmentCONST.METHOD_POISSON
        low, high = _poisson_bounds(k, level)
        with np.errstate(divide="ignore", invalid="ignore"):
            low, high = low / n, high / n
        low[~(n > 0)] = high[~(n > 0)] = np.nan
    elif is_share(counts, numerator, denominator):
        method = CompartmentCONST.METHOD_BINOMIAL
        low, high = _wilson(k, n, z)
        if odds:
            with np.errstate(divide="ignore"):
                low, high = low / (1 - low), high / (1 - high)
    else:
        method = CompartmentCONST.METHOD_POISSON_RATIO
        p_low, p_high = _wilson(k, k + n, z)
        with np.errstate(divide="ignore", invalid="ignore"):
            low, high = p_low / (1 - p_low), p_high / (1 - p_high)
        low[~(n > 0)] = high[~(n > 0)] = np.nan
    if method != CompartmentCONST.METHOD_POISSON and percent and not odds:
        low, high = low * 100, high * 100
    result = pd.DataFrame(
        {
            counts.sampleid_key: counts.samples,
            CompartmentCONST.INTERVAL_LOW: low,
            CompartmentCONST.INTERVAL_HIGH: high,
        }
    )
    result.attrs = {CompartmentCONST.INTERVAL_METHOD: method}
    return result


def is_share(counts: CompartmentCounts, numerator: Term, denominator: Term) -> bool:
    """Return whether every cell counted above the line is also counted below it.

    Such a ratio is a share of the denominator's cells, which :func:`count_ratio` can give
    as odds. A count over an area is never a share.

    Args:
        counts: The counts from :func:`~sidus.analysis.count_compartments`.
        numerator: The term counted above the line.
        denominator: The term counted below the line, or an area.

    Returns:
        Whether the numerator's cells are among the denominator's, checked cell by cell,
        so a named phenotype such as ``MANA`` = ``CD8 & MANApos_global`` over ``CD8``
        counts.

    Raises:
        CompartmentInputError: If a term is not a term, or a phenotype or compartment is
            unknown.
    """
    top, bottom = _split(numerator, "numerator"), _split(denominator, "denominator")
    if _is_area(bottom[0]):
        return False
    above, below = (
        counts.phenotype_mask(phenotypes) & counts.compartment_mask(compartment, buffer)
        for phenotypes, compartment, buffer in (top, bottom)
    )
    return not (above & ~below).any()


def _check_share(counts: CompartmentCounts, numerator: Term, denominator: Term) -> None:
    """Raise unless the ratio is a share of the denominator's cells, so it has odds."""
    if not is_share(counts, numerator, denominator):
        raise CompartmentInputError(
            CompartmentInputError.ODDS_NOT_SHARE,
            describe_term(numerator),
            describe_term(denominator),
        )


def _wilson(k: np.ndarray, n: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the Wilson score interval of ``k`` successes in ``n``, ``NaN`` for no trial."""
    with np.errstate(divide="ignore", invalid="ignore"):
        share = k / n
        middle = (k + z**2 / 2) / (n + z**2)
        half = z * np.sqrt(n * share * (1 - share) + z**2 / 4) / (n + z**2)
    low, high = np.clip(middle - half, 0, 1), np.clip(middle + half, 0, 1)
    low[~(n > 0)] = high[~(n > 0)] = np.nan
    return low, high


def _poisson_bounds(k: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact (Garwood) interval of a Poisson mean from one count ``k``."""
    alpha = 1 - level
    with np.errstate(invalid="ignore"):
        low = np.where(k > 0, chi2.ppf(alpha / 2, 2 * k) / 2, 0.0)
        high = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    low[np.isnan(k)] = np.nan
    return low, high
