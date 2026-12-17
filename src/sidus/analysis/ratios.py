"""Divide compartment counts by other counts or by areas, sample by sample.

A term of a ratio is ``(phenotypes, compartment)`` or ``(phenotypes, compartment, buffer)``.
The phenotypes are one name or several that must all hold, a ``~`` before one the cells
must not hold, ``all_cells`` or an empty sequence counting every cell; below the line, ``"area"`` divides by the compartment's area
instead. The buffer, in microns, moves the compartment layer's edge, negative inward.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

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


def ratio_label(numerator: Term, denominator: Term, *, percent: bool = True) -> str:
    """Return a ratio written out in words, with its unit.

    Args:
        numerator: The term counted above the line.
        denominator: The term counted below the line, or ``("area", compartment[,
            buffer])`` for a density.
        percent: Whether a ratio of counts is a percent rather than a fraction.

    Returns:
        A label such as ``"MANA in tumor (buffer -100 µm) / CD8 in tumor (buffer -100 µm)
        (%)"`` or ``"CD8 per mm² of tumor"``.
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
) -> pd.DataFrame:
    """Divide one count by another count or an area, sample by sample.

    A term is ``(phenotypes, compartment)`` or ``(phenotypes, compartment, buffer)``: the
    cells holding every phenotype given, in the compartment once its layer's edge is moved
    by the buffer in microns. A ratio of counts is a percent, or a fraction with
    ``percent=False``; a count over an area is a density in cells/mm². Each sample is
    flagged:

    - ``no_layer``: the sample lacks a compartment's layer or any analysis area, so a count
      or area is missing; the ratio is ``NaN``.
    - ``zero_denominator``: the denominator is zero after the pseudocount; the ratio is
      ``NaN``.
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

    Returns:
        One row per sample with the numerator count, the denominator count or area in mm²,
        the ratio, its unit, and its flag. The frame's ``attrs`` hold the two terms, each
        as (phenotypes named as in :attr:`~CompartmentCounts.counts`, compartment,
        buffer), and the ratio written out in words under ``label``.

    Raises:
        CompartmentInputError: If a term is not a term, the numerator is an area, a
            phenotype or compartment is unknown, a buffer cannot be used, or
            ``min_denominator`` or ``pseudocount`` is negative.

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
    """
    for name, value in (("min_denominator", min_denominator), ("pseudocount", pseudocount)):
        if value < 0:
            raise CompartmentInputError(CompartmentInputError.NEGATIVE_SETTING, name, value)
    top, bottom, numerator, denominator = _term_values(counts, numerator, denominator)
    density = denominator[0] == CompartmentCONST.AREA_NAME
    if density:
        unit = CompartmentCONST.UNIT_DENSITY
    else:
        unit = CompartmentCONST.UNIT_PERCENT if percent else CompartmentCONST.UNIT_FRACTION
    ratio, flag = _divide(
        top.to_numpy(dtype=float, na_value=np.nan),
        bottom.to_numpy(dtype=float, na_value=np.nan),
        pseudocount=pseudocount,
        min_denominator=None if density else min_denominator,
    )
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
        CompartmentCONST.NUMERATOR: numerator,
        CompartmentCONST.DENOMINATOR: denominator,
        CompartmentCONST.LABEL: ratio_label(numerator, denominator, percent=percent),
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
