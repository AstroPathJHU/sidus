"""Tests for the count ratios in `sidus.analysis.ratios`.

The phenotyped compartment counts (see ``phenotyped_counts``) at 0.5 um per pixel: with a
buffer of -5 um the tumor holds the cells at x = 40 and 50, two CD8 cells, one of them
MANA-like, in a 30 px square of 900 px**2 = 0.000225 mm**2. The fixed band ``margin``
holds the cells 0 to 5 um inside the tumor edge, none of them IL7R; ``beyond`` lies
outside the tissue.
"""

import numpy as np
import pandas as pd
import pytest

from sidus.analysis import count_ratio, describe_term, ratio_label
from sidus.logging.exceptions import CompartmentInputError

DEEP_MM2 = 30**2 * 0.5**2 / 1e6
DEEP = ("tumor", -5)


def test_count_ratio_is_a_percent_flagged_low_below_the_minimum(phenotyped_counts):
    """One of two deep CD8 cells is MANA-like: 50 %, low count below 50 cells."""
    ratio = count_ratio(phenotyped_counts(), ("MANA", *DEEP), ("CD8", *DEEP))

    assert list(ratio["sampleid"]) == ["s1", "s2"]
    assert list(ratio["numerator"]) == [1, 1]
    assert list(ratio["denominator"]) == [2, 2]
    np.testing.assert_allclose(ratio["ratio"], [50, 50])
    assert set(ratio["unit"]) == {"%"}
    assert set(ratio["flag"]) == {"low_count"}


def test_phenotypes_given_together_must_all_hold(phenotyped_counts):
    """CD8 and MANApos_global ticked together count the MANA cells."""
    counts = phenotyped_counts()

    together = count_ratio(counts, (["CD8", "MANApos_global"], *DEEP), ("CD8", *DEEP))
    named = count_ratio(counts, ("MANA", *DEEP), ("CD8", *DEEP))

    pd.testing.assert_series_equal(together["ratio"], named["ratio"])
    assert together.attrs["numerator"] == ("CD8+ MANApos_global+", "tumor", -5.0)


def test_empty_phenotypes_count_all_cells(phenotyped_counts):
    """No phenotype, or ``all_cells``, is every cell: 2 CD8 of 2 deep cells."""
    counts = phenotyped_counts()

    empty = count_ratio(counts, ("CD8", *DEEP), ([], *DEEP))
    named = count_ratio(counts, ("CD8", *DEEP), ("all_cells", *DEEP))

    np.testing.assert_allclose(empty["ratio"], [100, 100])
    pd.testing.assert_frame_equal(empty, named)


def test_two_part_terms_use_the_drawn_edges(phenotyped_counts):
    """Without a buffer a term counts at buffer 0: 3 of 5 tumor cells are CD8."""
    ratio = count_ratio(phenotyped_counts(), ("CD8", "tumor"), ("all_cells", "tumor"))

    np.testing.assert_allclose(ratio["ratio"], [60, 60])
    assert ratio.attrs["denominator"] == ("all_cells", "tumor", 0.0)


def test_fraction_and_minimum_change_the_unit_and_the_flag(phenotyped_counts):
    """``percent=False`` gives a fraction; a minimum of 2 makes two cells enough."""
    ratio = count_ratio(
        phenotyped_counts(), ("MANA", *DEEP), ("CD8", *DEEP), min_denominator=2, percent=False
    )

    np.testing.assert_allclose(ratio["ratio"], [0.5, 0.5])
    assert set(ratio["unit"]) == {"fraction"}
    assert set(ratio["flag"]) == {"ok"}


def test_zero_denominator_is_missing_unless_a_pseudocount_lifts_it(phenotyped_counts):
    """No IL7R cell lies in the margin; a pseudocount of 1 gives (1 + 1) / (0 + 1)."""
    counts = phenotyped_counts()
    terms = (("CD8", "margin"), ("IL7R", "margin"))

    plain = count_ratio(counts, *terms)
    lifted = count_ratio(counts, *terms, pseudocount=1)

    assert plain["ratio"].isna().all()
    assert set(plain["flag"]) == {"zero_denominator"}
    np.testing.assert_allclose(lifted["ratio"], [200, 200])
    assert set(lifted["flag"]) == {"low_count"}


def test_sample_without_the_layer_is_flagged_no_layer(phenotyped_counts):
    """A sample with no tumor polygon has no tumor ratio, whatever the other sample has."""
    ratio = count_ratio(
        phenotyped_counts(without_tumor=("s2",)), ("MANA", *DEEP), ("CD8", *DEEP)
    )

    assert list(ratio["flag"]) == ["low_count", "no_layer"]
    assert np.isnan(ratio["ratio"].iloc[1])
    assert pd.isna(ratio["denominator"].iloc[1])


def test_area_denominator_gives_cells_per_mm2_without_the_pseudocount(phenotyped_counts):
    """Two deep CD8 cells over 0.000225 mm**2; the pseudocount adds to the count only."""
    counts = phenotyped_counts()

    density = count_ratio(counts, ("CD8", *DEEP), ("area", *DEEP))
    lifted = count_ratio(counts, ("CD8", *DEEP), ("area", *DEEP), pseudocount=1)

    np.testing.assert_allclose(density["ratio"], [2 / DEEP_MM2] * 2)
    np.testing.assert_allclose(density["denominator"], [DEEP_MM2] * 2)
    np.testing.assert_allclose(lifted["ratio"], [3 / DEEP_MM2] * 2)
    assert set(density["unit"]) == {"cells/mm²"}
    assert set(density["flag"]) == {"ok"}


def test_empty_area_is_a_zero_denominator(phenotyped_counts):
    """A band beyond the tissue has no area, so its density is missing."""
    ratio = count_ratio(phenotyped_counts(), ("all_cells", "beyond"), ("area", "beyond"))

    assert set(ratio["flag"]) == {"zero_denominator"}
    assert ratio["ratio"].isna().all()


def test_deeper_buffer_changes_the_ratio(phenotyped_counts):
    """At -10 um the one deep CD8 cell is not MANA-like: 0 %."""
    ratio = count_ratio(phenotyped_counts(), ("MANA", "tumor", -10), ("CD8", "tumor", -10))

    np.testing.assert_allclose(ratio["ratio"], [0, 0])


def test_attrs_hold_the_terms_and_the_label(phenotyped_counts):
    """The result names its terms, as counted, and the ratio in words."""
    ratio = count_ratio(phenotyped_counts(), ("MANA", *DEEP), ("CD8", "good tissue"))

    assert ratio.attrs == {
        "numerator": ("MANA", "tumor", -5.0),
        "denominator": ("CD8", "good tissue", 0.0),
        "label": "MANA in tumor (buffer -5 µm) / CD8 in good tissue (%)",
    }


@pytest.mark.parametrize(
    ("numerator", "denominator", "percent", "expected"),
    [
        (
            ("all_cells", "tumor"),
            ("CD8", "stroma", 50),
            False,
            "all cells in tumor / CD8 in stroma (buffer +50 µm) (fraction)",
        ),
        (
            ("CD8", "tumor", -100),
            ("area", "tumor", -100),
            True,
            "CD8 per mm² of tumor (buffer -100 µm)",
        ),
        (
            (["CD8", "MANApos_global"], "tumor", -100),
            ("area", "good tissue"),
            True,
            "CD8+ MANApos_global+ in tumor (buffer -100 µm) per mm² of good tissue",
        ),
        (([], "tumor"), ("CD8", "tumor"), True, "all cells in tumor / CD8 in tumor (%)"),
        (
            (["CD8", "~CXCL13"], "tumor"),
            ("CD8", "tumor"),
            True,
            "CD8+ CXCL13- in tumor / CD8 in tumor (%)",
        ),
    ],
    ids=["fraction-with-buffer", "density", "density-elsewhere", "all-cells", "negated"],
)
def test_ratio_label_writes_the_ratio_in_words(numerator, denominator, percent, expected):
    """Underscores become spaces, buffers show their sign, combinations join with ``&``."""
    assert ratio_label(numerator, denominator, percent=percent) == expected


def test_describe_term_names_an_area():
    """An area term reads as the area of its place."""
    assert describe_term(("area", "tumor", -100)) == "area of tumor (buffer -100 µm)"


@pytest.mark.parametrize(
    ("numerator", "denominator", "kwargs", "fragment"),
    [
        ("MANA", ("CD8", "tumor"), {}, "must be \\(phenotypes, compartment\\)"),
        (
            ("CD8", "tumor", 0, 1),
            ("CD8", "tumor"),
            {},
            "must be \\(phenotypes, compartment\\)",
        ),
        (("CD4", "tumor"), ("CD8", "tumor"), {}, "'CD4' is not a counted phenotype"),
        (("area", "tumor"), ("CD8", "tumor"), {}, "Only the denominator can be an area"),
        (("CD8", "core"), ("CD8", "tumor"), {}, "'core' is not a compartment"),
        (("CD8", "tumor"), ("CD8", "good tissue", -5), {}, "takes no buffer"),
        (("CD8", "tumor"), ("CD8", "tumor"), {"pseudocount": -1}, "must not be negative"),
        (("CD8", "tumor"), ("CD8", "tumor"), {"min_denominator": -1}, "must not be negative"),
    ],
    ids=[
        "not-a-term",
        "too-long",
        "unknown-phenotype",
        "area-numerator",
        "unknown-compartment",
        "analysis-area-buffer",
        "negative-pseudocount",
        "negative-minimum",
    ],
)
def test_invalid_ratio_raises(phenotyped_counts, numerator, denominator, kwargs, fragment):
    """Terms must be countable; area only divides; settings are not negative."""
    with pytest.raises(CompartmentInputError, match=fragment):
        count_ratio(phenotyped_counts(), numerator, denominator, **kwargs)
