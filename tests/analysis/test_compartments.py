"""Tests for the compartment counts and areas in `sidus.analysis.compartments`.

Every sample is a 100 px square of good tissue holding a tumor square from 25 to 75 px on
both axes, with cells on the midline at x = 10, 25, 30, 40, 50, 70, 90. A cell's distance
to the tumor is the gap to the nearest tumor edge, negative inside: 15, 0, -5, -15, -25,
-5, 15. At 0.5 um per pixel, a buffer of -5 um is -10 px, so the tumor at that buffer is
the cells at x = 40 and 50 and the 30 px square inside the tumor. The tests add a fixed
band, ``margin``, from -5 to 0 um.
"""

import math

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from sidus.analysis import count_compartments
from sidus.analysis._phenotypes import marker_bits
from sidus.analysis.compartments import Compartment, CompartmentCounts, signed_distance
from sidus.logging.exceptions import CompartmentInputError
from sidus.shared._constants import CompartmentCONST
from sidus.testing import CompartmentConfig, create_compartment_sdata
from sidus.tools import where

MPP = 0.5
PX2_TO_MM2 = MPP**2 / 1e6
AREA_ONLY_TISSUE = {"include": ["good tissue"]}
MARGIN = {"layer": "tumor", "min": -5, "max": 0}
AREA = "good tissue"
"""The analysis area's compartment, named after the good tissue layer."""
PLACES = (("tumor", -5), ("margin", 0), ("tumor", 0), ("stroma", 0), (AREA, 0))
"""Deep tumor, margin, tumor, stroma and good tissue, as (compartment, buffer)."""


def _counts(sdata, **kwargs) -> CompartmentCounts:
    kwargs.setdefault(
        "compartments", {**CompartmentCONST.DEFAULT_COMPARTMENTS, "margin": MARGIN}
    )
    kwargs.setdefault("analysis_area", AREA_ONLY_TISSUE)
    kwargs.setdefault("microns_per_pixel", MPP)
    return CompartmentCounts(sdata, tables="merged_mIF", **kwargs)


def _at_places(counts: CompartmentCounts, phenotypes="all_cells", sample: str = "s1") -> tuple:
    """Return the counts of ``phenotypes`` at each of ``PLACES``."""
    return tuple(counts.count(phenotypes, name, buffer)[sample] for name, buffer in PLACES)


def _areas_px2(counts: CompartmentCounts, sample: str = "s1") -> tuple:
    return tuple(counts.area(name, buffer)[sample] / PX2_TO_MM2 for name, buffer in PLACES)


class TestCompartment:
    """A compartment is an inside, an outside, a fixed band, or the whole area."""

    @pytest.mark.parametrize(
        ("config", "buffer", "expected"),
        [
            ({"layer": "tumor", "side": "inside"}, -100, (-math.inf, -100.0)),
            ({"layer": "tumor", "side": "outside"}, 50, (50.0, math.inf)),
            ({"layer": "tumor", "min": -100, "max": 0}, 0, (-100.0, 0.0)),
            ({"layer": "tumor", "min": 20}, 0, (20.0, math.inf)),
            ({}, 0, (-math.inf, math.inf)),
        ],
        ids=["inside", "outside", "band", "open-band", "whole"],
    )
    def test_bounds_follow_the_buffer_only_for_a_side(self, config, buffer, expected):
        """An inside ends at the buffer and an outside starts there; bands stay fixed."""
        compartment = Compartment.from_config("c", config)

        assert compartment.bounds(buffer) == expected
        assert compartment.takes_buffer == ("side" in config)

    @pytest.mark.parametrize(
        ("config", "fragment"),
        [
            ({"layer": "tumor", "side": "inside", "deep": 1}, "unknown keys"),
            ({"side": "inside"}, "without a 'layer'"),
            ({"layer": "tumor"}, "neither a 'side'"),
            ({"layer": "tumor", "side": "inside", "max": 0}, "together with 'min' or 'max'"),
            ({"layer": "tumor", "side": "within"}, "expected 'inside' or 'outside'"),
            ({"layer": "tumor", "max": "depth"}, "bounds are numbers"),
            ({"layer": "tumor", "min": 0, "max": 0}, "keeps no distance"),
        ],
        ids=[
            "unknown-key",
            "side-without-layer",
            "layer-alone",
            "side-and-bounds",
            "unknown-side",
            "named-bound",
            "empty-band",
        ],
    )
    def test_invalid_compartment_raises(self, config, fragment):
        """Each malformed definition raises with what is wrong."""
        with pytest.raises(CompartmentInputError, match=fragment):
            Compartment.from_config("bad", config)


class TestCompartmentCounts:
    """Counts and areas follow the same edges, sample by sample, at any buffer."""

    def test_counts_and_areas_match_hand_values(self, sdata_compartments):
        """Deep tumor, margin, tumor, stroma and whole slide, in cells and in px**2."""
        counts = _counts(sdata_compartments)

        assert _at_places(counts) == (2, 3, 5, 2, 7)
        assert _areas_px2(counts) == pytest.approx(
            (30**2, 50**2 - 30**2, 50**2, 100**2 - 50**2, 100**2)
        )

    @pytest.mark.parametrize(
        ("compartment", "buffer", "cells", "area_px2"),
        [
            ("tumor", -10, 1, 10**2),
            ("stroma", -5, 5, 100**2 - 30**2),
            ("stroma", 2.5, 2, 100**2 - (50**2 + 200 * 5 + math.pi * 5**2)),
        ],
        ids=["tumor-deeper", "stroma-reaching-in", "stroma-beyond-a-ring"],
    )
    def test_buffer_moves_counts_and_areas_together(
        self, sdata_compartments, compartment, buffer, cells, area_px2
    ):
        """-10 um keeps the cell at x = 50; an outward buffer leaves out a rounded ring."""
        counts = _counts(sdata_compartments)

        assert counts.count("all_cells", compartment, buffer)["s1"] == cells
        assert counts.area(compartment, buffer)["s1"] / PX2_TO_MM2 == pytest.approx(
            area_px2, rel=1e-3
        )

    @pytest.mark.parametrize("buffer", [-10, -5, 0, 5, 10])
    def test_inside_and_outside_split_the_analysis_area_at_any_buffer(
        self, sdata_compartments, buffer
    ):
        """Tumor plus stroma at one buffer is every cell and the whole analysis area."""
        counts = _counts(sdata_compartments)

        cells = counts.count([], "tumor", buffer) + counts.count([], "stroma", buffer)
        area = counts.area("tumor", buffer) + counts.area("stroma", buffer)

        assert cells.tolist() == counts.count([], AREA).tolist()
        np.testing.assert_allclose(area, counts.area(AREA))

    def test_tables_record_every_count_and_area_once(self, sdata_compartments):
        """Counting at a new buffer adds its rows once; asking again reuses them."""
        counts = _counts(sdata_compartments)
        rows = len(counts.counts)

        counts.count("all_cells", "tumor", -10)
        counts.count("all_cells", "tumor", -10)
        new = counts.counts[counts.counts["buffer_um"] == -10]

        assert len(counts.counts) == rows + 2
        assert new[["sampleid", "compartment", "phenotype", "count"]].values.tolist() == [
            ["s1", "tumor", "all_cells", 1],
            ["s2", "tumor", "all_cells", 1],
        ]
        assert counts.areas[counts.areas["buffer_um"] == -10]["compartment"].tolist() == [
            "tumor",
            "tumor",
        ]

    def test_masks_select_the_counted_rows(self, sdata_compartments):
        """The compartment mask at a buffer keeps the rows that buffer counts."""
        counts = _counts(sdata_compartments)

        mask = counts.compartment_mask("tumor", -5)

        assert mask.sum() == 4
        assert counts.phenotype_mask([]).all()

    def test_sample_without_the_layer_has_missing_counts_and_areas(self):
        """A sample with no tumor polygon has no tumor or stroma at any buffer."""
        counts = _counts(create_compartment_sdata(CompartmentConfig(without_tumor=("s2",))))

        for name, buffer in (("tumor", -5), ("tumor", 0), ("stroma", 10)):
            assert pd.isna(counts.count([], name, buffer)["s2"])
            assert np.isnan(counts.area(name, buffer)["s2"])
        assert counts.count([], AREA)["s2"] == 7
        assert counts.count([], "tumor")["s1"] == 5

    def test_excluded_layer_leaves_cells_and_area(self):
        """Excluding a 20 px strip at the left edge drops the cell at x = 10 and its area."""
        sdata = create_compartment_sdata(
            CompartmentConfig(extra_layers={"necrosis": (0, 0, 20, 100)})
        )
        area = {"include": ["good tissue"], "exclude": ["necrosis"]}

        counts = _counts(sdata, analysis_area=area)
        name = "good tissue without necrosis"

        assert counts.count([], name)["s1"] == 6
        assert counts.count([], "stroma")["s1"] == 1
        assert counts.area(name)["s1"] / PX2_TO_MM2 == pytest.approx(100**2 - 2000)
        assert counts.area("stroma")["s1"] / PX2_TO_MM2 == pytest.approx(100**2 - 2000 - 2500)

    def test_absent_included_layer_warns_and_is_left_out(self, sdata_compartments, caplog):
        """The default area includes the outline; samples without one use good tissue alone."""
        with caplog.at_level("WARNING", logger="sidus"):
            counts = _counts(sdata_compartments, analysis_area=None)

        assert "'outline' is absent from samples ['s1', 's2']" in caplog.text
        assert counts.count([], AREA)["s1"] == 7

    def test_absent_distance_column_is_computed_from_the_polygons(self):
        """Without distance columns, they are computed from the points and written."""
        sdata = create_compartment_sdata(CompartmentConfig(distance_columns=False))

        counts = _counts(sdata)

        np.testing.assert_allclose(
            sdata["merged_mIF"].obs["tdist"].to_numpy()[:7], [15, 0, -5, -15, -25, -5, 15]
        )
        assert "good_tissue_dist" in sdata["merged_mIF"].obs
        assert counts.count([], "tumor", -5)["s1"] == 2

    def test_default_compartments_are_tumor_stroma_and_the_analysis_area(
        self, sdata_compartments
    ):
        """Without a definition, the compartments are the tumor's inside and outside."""
        counts = CompartmentCounts(
            sdata_compartments, tables="merged_mIF", analysis_area=AREA_ONLY_TISSUE
        )

        assert list(counts.compartments) == [
            "tumor",
            "stroma",
            "regression",
            "outside regression",
            AREA,
        ]
        assert counts.definitions["compartments"] == {
            "tumor": {"layer": "tumor", "side": "inside", "takes_buffer": True},
            "stroma": {"layer": "tumor", "side": "outside", "takes_buffer": True},
            "regression": {"layer": "regression", "side": "inside", "takes_buffer": True},
            "outside regression": {
                "layer": "regression",
                "side": "outside",
                "takes_buffer": True,
            },
            AREA: {"takes_buffer": False},
        }

    def test_regression_compartments_count_inside_and_outside_its_polygon(self):
        """A regression strip from x = 0 to 35 holds the cells at 10, 25 and 30."""
        sdata = create_compartment_sdata(
            CompartmentConfig(extra_layers={"regression": (0, 0, 35, 100)})
        )

        counts = _counts(sdata, compartments=CompartmentCONST.DEFAULT_COMPARTMENTS)

        assert counts.count([], "regression")["s1"] == 3
        assert counts.count([], "regression", -5)["s1"] == 2
        assert counts.count([], "outside regression")["s1"] == 4
        assert counts.area("regression")["s1"] / PX2_TO_MM2 == pytest.approx(35 * 100)

    def test_samples_without_regression_have_no_regression_counts(self, sdata_compartments):
        """Without a regression polygon, both regression compartments are missing."""
        counts = _counts(
            sdata_compartments, compartments=CompartmentCONST.DEFAULT_COMPARTMENTS
        )

        assert counts.count([], "regression").isna().all()
        assert counts.count([], "outside regression", 10).isna().all()

    @pytest.mark.parametrize(
        ("extra_layers", "analysis_area", "expected"),
        [
            ({}, None, "good tissue"),
            ({"outline": (0, 0, 100, 100)}, None, "good tissue & outline"),
            (
                {"necrosis": (0, 0, 20, 100)},
                {"include": ["good tissue"], "exclude": ["necrosis", "regression"]},
                "good tissue without necrosis",
            ),
        ],
        ids=["outline-absent", "outline-present", "excluded-layer"],
    )
    def test_area_compartment_is_named_after_the_layers_held(
        self, extra_layers, analysis_area, expected
    ):
        """Only layers some sample holds name the area; an absent outline is left out."""
        sdata = create_compartment_sdata(CompartmentConfig(extra_layers=extra_layers))
        compartments = CompartmentCONST.DEFAULT_COMPARTMENTS

        counts = _counts(sdata, compartments=compartments, analysis_area=analysis_area)

        assert list(counts.compartments)[-1] == expected
        assert counts.compartments[expected].name == expected
        assert counts.definitions["analysis_area"]["name"] == expected

    def test_whole_area_under_another_key_keeps_its_name(self, sdata_compartments):
        """Only the ``analysis_area`` key is renamed; another ``{}`` keeps the name given."""
        counts = _counts(sdata_compartments, compartments={"everything": {}})

        assert list(counts.compartments) == ["everything"]
        assert counts.count([], "everything")["s1"] == 7

    def test_definitions_record_how_the_tables_were_built(self, sdata_compartments):
        """The definitions hold each compartment, the area, the pixel size and columns."""
        definitions = _counts(sdata_compartments).definitions

        assert definitions["compartments"]["margin"] == {
            "layer": "tumor",
            "min": -5.0,
            "max": 0.0,
            "takes_buffer": False,
        }
        assert definitions["analysis_area"] == {
            "include": ["good tissue"],
            "exclude": [],
            "name": "good tissue",
        }
        assert definitions["microns_per_pixel"] == MPP
        assert definitions["distance_columns"]["tumor"] == "tdist"

    @pytest.mark.parametrize(
        ("kwargs", "fragment"),
        [
            ({"microns_per_pixel": 0}, "must be positive"),
            ({"analysis_area": {"include": []}}, "includes no layer"),
            ({"analysis_area": {"keep": ["good tissue"]}}, "unknown keys"),
        ],
        ids=["pixel-size", "no-included-layer", "area-keys"],
    )
    def test_invalid_inputs_raise(self, sdata_compartments, kwargs, fragment):
        """A bad pixel size or analysis area raises."""
        with pytest.raises(CompartmentInputError, match=fragment):
            _counts(sdata_compartments, **kwargs)

    @pytest.mark.parametrize(
        ("phenotypes", "compartment", "buffer", "fragment"),
        [
            ([], AREA, 5, "'good tissue' takes no buffer"),
            ([], "margin", -5, "'margin' takes no buffer"),
            ([], "tumor", math.inf, "finite number"),
            ([], "tumor", "deep", "finite number"),
            ([], "core", 0, "'core' is not a compartment"),
            (["CD4"], "tumor", 0, "'CD4' is not a counted phenotype"),
        ],
        ids=[
            "analysis-area-buffer",
            "band-buffer",
            "infinite",
            "not-a-number",
            "unknown-compartment",
            "unknown-phenotype",
        ],
    )
    def test_count_refuses_what_it_cannot_count(
        self, sdata_compartments, phenotypes, compartment, buffer, fragment
    ):
        """Only an inside or outside takes a buffer; names must be counted."""
        with pytest.raises(CompartmentInputError, match=fragment):
            _counts(sdata_compartments).count(phenotypes, compartment, buffer)


class TestPhenotypeCounts:
    """Phenotypes count from lineage values, marker bits, true/false columns and combinations."""

    def test_base_names_read_lineage_then_markers_then_columns(self, phenotyped_sdata):
        """The lineage value wins ``CD8``; zero bits are left out; descriptions name sources."""
        counts = _counts(phenotyped_sdata(), phenotypes={"MANA": "MANApos_global & CD8"})

        assert list(counts.phenotypes) == [
            "all_cells",
            "CD8",
            "Other",
            "CXCL13",
            "IL7R",
            "MANApos_global",
            "MANA",
        ]
        assert counts.phenotypes["CD8"] == "phenotype == 'CD8'"
        assert counts.phenotypes["CXCL13"] == "exprphenotype & 256"
        assert counts.phenotypes["MANApos_global"] == "MANApos_global is true"

    def test_true_false_columns_count_only_once_used(self, phenotyped_sdata):
        """Unused true/false columns are left out; a column named alone is counted."""
        sdata = phenotyped_sdata()

        unused = _counts(sdata)
        alone = _counts(sdata, phenotypes=["MANApos_global"])

        assert "MANApos_global" not in unused.phenotypes
        assert list(alone.phenotypes)[-1] == "MANApos_global"

    def test_base_names_count_at_every_place(self, phenotyped_sdata):
        """Deep tumor, margin, tumor, stroma and whole-slide counts match the hand values."""
        counts = _counts(phenotyped_sdata(), phenotypes=["MANApos_global"])

        assert _at_places(counts, "CD8") == (2, 1, 3, 1, 4)
        assert _at_places(counts, "CXCL13") == (1, 2, 3, 1, 4)
        assert _at_places(counts, "IL7R") == (2, 0, 2, 0, 2)
        assert _at_places(counts, "MANApos_global") == (1, 1, 2, 0, 2)
        assert _at_places(counts, "CD8", "s2") == (2, 1, 3, 1, 4)

    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("CD8 & MANApos_global", (1, 1, 2, 0, 2)),
            ("CD8 & ~CXCL13", (1, 0, 1, 1, 2)),
            ("(CXCL13 | IL7R) & ~CD8", (0, 1, 1, 1, 2)),
            ("CXCL13 | IL7R & ~CD8", (1, 2, 3, 1, 4)),
        ],
        ids=["and", "and-not", "parentheses", "and-binds-tighter"],
    )
    def test_expressions_count_their_cells(self, phenotyped_sdata, expression, expected):
        """``&``, ``|``, ``~`` and parentheses combine base names; ``&`` binds before ``|``."""
        counts = _counts(phenotyped_sdata(), phenotypes={"combined": expression})

        assert _at_places(counts, "combined") == expected
        assert counts.phenotypes["combined"] == expression

    def test_several_phenotypes_must_all_hold(self, phenotyped_sdata):
        """Names given together count the cells holding all of them, in any order."""
        counts = _counts(phenotyped_sdata(), phenotypes={"MANA": "CD8 & MANApos_global"})

        together = counts.count(["MANApos_global", "CD8"], "tumor", -5)
        three = counts.count(["CD8", "CXCL13", "IL7R"], "tumor", -5)

        assert together.name == "CD8+ MANApos_global+"
        assert _at_places(counts, ["MANApos_global", "CD8"]) == _at_places(counts, "MANA")
        assert three["s1"] == 1
        assert (
            counts.count(["all_cells"], "tumor").tolist() == counts.count([], "tumor").tolist()
        )

    def test_combination_counts_join_the_table(self, phenotyped_sdata):
        """A combination's counts are named with ``+`` marks, such as ``CD8+ CXCL13+``."""
        counts = _counts(phenotyped_sdata())

        counts.count(["CXCL13", "CD8"], "tumor", -5)
        rows = counts.counts[counts.counts["phenotype"] == "CD8+ CXCL13+"]

        assert rows[["buffer_um", "count"]].values.tolist() == [[-5.0, 1], [-5.0, 1]]

    def test_negated_phenotypes_count_the_cells_without_them(self, phenotyped_sdata):
        """``~`` keeps cells lacking a phenotype: CD8 without CXCL13 is CD8 & ~CXCL13."""
        counts = _counts(phenotyped_sdata(), phenotypes={"expr": "CD8 & ~CXCL13"})

        negated = _at_places(counts, ["CD8", "~CXCL13"])
        alone = counts.count("~CXCL13", "tumor")

        assert negated == _at_places(counts, "expr") == (1, 0, 1, 1, 2)
        assert counts.count(["~CXCL13", "CD8"], "tumor").name == "CD8+ CXCL13-"
        assert alone.name == "CXCL13-"
        assert alone["s1"] == 2

    @pytest.mark.parametrize(
        ("phenotypes", "fragment"),
        [
            (["CD8", "~CD8"], "both held and not held"),
            (["~all_cells"], "'~all_cells' is not a counted phenotype"),
            (["~CD4"], "'~CD4' is not a counted phenotype"),
        ],
        ids=["contradiction", "negated-all-cells", "unknown-negated"],
    )
    def test_invalid_negations_raise(self, phenotyped_sdata, phenotypes, fragment):
        """A phenotype both held and not, or a negated unknown name, raises."""
        with pytest.raises(CompartmentInputError, match=fragment):
            _counts(phenotyped_sdata()).count(phenotypes, "tumor")

    def test_overlapping_places_add_up_for_every_phenotype(self, phenotyped_sdata):
        """Tumor is deep tumor plus margin, and the analysis area is tumor plus stroma."""
        counts = _counts(phenotyped_sdata(), phenotypes={"MANA": "CD8 & MANApos_global"})

        for phenotype in counts.phenotypes:
            deep, margin, tumor, stroma, whole = _at_places(counts, phenotype)
            assert tumor == deep + margin, phenotype
            assert whole == tumor + stroma, phenotype

    def test_sequence_names_each_expression_by_itself_and_predicates_are_used(
        self, phenotyped_sdata
    ):
        """A list names phenotypes by their expressions; a built predicate is masked as is."""
        sdata = phenotyped_sdata()

        listed = _counts(sdata, phenotypes=["CD8 & ~CXCL13"])
        built = _counts(sdata, phenotypes={"bits": where("exprphenotype", 256, "bitwise_and")})

        assert _at_places(listed, "CD8 & ~CXCL13") == (1, 0, 1, 1, 2)
        assert _at_places(built, "bits") == _at_places(built, "CXCL13")

    def test_deeper_buffer_recounts_phenotypes(self, phenotyped_sdata):
        """At -10 um only the cell at x = 50 is inside: CD8 and IL7R, not MANA."""
        counts = _counts(phenotyped_sdata(), phenotypes={"MANA": "CD8 & MANApos_global"})

        assert counts.count("CD8", "tumor", -10)["s1"] == 1
        assert counts.count("IL7R", "tumor", -10)["s1"] == 1
        assert counts.count("MANA", "tumor", -10)["s1"] == 0

    def test_sample_without_the_layer_has_missing_phenotype_counts(self, phenotyped_sdata):
        """Every phenotype is missing in the tumor compartments of a sample with no tumor."""
        counts = _counts(phenotyped_sdata(without_tumor=("s2",)))

        deep, _, tumor, stroma, whole = _at_places(counts, "CD8", "s2")

        assert pd.isna(deep)
        assert pd.isna(tumor)
        assert pd.isna(stroma)
        assert whole == 4

    def test_definitions_record_the_phenotypes(self, phenotyped_sdata):
        """The definitions hold every phenotype with its expression or source."""
        counts = _counts(phenotyped_sdata(), phenotypes={"MANA": "CD8 & MANApos_global"})

        assert counts.definitions["phenotypes"]["MANA"] == "CD8 & MANApos_global"
        assert counts.definitions["phenotypes"]["all_cells"] == "all cells"

    def test_naming_a_base_name_by_itself_is_allowed(self, phenotyped_sdata):
        """``{"CD8": "CD8"}`` repeats the base name and adds no phenotype."""
        counts = _counts(phenotyped_sdata(), phenotypes={"CD8": "CD8"})

        assert list(counts.phenotypes).count("CD8") == 1

    @pytest.mark.parametrize(
        ("phenotypes", "fragment"),
        [
            ({"bad": "CD8 &"}, "cannot be read"),
            ({"bad": "CD8 and MANApos_global"}, "is not a name or a combination"),
            ({"bad": "CD8 & 1"}, "is not a name or a combination"),
            ({"bad": "CD4 & CD8"}, r"uses \['CD4'\]"),
            ({"all_cells": "CD8"}, "is reserved"),
            ({"area": "CD8"}, "is reserved"),
            ({"CD8": "Other"}, "takes the name of a lineage value"),
            (["~CXCL13"], "cannot start with '~'"),
        ],
        ids=[
            "syntax",
            "python-and",
            "constant",
            "unknown-name",
            "reserved-all-cells",
            "reserved-area",
            "base-name",
            "negated-name",
        ],
    )
    def test_invalid_phenotypes_raise(self, phenotyped_sdata, phenotypes, fragment):
        """Unreadable expressions, unknown names, and reserved or base names raise."""
        with pytest.raises(CompartmentInputError, match=fragment):
            _counts(phenotyped_sdata(), phenotypes=phenotypes)

    def test_count_compartments_returns_the_counts(self, phenotyped_sdata):
        """The public function builds the same tables as the class."""
        sdata = phenotyped_sdata()
        compartments = {**CompartmentCONST.DEFAULT_COMPARTMENTS, "margin": MARGIN}

        result = count_compartments(
            sdata,
            {"MANA": "CD8 & MANApos_global"},
            tables="merged_mIF",
            compartments=compartments,
            analysis_area=AREA_ONLY_TISSUE,
        )

        assert isinstance(result, CompartmentCounts)
        pd.testing.assert_frame_equal(
            result.counts, _counts(sdata, phenotypes={"MANA": "CD8 & MANApos_global"}).counts
        )


@pytest.mark.parametrize(
    ("uns", "expected"),
    [
        ({"expr_bitvalues": {"CXCL13": 256}, "db_expr_cols": {"IL7R": 4}}, {"CXCL13": 256}),
        ({"expr_bitvalues": {}, "db_expr_cols": {"IL7R": 4}}, {"IL7R": 4}),
        ({"db_expr_cols": ["ccxcl13opal570"]}, {}),
        ({"db_expr_cols": {"IL7R": 4, "Other": 0}}, {"IL7R": 4}),
    ],
    ids=["bitvalues-first", "empty-bitvalues", "column-list", "zero-bit"],
)
def test_marker_bits_read_the_astropath_mapping(uns, expected):
    """Marker bits come from the first mapping of ``astropath_keys``; zero bits are left out."""
    sdata = create_compartment_sdata(CompartmentConfig(uns={"astropath_keys": uns}))

    assert marker_bits(sdata["merged_mIF"], None) == expected


def test_signed_distance_is_negative_inside():
    """Points inside a square are negative, on its edge zero, outside positive."""
    distance = signed_distance(box(0, 0, 10, 10), [5, 0, 12], [5, 5, 5])

    np.testing.assert_allclose(distance, [-5, 0, 2])
