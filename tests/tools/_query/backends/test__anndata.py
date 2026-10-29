"""Behavior tests for the AnnData query backend: what compiles and what it computes."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from anndata import acc

from sidus.logging.exceptions import CompileError, CompileLookUpError
from sidus.tools._query import agg, and_, col, not_, or_, select, where
from sidus.tools._query._expr import Select
from sidus.tools._query._types import ReadShape
from sidus.tools._query.backends._anndata import AnnDataEngine


class TestWhereEvaluation:
    """Comparisons lower to masks over the addressed column; a missing value satisfies none."""

    @pytest.mark.parametrize(
        ("op", "value", "expected"),
        [
            pytest.param("eq", 2, [False, True, False, False], id="eq"),
            pytest.param("ne", 2, [True, False, True, True], id="ne"),
            pytest.param("gt", 2, [False, False, True, True], id="gt"),
            pytest.param("ge", 2, [False, True, True, True], id="ge"),
            pytest.param("lt", 2, [True, False, False, False], id="lt"),
            pytest.param("le", 2, [True, True, False, False], id="le"),
            pytest.param("in", [1, 3], [True, False, True, False], id="in"),
            pytest.param("not_in", [1, 3], [False, True, False, True], id="not_in"),
            pytest.param("in", [], [False] * 4, id="in-empty"),
            pytest.param("not_in", [], [True] * 4, id="not_in-empty"),
            pytest.param("between", [1, 2], [True, True, False, False], id="between"),
            pytest.param(None, None, [True] * 4, id="noop"),
        ],
    )
    def test_operator_yields_its_mask_when_compared(self, adata, op, value, expected):
        """Each supported operator lowers to the mask it names; a no-op is all ``True``."""
        out = AnnDataEngine(adata).execute(where("score", value, op))
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_bits_test_nonzero_when_compared_bitwise(self, adata):
        """``& 1`` selects odd values and ``| 1`` is nonzero everywhere, in both containers."""
        engine = AnnDataEngine(adata)
        for field in ("score", "var2"):
            anded = np.asarray(engine.execute(where(field, 1, "&")))
            np.testing.assert_array_equal(anded, [True, False, True, False], strict=True)
            ored = np.asarray(engine.execute(where(field, 1, "|")))
            np.testing.assert_array_equal(ored, [True] * 4, strict=True)

    @pytest.mark.parametrize(
        ("left", "right", "op", "expected"),
        [
            ((col, "score"), (col, "score2"), "gt", [True, False, True, False]),
            ((col, "score"), (agg, "score", "mean"), "gt", [False, False, True, True]),
            ((agg, "score", "mean"), (col, "score"), "lt", [False, False, True, True]),
        ],
        ids=["two-columns", "scalar-right", "scalar-left-not-reversed"],
    )
    def test_right_side_compares_elementwise_when_flat(self, adata, left, right, op, expected):
        """A compiled right side compares element-wise against the left column's read."""
        plan = where(left[0](*left[1:]), right[0](*right[1:]), op)
        out = AnnDataEngine(adata).execute(plan)
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("right", "op", "expected"),
        [
            ((col, "score"), "ge", [[None], [None, None], [True, True, None], []]),
            ((agg, "score", "mean"), "gt", [[None], [None, None], [True, True, None], []]),
            ((col, "awk:c"), "gt", [[None], [None, None], [False, None, None], []]),
        ],
        ids=["flat-into-ragged", "scalar-into-ragged", "ragged-vs-ragged"],
    )
    def test_sides_compare_elementwise_when_ragged(self, adata_awkward, right, op, expected):
        """A flat, scalar, or ragged right side compares element-wise; missing stays missing."""
        plan = where("awk:a", right[0](*right[1:]), op)
        compiled = AnnDataEngine(adata_awkward).compile(plan)
        assert compiled.shape is ReadShape.RAGGED
        assert ak.to_list(compiled(adata_awkward)) == expected

    def test_pair_takes_broadest_shape_and_key_when_right_is_wider(self, adata_awkward):
        """A flat left broadcasts over a matrix or ragged right side, which keys the pair."""
        engine = AnnDataEngine(adata_awkward)
        spanning = engine.compile(where("score2", col(), "<"))
        assert spanning.shape is ReadShape.SPANNING
        expected = [[False, False, True], [True] * 3, [True] * 3, [True] * 3]
        np.testing.assert_array_equal(spanning(adata_awkward), expected)
        ragged = engine.compile(where("score2", col("awk:a"), "eq"))
        assert (ragged.shape, ragged.column_key) == (ReadShape.RAGGED, "awk:a")

    @pytest.mark.parametrize(
        ("field", "op", "value", "field_kind", "value_kind"),
        [
            pytest.param("awk:a", "in", [1, "1"], "numeric", "string", id="ragged-int-mixed"),
            pytest.param("awk:x", "eq", 0, "string", "numeric", id="ragged-str-eq-number"),
            pytest.param("score", "eq", "x", "numeric", "string", id="flat-int-eq-string"),
            pytest.param("group", "eq", 1, "string", "numeric", id="flat-category-eq-number"),
        ],
    )
    def test_literal_is_refused_at_compile_when_its_kind_mismatches_the_field(
        self, adata_awkward, field, op, value, field_kind, value_kind
    ):
        """A literal whose kind disagrees with the field's kind is refused before any read."""
        match = rf"{field!r} holds {field_kind} values .* the {value_kind} value"
        with pytest.raises(CompileError, match=match):
            AnnDataEngine(adata_awkward).compile(where(field, value, op))

    def test_object_column_and_index_compare_by_value_when_named(self, adata):
        """An object column has no kind to check; a named index compares like a column."""
        adata.obs["o"] = pd.Series([1, 2, 3, 4], index=adata.obs_names, dtype=object)
        adata.obs.index.name = "obs_id"
        engine = AnnDataEngine(adata)
        out = engine.execute(where("o", 1, "eq"))
        np.testing.assert_array_equal(np.asarray(out), [True, False, False, False])
        index_mask = engine.execute(where("obs_id", "obs3"))
        assert type(index_mask) is type(engine.execute(where("score", 3)))
        np.testing.assert_array_equal(index_mask, [False, False, True, False])

    @pytest.mark.parametrize(
        ("op", "expected", "negated"),
        [
            ("eq", [True, False, False, True], [False, False, True, False]),
            ("ne", [False, False, True, False], [True, False, False, True]),
            ("not_in", [False, False, True, False], [True, False, False, True]),
        ],
        ids=["eq", "ne", "not_in"],
    )
    def test_nothing_selects_a_row_when_missing(self, adata_missing, op, expected, negated):
        """Row 1 is missing, so no comparison nor its negation selects it, as a plain mask."""
        engine = AnnDataEngine(adata_missing)
        predicate = where("m", adata_missing.obs["m"].iloc[0], op)
        out = engine.select_masks(select(where=predicate))
        inverted = engine.select_masks(select(where=not_(predicate)))
        assert (type(out), type(inverted)) == (np.ndarray, np.ndarray)
        np.testing.assert_array_equal(out, expected, strict=True)
        np.testing.assert_array_equal(inverted, negated, strict=True)

    @pytest.mark.parametrize(
        ("clause", "expected"),
        [
            (("awk:y", ["i", "g"], "in"), [[True], [None, True], [False, None, None], []]),
            (("awk:c", [8, 9], "in"), [[None], [None, False], [True, None, True], []]),
            (("awk:c", [8, 9], "not_in"), [[None], [None, True], [False, None, False], []]),
            (("awk:y", ["j"], "not_in"), [[True], [None, True], [True, None, None], []]),
            (("full:a", [2, 5], "in"), [[False], [True, False], [False, True, False], []]),
            (("full:a", None, None), [[True], [True, True], [True, True, True], []]),
            (("awk:y", [], "in"), [[False], [None, False], [False, None, None], []]),
        ],
        ids=["str-in", "num-in", "num-not-in", "str-not-in", "no-missing", "noop", "empty-in"],
    )
    def test_membership_is_elementwise_when_ragged(self, adata_awkward, clause, expected):
        """Membership and no-op filters are element-wise; a missing element stays missing."""
        assert ak.to_list(AnnDataEngine(adata_awkward).execute(where(*clause))) == expected

    def test_a_nan_is_missing_throughout_when_a_ragged_float_field_is_read(self, nan_ragged):
        """A stored ``NaN`` is missing to comparison, selection, reduction, and pairing alike."""
        nan_ragged.obs["m"] = [1.0, 1.0, np.nan, 1.0]
        engine = AnnDataEngine(nan_ragged)
        differs = engine.execute(where("f:v", 1.0, "ne"))
        assert ak.to_list(differs) == [[False, None], [None], [True], []]
        pairwise = engine.execute(where("f:v", col("m"), "ne"))
        assert ak.to_list(pairwise) == [[False, None], [None], [None], []]
        selected = engine.select_data(select(column="f:v", where=where("f:v", 1.0, "ne")))
        assert ak.to_list(selected) == [[], [], [2.0], []]
        mean = engine.execute(agg("f:v", "mean"))
        np.testing.assert_array_equal(mean, [1.0, np.nan, 2.0, np.nan], strict=True)


class TestLogicalEvaluation:
    """Connectives combine masks three-valued, broadcasting flat ones into ragged and 2-D."""

    def test_masks_combine_three_valued_when_a_connective_is_applied(self, adata):
        """Flat masks, pinned feature's included, combine two or three valued if missing."""
        adata.obs["m"] = [1.0, np.nan, 3.0, 1.0]
        engine = AnnDataEngine(adata)
        both = and_(where("group", ["A"]), where("score", 2, "gt"))
        np.testing.assert_array_equal(engine.execute(both), [False, False, True, False])
        either = or_(where("group", ["C"]), where("score", 1, "eq"))
        np.testing.assert_array_equal(engine.execute(either), [True, False, False, True])
        inverted = not_(where("group", ["A"]))
        np.testing.assert_array_equal(engine.execute(inverted), [False, True, False, True])
        feature = and_(where("score", 1, "gt"), where("var2", 4, "gt"))  # pinned on var
        np.testing.assert_array_equal(engine.execute(feature), [False, False, True, True])
        # row 1's missing ``m`` stays missing under ``not`` unless a ``False`` decides the ``and``
        missing = select(where=not_(and_(where("m", 1.0, "eq"), where("score", 2, "ge"))))
        np.testing.assert_array_equal(engine.select_masks(missing), [True, False, True, False])
        decided = select(where=not_(and_(where("m", 1.0, "eq"), where("score", 2, "gt"))))
        np.testing.assert_array_equal(engine.select_masks(decided), [True, True, True, False])

    @pytest.mark.parametrize(
        ("combine", "values", "expected"),
        [
            (and_, (5, 9), [[None], [None, False], [False, None, None], []]),
            (and_, (4, 8), [[None], [None, False], [True, False, False], []]),
            (or_, (5, 9), [[None], [None, None], [False, True, True], []]),
        ],
        ids=["and-different-elements", "and-one-element-both", "or-different-elements"],
    )
    def test_elements_combine_three_valued_when_ragged(
        self, adata_awkward, combine, values, expected
    ):
        """Connectives are element-wise and Kleene: a deciding side outweighs a missing one."""
        plan = combine(where("awk:a", values[0], "eq"), where("awk:c", values[1], "eq"))
        assert ak.to_list(AnnDataEngine(adata_awkward).execute(plan)) == expected

    def test_ragged_mask_inverts_and_joins_when_beside_ragged_or_flat(self, adata_awkward):
        """``not`` keeps missing missing; a flat operand broadcasts, never missing, and decides."""
        engine = AnnDataEngine(adata_awkward)
        is_5 = where("awk:a", 5, "eq")
        inverted = engine.execute(not_(is_5))
        assert ak.to_list(inverted) == [[None], [None, None], [True, False, None], []]
        same_key = engine.execute(and_(is_5, where("awk:a", 4, "eq")))
        assert ak.to_list(same_key) == [[None], [None, None], [False, False, None], []]
        anded = engine.compile(and_(is_5, where("group", ["A"])))
        expected_data = (ReadShape.RAGGED, "awk:a", "obs")
        assert (anded.shape, anded.column_key, anded.axis) == expected_data
        expected = [[None], [False, False], [False, True, None], []]
        assert ak.to_list(anded(adata_awkward)) == expected
        ored = engine.execute(or_(where("awk:a", 4, "eq"), where("score", 2, "le")))
        assert ak.to_list(ored) == [[True], [True, True], [True, False, None], []]

    def test_predicates_combine_elementwise_when_their_layouts_match(self, adata_awkward):
        """Two obsm names sharing a layout combine element-wise; different layouts are refused."""
        adata_awkward.obsm["other"] = ak.Array([[{"a": 5}] * n for n in (1, 2, 3, 0)])
        plan = and_(where("awk:a", 5, "eq"), where("other:a", 5, "eq"))
        out = AnnDataEngine(adata_awkward).execute(plan)
        assert ak.to_list(out) == [[None], [None, None], [False, True, None], []]
        #
        adata_awkward.obsm["other"] = ak.Array([[{"a": v}] for v in (1, 5, 5, 3)])
        with pytest.raises(CompileError, match="different sources"):
            AnnDataEngine(adata_awkward).execute(plan)

    def test_operands_are_refused_naming_both_when_they_cannot_align(self, wide):
        """A comparison and a connective refuse the same pairs, the connective naming both."""
        engine, matrix, ragged = AnnDataEngine(wide), col(), col("awk:a")
        pairs = ((col("X_pca"), matrix), (ragged, col("regular:a")), (ragged, matrix))
        for left, right in pairs:
            with pytest.raises(CompileError, match="incompatible outputs"):
                engine.execute(where(left, right, "eq"))
        is_5, layer = where("awk:a", 5, "eq"), where(matrix, 4, ">")
        with pytest.raises(CompileError, match=r"sources \('awk:a' and A\.X\)"):
            engine.execute(and_(is_5, layer))
        with pytest.raises(CompileError, match=r"sources \('awk:a' and A\.X\)"):
            engine.execute(or_(where("group", "A"), is_5, layer))
        with pytest.raises(CompileError, match=r"sources \('awk:a' and A\.obsm\['X_pca'\]\)"):
            engine.compile(and_(is_5, where("X_pca", 2, ">")))
        with pytest.raises(CompileError, match=r"sources \(A\.obsm\['X_pca'\] and A\.X\)"):
            engine.execute(or_(layer, where("X_pca", 2, ">")))

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            pytest.param(("awk:a", "awk:c"), "awk:a", id="a-then-c"),
            pytest.param(("awk:c", "awk:a"), "awk:c", id="c-then-a"),
            pytest.param(("score", "awk:a"), "awk:a", id="flat-then-ragged"),
        ],
    )
    def test_key_follows_operand_order_when_ragged(self, adata_awkward, fields, expected):
        """The key is the first ragged operand's, whatever a flat operand's place."""
        plan = and_(where(fields[0], 5, "eq"), where(fields[1], 9, "eq"))
        assert AnnDataEngine(adata_awkward).compile(plan).column_key == expected

    def test_pairing_is_refused_when_operands_align_to_different_axes(self, both_axes):
        """An obs read has no row to pair with a ``varm`` read, reduced or not, in any node."""
        engine = AnnDataEngine(both_axes)
        loadings = where("loadings", 1, ">")
        with pytest.raises(CompileError, match="different axes"):
            engine.compile(where("score", col("loadings"), "<"))
        with pytest.raises(CompileError, match="different axes"):
            engine.compile(and_(where("score", 1, ">"), loadings))
        with pytest.raises(CompileError, match=r"different axes \(obs and var\)"):
            engine.compile(or_(agg(loadings, "any"), where("score", 1, ">")))

    @pytest.mark.parametrize(
        ("left", "expected"),
        [
            pytest.param(("awk:a", 5, "eq"), ReadShape.RAGGED, id="ragged"),
            pytest.param(("X_pca", 2, "gt"), ReadShape.WIDE, id="wide"),
            pytest.param(("score", 1, "gt"), ReadShape.FLAT, id="flat"),
            pytest.param((None, 5, "gt"), ReadShape.SPANNING, id="spanning"),
        ],
    )
    def test_combination_takes_broadest_shape_when_flat_anded(self, wide, left, expected):
        """A flat mask anded with another takes its shape; a reduction of it is flat."""
        combination = and_(where(*left), where("group", "A"))
        assert AnnDataEngine(wide).compile(combination).shape is expected
        assert AnnDataEngine(wide).compile(agg(combination, "any")).shape is ReadShape.FLAT

    @pytest.mark.parametrize(
        ("axis", "right", "expected", "reduced"),
        [
            ("obs", ("group", "A"), [0] * 6 + [1] * 3 + [0] * 3, [0, 0, 1, 0]),
            ("var", ("feature_type", "rna"), [0] * 6 + [1, 0, 1] * 2, [1, 0, 1]),
        ],
        ids=["obs", "var"],
    )
    def test_flat_mask_broadcasts_along_query_axis_when_matrix_anded(
        self, adata, axis, right, expected, reduced
    ):
        """A flat mask anded with a layer mask covers its whole row or column."""
        mask = and_(where(col(layer_name="normalized"), 105, ">"), where(*right))
        engine = AnnDataEngine(adata, axis=axis)
        np.testing.assert_array_equal(engine.execute(mask), np.reshape(expected, (4, 3)))
        np.testing.assert_array_equal(engine.execute(agg(mask, "any")), reduced)

    def test_reduced_mask_broadcasts_across_matrix_when_combined_or_compared(self, both_axes):
        """A read reduced onto ``var``, or to a scalar, applies to every entry of the matrix."""
        engine = AnnDataEngine(both_axes)
        reduced = agg(where("loadings", 1, ">"), "any")
        expected = [[False, True, True]] * 2 + [[True] * 3] * 2
        for mask in (or_(where(col(), 5, ">"), reduced), or_(reduced, where(col(), 5, ">"))):
            np.testing.assert_array_equal(engine.execute(mask), expected)
        total = engine.compile(agg("loadings", "sum"))
        expected_data = (ReadShape.FLAT, "var", "computed")
        assert (total.shape, total.axis, total.return_type) == expected_data
        compared = where(col(), agg("loadings", "sum"), ">")
        expected = [[False] * 3, [True, False, False], [True, True, False], [True] * 3]
        np.testing.assert_array_equal(engine.execute(compared), expected)
        scalar = and_(where(col(), 4, ">"), agg(where("score", 2, ">"), "any"))
        expected = [[False] * 3, [False, False, True], [True] * 3, [True] * 3]
        np.testing.assert_array_equal(engine.execute(scalar), expected)


class TestAggEvaluation:
    """Reductions collapse a dimension, skip missing values, and fill an empty row's identity."""

    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            pytest.param("mean", 2.5, id="mean"),
            pytest.param("any", True, id="any"),
            pytest.param("all", True, id="all"),
            pytest.param("sum", 10, id="sum"),
            pytest.param("count", 4, id="count"),
            pytest.param("min", 1, id="min"),
            pytest.param("max", 4, id="max"),
        ],
    )
    def test_column_collapses_to_a_scalar_when_reduced(self, adata, op, expected):
        """A reduction over a flat column collapses it entirely, so the artifact has no axis."""
        compiled = AnnDataEngine(adata).compile(agg("score", op))
        assert compiled(adata) == expected
        assert (compiled.return_type, compiled.axis) == ("scalar", None)

    @pytest.mark.parametrize(
        ("axis", "build", "fields", "op", "expected"),
        [
            ("obs", where, {"value": 5, "operator": ">"}, "any", [False, False, True, True]),
            ("var", where, {"value": 5, "operator": ">"}, "all", [False, False, False]),
            ("obs", col, {}, "sum", [3, 12, 21, 30]),
            ("var", col, {}, "count", [4, 4, 4]),
            ("obs", col, {}, "min", [0, 3, 6, 9]),
            ("var", col, {}, "max", [9, 10, 11]),
        ],
        ids=["any-obs", "all-var", "sum-obs", "count-var", "min-obs", "max-var"],
    )
    def test_layer_collapses_onto_the_query_axis_when_reduced(
        self, adata, axis, build, fields, op, expected
    ):
        """A whole-layer read or predicate reduces along the other axis, keeping its dtype."""
        layer = build(layer_name="X", **fields)
        compiled = AnnDataEngine(adata, axis=axis).compile(agg(layer, op))
        assert compiled.axis == axis
        np.testing.assert_array_equal(np.asarray(compiled(adata)), expected, strict=True)

    def test_scalar_predicate_is_refused_as_a_mask_when_it_compares_a_reduction(self, adata):
        """A scalar comparison or reduction is no mask, alone or anded."""
        engine = AnnDataEngine(adata)
        predicate = where(agg("score", "mean"), 2, "gt")
        assert engine.compile(predicate).return_type == "scalar"
        assert engine.compile(and_(predicate, predicate)).return_type == "scalar"
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.compile(select(column="score", where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.compile(select(column="score", where=agg("score", "mean")))

    @pytest.mark.parametrize(
        ("build", "fields", "op", "expected", "return_type"),
        [
            (where, {"value": 2, "operator": ">"}, "any", [False, True, True, True], "values"),
            (col, {}, "mean", [0.5, 2.5, 4.5, 6.5], "computed"),
        ],
        ids=["any", "mean"],
    )
    def test_each_row_reduces_onto_obs_when_a_wide_store_reduces(
        self, wide, build, fields, op, expected, return_type
    ):
        """``X_pca`` is ``arange(8).reshape(4, 2)``; each cell reduces over its two columns."""
        compiled = AnnDataEngine(wide).compile(agg(build("X_pca", **fields), op))
        expected_data = (ReadShape.FLAT, "obs", return_type)
        assert (compiled.shape, compiled.axis, compiled.return_type) == expected_data
        np.testing.assert_array_equal(compiled(wide), expected, strict=True)

    def test_flat_read_reduces_present_values_and_takes_the_identity_when_none(self, adata):
        """``NaN`` is skipped; a column hidden throughout takes the identity, dtype kept."""
        masked = AnnDataEngine(adata).select_table(select(where=where(col(), 10, ">")))
        masked.obs["m"] = [1.0, np.nan, 3.0, 1.0]
        engine = AnnDataEngine(masked)
        assert engine.execute(agg("m", "mean")) == pytest.approx(5 / 3)
        assert engine.execute(agg("m", "count")) == 3
        mean, total = engine.execute(agg("var2", "mean")), engine.execute(agg("var2", "sum"))
        assert np.isnan(mean)
        assert not np.ma.isMaskedArray(mean)
        assert (total, np.asarray(total).dtype.kind) == (0, "i")
        for op in ("any", "all"):
            out = engine.execute(agg(where("var2", 0, ">"), op))
            assert (out, np.asarray(out).dtype.kind) == (False, "b")

    @pytest.mark.parametrize(
        ("build", "fields", "op", "expected"),
        [
            (col, {}, "sum", [0.0, 209.0, 321.0, 330.0]),
            (col, {}, "count", [0, 2, 3, 3]),
            (col, {}, "mean", [np.nan, 104.5, 107.0, 110.0]),
            (col, {}, "min", [np.nan, 104.0, 106.0, 109.0]),
            (col, {}, "max", [np.nan, 105.0, 108.0, 111.0]),
            (where, {"value": 4, "operator": ">"}, "any", [False, True, True, True]),
            (where, {"value": 4, "operator": ">"}, "all", [False, True, True, True]),
        ],
        ids=["sum", "count", "mean", "min", "max", "any", "all"],
    )
    def test_row_skips_nan_and_takes_identity_when_layer_reduces(
        self, nan_layer, build, fields, op, expected
    ):
        """A ``NaN`` is skipped; a row holding only ``NaN`` takes the identity, plain and typed."""
        layer = build(layer_name="normalized", **fields)
        out = AnnDataEngine(nan_layer).execute(agg(layer, op))
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, expected, strict=True)

    @pytest.mark.parametrize(
        ("op", "predicate", "expected"),
        [
            ("any", ("awk:a", 5, "eq"), [False, False, True, False]),
            ("all", ("awk:a", 5, "eq"), [False, False, False, False]),
            ("all", ("awk:a", 0, "ge"), [False, False, True, False]),
        ],
        ids=["any", "all", "all-skips-a-missing-element"],
    )
    def test_mask_flattens_onto_obs_when_ragged(self, adata_awkward, op, predicate, expected):
        """A row with no present value reduces to ``False``; a missing element is skipped."""
        compiled = AnnDataEngine(adata_awkward).compile(agg(where(*predicate), op))
        expected_data = (ReadShape.FLAT, "obs", "values")
        assert (compiled.shape, compiled.axis, compiled.return_type) == expected_data
        out = compiled(adata_awkward)
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, expected, strict=True)

    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            ("sum", [0, 0, 9, 0]),
            ("count", [0, 0, 2, 0]),
            ("mean", [np.nan, np.nan, 4.5, np.nan]),
            ("min", [np.nan, np.nan, 4.0, np.nan]),
            ("max", [np.nan, np.nan, 5.0, np.nan]),
        ],
        ids=["sum", "count", "mean", "min", "max"],
    )
    def test_row_reduces_present_or_identity_when_ragged(self, adata_awkward, op, expected):
        """Rows 0-1 are all missing, row 2 mixes ``4, 5`` with a ``None``, row 3 is empty."""
        compiled = AnnDataEngine(adata_awkward).compile(agg("awk:a", op))
        expected_data = (ReadShape.FLAT, "obs", "computed")
        assert (compiled.shape, compiled.axis, compiled.return_type) == expected_data
        out = compiled(adata_awkward)
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, expected, strict=True)

    def test_reduced_mask_filters_flat_and_broadcasts_when_beside_ragged(self, adata_awkward):
        """A reduced predicate is flat; beside a ragged one it broadcasts, never missing."""
        engine = AnnDataEngine(adata_awkward)
        reduced = agg(where("awk:a", 5, "eq"), "any")
        flat = select(column="group", where=and_(reduced, where("group", "A")))
        assert engine.compile(flat.where).shape is ReadShape.FLAT
        np.testing.assert_array_equal(engine.select_masks(flat), [False, False, True, False])
        np.testing.assert_array_equal(np.asarray(engine.select_data(flat)), ["A"])
        compiled = engine.compile(and_(reduced, where("awk:c", 9, "eq")))
        assert compiled.shape is ReadShape.RAGGED
        expected = [[False], [False, False], [False, None, True], []]
        assert ak.to_list(compiled(adata_awkward)) == expected

    def test_grain_survives_only_when_a_ragged_read_reduces(self, adata, adata_awkward):
        """A flat or 2-D reduction clears the grain; a ragged one stays row-aligned and keeps it."""
        compiled = AnnDataEngine(adata).compile(agg("score", "mean", instance_key="cell_id"))
        assert compiled.instance_key is None
        layer = col(layer_name="normalized", instance_key="cell_id")
        assert AnnDataEngine(adata).compile(agg(layer, "any")).instance_key is None
        ragged = where(col("awk:a", instance_key="cell_id"), 5, "eq")
        compiled = AnnDataEngine(adata_awkward).compile(agg(ragged, "any"))
        assert compiled.instance_key == "cell_id"


class TestSelectEvaluation:
    """A plan projects its columns, filtered by a mask whose shape and axis must reach them."""

    def test_filter_keeps_categories_and_leaves_the_source_untouched(self, adata):
        """A filtered categorical keeps its categories, and the source column is untouched."""
        out = AnnDataEngine(adata).select_data(select(column="group", where={"group": "A"}))
        assert (list(out), list(out.categories)) == (["A", "A"], ["A", "B", "C"])
        assert list(adata.obs["group"]) == ["A", "B", "A", "C"]

    def test_matrix_is_projected_when_no_column_is_named(self, adata):
        """An empty plan returns the matrix; a filter-only plan cuts it along the query axis."""
        engine, matrix = AnnDataEngine(adata), np.arange(12).reshape(4, 3)
        np.testing.assert_array_equal(engine.execute(Select()), matrix)
        np.testing.assert_array_equal(engine.execute(Select(column=col())), matrix)
        obs = engine.select_data(select(where={"group": "A"}))
        np.testing.assert_array_equal(obs, [[0, 1, 2], [6, 7, 8]])
        plan = select(where={"feature_type": "rna"})
        var = AnnDataEngine(adata, axis="var").select_data(plan)
        np.testing.assert_array_equal(var, [[0, 2], [3, 5], [6, 8], [9, 11]])

    @pytest.mark.parametrize(
        ("axis", "column", "predicate", "expected"),
        [
            ("obs", {"field": "score", "agg": "mean"}, {"group": "A"}, 2.0),
            ("obs", {"layer_name": "X", "agg": "mean"}, {"group": "A"}, [1.0, 7.0]),
            ("var", {"layer_name": "X", "agg": "mean"}, {"feature_type": "rna"}, [4.5, 6.5]),
        ],
        ids=["scalar-of-a-flat-column", "matrix-onto-obs", "matrix-onto-var"],
    )
    def test_reduction_summarizes_kept_rows_when_filtered(
        self, adata, axis, column, predicate, expected
    ):
        """A flat filter restricts the relation before a projected reduction reads it."""
        plan = select(column=column, where=predicate)
        np.testing.assert_allclose(AnnDataEngine(adata, axis=axis).select_data(plan), expected)

    def test_spanning_mask_masks_a_matrix_and_is_refused_otherwise(self, adata_awkward):
        """A layer mask masks a matrix in shape; a flat, scalar, or ragged pairing is refused."""
        engine = AnnDataEngine(adata_awkward)
        spanning = where(col(), 5, ">")
        hidden = [[True] * 3] * 2 + [[False] * 3] * 2
        out = engine.select_data(select(where=spanning))
        assert np.ma.getmaskarray(out).tolist() == hidden
        assert out.compressed().tolist() == [6, 7, 8, 9, 10, 11]
        out = engine.select_data(select(column=col(layer_name="normalized"), where=spanning))
        assert np.ma.getmaskarray(out).tolist() == hidden
        assert out.compressed().tolist() == [106, 107, 108, 109, 110, 111]
        with pytest.raises(CompileError, match="the mask reads spanning"):
            engine.compile(select(column="score", where=spanning))
        with pytest.raises(CompileError, match="mask of an incompatible shape"):
            engine.compile(select(column=agg("score", "mean"), where=spanning))
        with pytest.raises(CompileError, match="the mask reads ragged 'awk:a'"):
            engine.select_data(select(where=where("awk:a", 5, "eq")))

    def test_select_is_refused_when_it_groups(self, adata):
        """A ``groupby`` is refused even when nothing is projected."""
        with pytest.raises(NotImplementedError, match="groupby"):
            AnnDataEngine(adata).select_data(Select(groupby=(col("group"),)))

    def test_one_frame_returns_when_several_columns_project(self, adata):
        """A frame is keyed by source row, keeps repeats and a named index, and seats scalars."""
        adata.obs.index.name = "obs_id"
        engine = AnnDataEngine(adata)
        out = engine.execute(select(column=["group", "score"]))
        assert isinstance(out, pd.DataFrame)
        assert (list(out.columns), out.index.tolist()) == (["group", "score"], [0, 1, 2, 3])
        values = (["A", "B", "A", "C"], [1, 2, 3, 4])
        assert (out["group"].tolist(), out["score"].tolist()) == values
        out = engine.execute(select(column=["obs_id", "score"], where=where("score", 3, ">=")))
        assert (out["obs_id"].tolist(), out["score"].tolist()) == (["obs3", "obs4"], [3, 4])
        assert out.index.tolist() == [2, 3]
        twice = engine.execute(select(column=["score", "score"]))
        np.testing.assert_array_equal(np.asarray(twice), [[1, 1], [2, 2], [3, 3], [4, 4]])
        plan = select(column=[agg("score", "mean").alias("m"), agg("score", "any").alias("a")])
        out = engine.execute(plan)
        assert list(out.columns) == ["m", "a"]
        assert (out["m"].tolist(), out["a"].tolist()) == ([2.5], [True])

    def test_output_is_labeled_when_aliased(self, wide):
        """An alias names a flat read's series and a frame's column, and leaves a 2-D read bare."""
        engine = AnnDataEngine(wide)
        assert engine.compile(col("group").alias("g")).label == "g"
        plan = select(column=col("score").alias("s"), where=where("score", 2, ">="))
        out = engine.execute(plan)
        assert isinstance(out, pd.Series)
        assert (out.name, out.tolist()) == ("s", [2, 3, 4])
        plan = select(column=agg(col(layer_name="normalized"), "sum").alias("t"))
        total = engine.execute(plan)
        assert (total.name, total.tolist()) == ("t", [303, 312, 321, 330])
        frame = engine.execute(select(column=[col("group").alias("phenotype"), col("score")]))
        assert list(frame.columns) == ["phenotype", "score"]
        assert isinstance(engine.execute(select(column=col("X_pca").alias("pca"))), np.ndarray)

    def test_hidden_entry_never_matches_when_a_masked_layer_is_compared(self, adata):
        """Rows an earlier subset hid compare ``False``, under ``not`` too, as a plain mask."""
        hidden = select(where=where(col(layer_name="normalized"), 105, ">"))
        engine = AnnDataEngine(AnnDataEngine(adata).select_table(hidden))
        layer = col(layer_name="normalized")
        for predicate in (where(layer, 200, "<"), not_(where(layer, 0, "<"))):
            out = engine.select_masks(select(where=predicate))
            assert isinstance(out, np.ndarray)
            np.testing.assert_array_equal(out, [[False] * 3] * 2 + [[True] * 3] * 2)
        out = engine.select_data(select(column=layer, where=where(layer, 110, "<")))
        assert out.compressed().tolist() == [106, 107, 108, 109]
        hidden = [[True] * 3] * 2 + [[False] * 3, [False, True, True]]
        assert np.ma.getmaskarray(out).tolist() == hidden

    def test_mask_keeps_shape_and_data_keeps_elements_when_ragged(self, adata_awkward):
        """The mask form keeps its shape beside a flat projection; the data form keeps elements."""
        engine = AnnDataEngine(adata_awkward)
        ragged = select(column="score", where=where("awk:a", 5, "eq"))
        expected = [[None], [None, None], [False, True, None], []]
        assert ak.to_list(engine.select_masks(ragged)) == expected
        spanning = select(column="score", where=where(col(), 5, ">"))
        assert engine.select_masks(spanning).tolist() == [[False] * 3] * 2 + [[True] * 3] * 2
        plan = select(column=col("awk:a").alias("a"), where=where("awk:a", 5, "eq"))
        out = engine.select_data(plan)
        assert isinstance(out, ak.Array)
        assert ak.to_list(out) == [[], [], [5], []]

    def test_store_is_masked_in_shape_when_the_plan_projects_it(self, wide):
        """The data form masks failing elements and the mask form is 2-D, on either side."""
        engine = AnnDataEngine(wide)
        hidden = [[True, True], [True, False], [False, False], [False, False]]
        for mask in (where("X_pca", 2, ">"), where("score", col("X_pca"), "<")):
            plan = select(column="X_pca", where=mask)
            assert engine.compile(mask).column_key == acc.A.obsm["X_pca"]
            out = engine.select_data(plan)
            assert np.ma.getmaskarray(out).tolist() == hidden
            assert out.compressed().tolist() == [3, 4, 5, 6, 7]
            assert (~engine.select_masks(plan)).tolist() == hidden
        assert not np.ma.isMaskedArray(wide.obsm["X_pca"])

    @pytest.mark.parametrize(
        ("column", "name"),
        [(None, "'X'"), ("score", "'score'"), ("X_umap", "'X_umap'")],
        ids=["nothing-projected", "flat-column", "another-store"],
    )
    def test_data_form_is_refused_when_the_store_is_not_projected(self, wide, column, name):
        """Only a projection of ``X_pca`` has a shape for its mask; the mask stands alone."""
        plan = select(column=column, where=where("X_pca", 2, ">"))
        with pytest.raises(CompileError, match=rf"Cannot filter {name} .*mask reads wide"):
            AnnDataEngine(wide).select_data(plan)
        hidden = [[True, True], [True, False], [False, False], [False, False]]
        assert (~AnnDataEngine(wide).select_masks(plan)).tolist() == hidden

    @pytest.mark.parametrize(
        ("axis", "column", "plan_where", "bound"),
        [
            ("var", {"field": "awk:a"}, {"gene_id": "ENSG1"}, "obs"),
            ("var", {"field": "X_pca"}, {"gene_id": "ENSG1"}, "obs"),
            ("obs", {"field": "loadings"}, {"score": 2}, "var"),
        ],
        ids=["ragged", "wide", "varm"],
    )
    def test_data_form_is_refused_when_a_projection_is_bound_to_the_other_axis(
        self, both_axes, axis, column, plan_where, bound
    ):
        """A query-axis filter cannot cut a store bound to the other axis."""
        plan = select(column=column, where=plan_where)
        match = rf"not reach the projection '{column['field']}'.*the '{bound}' axis"
        with pytest.raises(CompileError, match=match):
            AnnDataEngine(both_axes, axis=axis).select_data(plan)

    def test_other_axis_store_is_whole_or_restricted_when_no_filter_applies(self, both_axes):
        """A no-op filter returns the whole store; a restriction alone cuts its rows."""
        engine = AnnDataEngine(both_axes, axis="var")
        noop = select(column="awk:a", where={"gene_id": None})
        assert ak.to_list(engine.select_data(noop)) == [[None], [None, None], [4, 5, None], []]
        cut = engine.on_sampleid(select(column="X_pca"), "test")
        assert engine.select_data(cut).tolist() == [[0, 1], [2, 3]]

    def test_matrix_and_varm_cut_when_a_var_filter_applies(self, both_axes):
        """A read spanning both axes or bound to ``var`` is reached by a ``var`` filter."""
        engine = AnnDataEngine(both_axes, axis="var")
        kept = where("gene_id", ["ENSG1", "ENSG2"], "in")
        matrix = engine.select_data(select(where=kept))
        np.testing.assert_array_equal(matrix, [[0, 2], [3, 5], [6, 8], [9, 11]])
        loadings = engine.select_data(select(column="loadings", where=kept))
        np.testing.assert_array_equal(loadings, [[0, 1], [4, 5]])


class TestAnnDataEngine:
    """The engine compiles once, and restricts a plan by sample, region, and the other axis."""

    def test_artifact_runs_on_any_table_when_the_schema_is_shared(self, adata, adata_awkward):
        """A compiled predicate carries its axis and shape and runs on any table sharing them."""
        compiled = AnnDataEngine(adata).compile(where("group", ["A"]))
        expected_data = ("obs", ReadShape.FLAT, "values")
        assert (compiled.axis, compiled.shape, compiled.return_type) == expected_data
        for table in (adata, adata_awkward):
            np.testing.assert_array_equal(
                np.asarray(compiled(table)), [True, False, True, False]
            )

    @pytest.mark.parametrize(
        ("method", "value", "column"),
        [("on_sampleid", "test", "sampleid"), ("on_region", "test_shapes", "regions")],
        ids=["sample", "region"],
    )
    def test_plan_is_restricted_when_key_carried(self, two_samples, method, value, column):
        """The sample or region filter is anded onto the plan's own, or is the whole filter."""
        restrict = getattr(AnnDataEngine(two_samples), method)
        plan = select(column="score", where=where("score", 1, ">"))
        assert restrict(plan, value).where == plan.where & where(column, value)
        assert restrict(select(column="score"), value).where == where(column, value)

    def test_plan_passes_through_and_warns_when_sample_not_carried(self, adata, caplog):
        """An uncarried sample stands down and names itself in the sidus log."""
        plan = select(column="score")
        with caplog.at_level("WARNING", logger="sidus"):
            assert AnnDataEngine(adata).on_sampleid(plan, "absent") == plan
        assert "Sample 'absent' is not among the values of the sample column" in caplog.text

    @pytest.mark.parametrize(
        ("drop", "sampleid", "filters"),
        [([], None, None), (["sampleid"], "test", None), ([], "test", {"sampleid": "other"})],
        ids=["no-sample", "no-sample-column", "sample-filtered"],
    )
    def test_plan_unchanged_when_no_sample_applies(self, adata, drop, sampleid, filters):
        """No sample, no sample column, or the plan's own sample filter leaves the plan be."""
        adata.obs = adata.obs.drop(columns=drop)
        plan = select(column="score", where=filters)
        assert AnnDataEngine(adata).on_sampleid(plan, sampleid) == plan

    @pytest.mark.parametrize(
        ("drop", "region", "filters"),
        [
            (["spatialdata_attrs"], "test_shapes", None),
            ([], "absent_shapes", None),
            ([], None, None),
            ([], "test_shapes", {"regions": "other_shapes"}),
        ],
        ids=["no-region-key", "region-not-declared", "no-region", "region-filtered"],
    )
    def test_plan_unchanged_when_no_region_applies(self, two_samples, drop, region, filters):
        """No region key, an undeclared region, or a user's region filter leaves the plan be."""
        for key in drop:
            del two_samples.uns[key]
        plan = select(column="score", where=filters)
        assert AnnDataEngine(two_samples).on_region(plan, region) == plan

    @pytest.mark.parametrize(
        ("method", "value"),
        [("on_sampleid", "test"), ("on_region", "test_shapes")],
        ids=["sample", "region"],
    )
    def test_every_form_reads_kept_rows_when_restricted(self, two_samples, method, value):
        """The matrix and copy hold the kept rows and the mask stays ``var``-length."""
        engine = AnnDataEngine(two_samples, axis="var")
        plan = getattr(engine, method)(select(where=where("feature_type", "rna")), value)
        table = engine.select_table(plan)
        np.testing.assert_array_equal(engine.select_data(plan), [[0, 2], [3, 5]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, True])
        np.testing.assert_array_equal(table.X, [[0, 2], [3, 5]])
        assert list(table.obs["sampleid"].cat.categories) == ["test"]

    def test_other_axis_conjunct_cuts_the_relation_when_anded_onto_the_plan(self, both_axes):
        """A frame predicate or a reduced store predicate of the other axis restricts every form."""
        engine = AnnDataEngine(both_axes)
        kept = where("gene_id", ["ENSG1", "ENSG2"], "in")
        named = engine.select_data(select(where=where("score", 1, ">") & kept))
        np.testing.assert_array_equal(named, [[3, 5], [6, 8], [9, 11]])
        plan = select(where=where("score", 1, ">") & agg(where("loadings", 1, ">"), "any"))
        np.testing.assert_array_equal(engine.select_data(plan), [[4, 5], [7, 8], [10, 11]])
        np.testing.assert_array_equal(engine.select_masks(plan), [False, True, True, True])
        assert list(engine.select_table(plan).var_names) == ["var2", "var3"]
        engine = AnnDataEngine(both_axes, axis="var")
        plan = select(where=agg(where("awk:a", 5, "eq"), "any") & where("gene_id", "ENSG1"))
        np.testing.assert_array_equal(engine.select_data(plan), [[6]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, False])
        assert list(engine.select_table(plan).obs_names) == ["obs3"]

    def test_dense_mask_covers_only_kept_rows_when_restricted(self, both_axes):
        """A spanning or wide mask covers only the rows a sample or var restriction keeps."""
        engine = AnnDataEngine(both_axes, axis="var")
        plan = engine.on_sampleid(select(where=where(col(), 2, ">")), "test")
        np.testing.assert_array_equal(engine.select_masks(plan), [[False] * 3, [True] * 3])
        kept = where("gene_id", ["ENSG1", "ENSG2"], "in")
        out = AnnDataEngine(both_axes).select_masks(
            select(where=where("loadings", 1, ">") & kept)
        )
        np.testing.assert_array_equal(out, [[False, False], [True, True]])

    @pytest.mark.parametrize(
        ("axis", "filters", "sampleid"),
        [
            pytest.param("obs", {"feature_type": "rna"}, None, id="obs-var-meta"),
            pytest.param("var", {"score": 2}, None, id="var-obs-meta"),
            pytest.param("var", None, "test", id="var-sample"),
        ],
    )
    def test_mask_is_none_when_only_restricting(self, two_samples, axis, filters, sampleid):
        """A filter consumed whole as a restriction leaves nothing to mask on the query axis."""
        engine = AnnDataEngine(two_samples, axis=axis)
        plan = select(where=filters)
        plan = plan if sampleid is None else engine.on_sampleid(plan, sampleid)
        assert engine.select_masks(plan) is None

    def test_conjunct_is_refused_when_it_mixes_both_axes(self, adata):
        """A conjunct reading ``var`` and ``obs`` columns together compiles, and fails, as is."""
        plan = select(where=where("feature_type", "rna") | where("score", 1, ">"))
        with pytest.raises(CompileLookUpError):
            AnnDataEngine(adata).select_data(plan)
