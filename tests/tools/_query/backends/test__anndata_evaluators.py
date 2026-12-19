"""Behavior tests for the AnnData evaluators: what a compiled plan computes."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from anndata import acc

from sidus.logging.exceptions import CompileError
from sidus.testing import AnnDataConfig, create_anndata, refuse_densify
from sidus.tools._query import agg, alias, and_, col, groupby, not_, or_, select, where
from sidus.tools._query._expr import GroupBy, Select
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
        ("right", "expected"),
        [
            ((col, "score2"), [True, False, True, False]),
            ((agg, "score", "mean"), [False, False, True, True]),
        ],
        ids=["two-columns", "scalar-right"],
    )
    def test_right_side_compares_elementwise_when_flat(self, adata, right, expected):
        """A compiled right side compares element-wise against the left column's read."""
        out = AnnDataEngine(adata).execute(where("score", right[0](*right[1:]), "gt"))
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("dtypes", "left", "right", "equal", "less"),
        [
            (("Int64",), [2**53, 5, None], [2**53 + 1, 5, 7], [0, 1, 0], [1, 0, 0]),
            (("UInt64",), [2**53, 5, None], [2**53 + 1, 5, 7], [0, 1, 0], [1, 0, 0]),
            (
                ("Int64", "UInt64"),
                [2**63 - 1, -1, None],
                [2**63, 2**64 - 1, 7],
                [0] * 3,
                [1, 1, 0],
            ),
            (("boolean",), [False, True, None], [True, True, False], [0, 1, 0], [1, 0, 0]),
        ],
        ids=["Int64", "UInt64", "Int64-vs-UInt64", "boolean"],
    )
    def test_two_columns_compare_exactly_when_nullable(self, dtypes, left, right, equal, less):
        """Nullable values compare in their own dtype; a missing entry selects nothing."""
        table = create_anndata(AnnDataConfig(count=3))
        table.obs["a"] = pd.array(left, dtype=dtypes[0])
        table.obs["b"] = pd.array(right, dtype=dtypes[-1])
        engine = AnnDataEngine(table)
        for op, expected in (("eq", equal), ("lt", less)):
            out = np.asarray(engine.execute(where("a", col("b"), op)))
            np.testing.assert_array_equal(out, np.array(expected, dtype=bool), strict=True)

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
        """A flat, scalar, or ragged side compares element-wise; missing stays missing."""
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
        "clause",
        [("awk:a", [1, "1"], "in"), ("awk:x", 0), ("score", "x"), ("group", 1)],
        ids=["ragged-int-mixed", "ragged-str-eq-int", "flat-int-eq-str", "category-eq-int"],
    )
    def test_literal_is_refused_when_kind_mismatches(self, adata_awkward, clause):
        """A literal whose kind disagrees with the field's kind is refused before any read."""
        with pytest.raises(CompileError, match="cannot be compared with the"):
            AnnDataEngine(adata_awkward).compile(where(*clause))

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

    def test_nothing_selects_a_row_when_missing(self, adata_missing):
        """Row 1 is missing, so neither ``ne`` nor its negation selects it, as a plain mask."""
        engine = AnnDataEngine(adata_missing)
        predicate = where("m", adata_missing.obs["m"].iloc[0], "ne")
        out = engine.select_masks(select(where=predicate))
        inverted = engine.select_masks(select(where=not_(predicate)))
        assert (type(out), type(inverted)) == (np.ndarray, np.ndarray)
        np.testing.assert_array_equal(out, [False, False, True, False], strict=True)
        np.testing.assert_array_equal(inverted, [True, False, False, True], strict=True)

    @pytest.mark.parametrize(
        ("clause", "expected"),
        [
            (("awk:y", ["i", "g"], "in"), [[True], [None, True], [False, None, None], []]),
            (("awk:c", [8, 9], "in"), [[None], [None, False], [True, None, True], []]),
            (("awk:c", [8, 9], "not_in"), [[None], [None, True], [False, None, False], []]),
            (("full:a", None, None), [[True], [True, True], [True, True, True], []]),
            (("awk:y", [], "in"), [[False], [None, False], [False, None, None], []]),
        ],
        ids=["str-in", "num-in", "num-not-in", "noop", "empty-in"],
    )
    def test_membership_is_elementwise_when_ragged(self, adata_awkward, clause, expected):
        """Membership and no-op filters are element-wise; a missing element stays missing."""
        assert ak.to_list(AnnDataEngine(adata_awkward).execute(where(*clause))) == expected

    def test_a_nan_is_missing_throughout_when_a_ragged_float_field_is_read(self, nan_ragged):
        """A stored ``NaN`` is missing to comparison, selection, reduction, and pairing."""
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

    def test_hidden_entry_never_matches_when_a_masked_layer_is_compared(self, adata):
        """A masked entry compares ``False``, under ``not`` too, in a plain mask."""
        layer = adata.layers["normalized"]
        adata.layers["normalized"] = np.ma.masked_array(layer, mask=layer <= 105)
        engine, normalized = AnnDataEngine(adata), col(layer_name="normalized")
        for predicate in (where(normalized, 200, "<"), not_(where(normalized, 0, "<"))):
            out = engine.select_masks(select(where=predicate))
            assert isinstance(out, np.ndarray)
            np.testing.assert_array_equal(out, [[False] * 3] * 2 + [[True] * 3] * 2)
        out = engine.select_data(select(column=normalized, where=where(normalized, 110, "<")))
        assert out.compressed().tolist() == [106, 107, 108, 109]
        hidden = [[True] * 3] * 2 + [[False] * 3, [False, True, True]]
        assert np.ma.getmaskarray(out).tolist() == hidden


class TestLogicalEvaluation:
    """Connectives combine masks three-valued, broadcasting flat ones into ragged and 2-D."""

    def test_masks_combine_three_valued_when_a_connective_is_applied(self, adata):
        """Flat masks, one pinned on a ``var`` feature too, combine under Kleene logic."""
        adata.obs["m"] = [1.0, np.nan, 3.0, 1.0]
        engine = AnnDataEngine(adata)
        both = and_(where("group", ["A"]), where("score", 2, "gt"))
        np.testing.assert_array_equal(engine.execute(both), [False, False, True, False])
        either = or_(where("group", ["C"]), where("score", 1, "eq"))
        np.testing.assert_array_equal(engine.execute(either), [True, False, False, True])
        inverted = not_(where("group", ["A"]))
        np.testing.assert_array_equal(engine.execute(inverted), [False, True, False, True])
        feature = and_(where("score", 1, "gt"), where("var2", 4, "gt"))
        np.testing.assert_array_equal(engine.execute(feature), [False, False, True, True])
        missing = select(where=not_(and_(where("m", 1.0, "eq"), where("score", 2, "ge"))))
        np.testing.assert_array_equal(engine.select_masks(missing), [True, False, True, False])
        decided = select(where=not_(and_(where("m", 1.0, "eq"), where("score", 2, "gt"))))
        np.testing.assert_array_equal(engine.select_masks(decided), [True, True, True, False])

    def test_ragged_masks_combine_kleene_when_beside_ragged_or_flat(self, adata_awkward):
        """Ragged masks combine Kleene; a flat one broadcasts; unaligned stores are refused."""
        adata_awkward.obsm["other"] = ak.Array([[{"a": 5}] * n for n in (1, 2, 3, 0)])
        adata_awkward.obsm["moved"] = ak.Array([[{"a": v}] for v in (1, 5, 5, 3)])
        engine = AnnDataEngine(adata_awkward)
        is_5, is_9 = where("awk:a", 5, "eq"), where("awk:c", 9, "eq")
        anded = engine.execute(and_(is_5, is_9))
        assert ak.to_list(anded) == [[None], [None, False], [False, None, None], []]
        ored = engine.execute(or_(is_5, is_9))
        assert ak.to_list(ored) == [[None], [None, None], [False, True, True], []]
        both = engine.execute(and_(where("awk:a", 4, "eq"), where("awk:c", 8, "eq")))
        assert ak.to_list(both) == [[None], [None, False], [True, False, False], []]
        inverted = engine.execute(not_(is_5))
        assert ak.to_list(inverted) == [[None], [None, None], [True, False, None], []]
        anded = engine.execute(and_(is_5, where("group", ["A"])))
        assert ak.to_list(anded) == [[None], [False, False], [False, True, None], []]
        ored = engine.execute(or_(where("awk:a", 4, "eq"), where("score", 2, "le")))
        assert ak.to_list(ored) == [[True], [True, True], [True, False, None], []]
        other = engine.execute(and_(is_5, where("other:a", 5, "eq")))
        assert ak.to_list(other) == [[None], [None, None], [False, True, None], []]
        with pytest.raises(CompileError, match="different sources"):
            engine.execute(and_(is_5, where("moved:a", 5, "eq")))

    def test_operands_are_refused_when_they_cannot_align(self, both_axes):
        """Comparisons and connectives refuse operands of other layouts or other axes."""
        engine, matrix, ragged = AnnDataEngine(both_axes), col(), col("awk:a")
        pairs = ((col("X_pca"), matrix), (ragged, col("regular:a")), (ragged, matrix))
        for left, right in pairs:
            with pytest.raises(CompileError, match="incompatible outputs"):
                engine.execute(where(left, right, "eq"))
        is_5, layer = where("awk:a", 5, "eq"), where(matrix, 4, ">")
        with pytest.raises(CompileError, match="different sources"):
            engine.execute(and_(is_5, layer))
        with pytest.raises(CompileError, match="different sources"):
            engine.compile(and_(is_5, where("X_pca", 2, ">")))
        with pytest.raises(CompileError, match="different sources"):
            engine.execute(or_(layer, where("X_pca", 2, ">")))
        loadings = where("loadings", 1, ">")
        with pytest.raises(CompileError, match="different axes"):
            engine.compile(where("score", col("loadings"), "<"))
        with pytest.raises(CompileError, match="different axes"):
            engine.compile(and_(where("score", 1, ">"), loadings))
        with pytest.raises(CompileError, match="different axes"):
            engine.compile(or_(agg(loadings, "any"), where("score", 1, ">")))

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [(("awk:c", "awk:a"), "awk:c"), (("score", "awk:a"), "awk:a")],
        ids=["c-then-a", "flat-then-ragged"],
    )
    def test_key_follows_operand_order_when_ragged(self, adata_awkward, fields, expected):
        """The key is the first ragged operand's, whatever a flat operand's place."""
        plan = and_(where(fields[0], 5, "eq"), where(fields[1], 9, "eq"))
        assert AnnDataEngine(adata_awkward).compile(plan).column_key == expected

    @pytest.mark.parametrize(
        ("left", "expected"),
        [(("X_pca", 2, "gt"), ReadShape.WIDE), ((None, 5, "gt"), ReadShape.SPANNING)],
        ids=["wide", "spanning"],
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
    def test_flat_mask_spans_matrix_when_anded(self, adata, axis, right, expected, reduced):
        """A flat mask anded with a layer mask covers its whole row or column."""
        mask = and_(where(col(layer_name="normalized"), 105, ">"), where(*right))
        engine = AnnDataEngine(adata, axis=axis)
        np.testing.assert_array_equal(engine.execute(mask), np.reshape(expected, (4, 3)))
        np.testing.assert_array_equal(engine.execute(agg(mask, "any")), reduced)

    def test_reduced_mask_broadcasts_across_matrix_when_combined_or_compared(self, both_axes):
        """A read reduced onto ``var``, or to a scalar, applies to every matrix entry."""
        engine = AnnDataEngine(both_axes)
        mask = or_(where(col(), 5, ">"), agg(where("loadings", 1, ">"), "any"))
        expected = [[False, True, True]] * 2 + [[True] * 3] * 2
        np.testing.assert_array_equal(engine.execute(mask), expected)
        compared = where(col(), agg("loadings", "sum"), ">")
        expected = [[False] * 3, [True, False, False], [True, True, False], [True] * 3]
        np.testing.assert_array_equal(engine.execute(compared), expected)
        scalar = and_(where(col(), 4, ">"), agg(where("score", 2, ">"), "any"))
        expected = [[False] * 3, [False, False, True], [True] * 3, [True] * 3]
        np.testing.assert_array_equal(engine.execute(scalar), expected)


class TestAggEvaluation:
    """Reductions drop a dimension, skip missing values, and give empty rows the identity."""

    @pytest.mark.parametrize(
        ("axis", "build", "fields", "op", "expected"),
        [
            ("var", where, {"value": 5, "operator": ">"}, "all", [False, False, False]),
            ("obs", col, {}, "sum", [3, 12, 21, 30]),
        ],
        ids=["all-var", "sum-obs"],
    )
    def test_layer_collapses_when_reduced(self, adata, axis, build, fields, op, expected):
        """A whole-layer read or predicate reduces along the other axis, keeping its dtype."""
        layer = build(layer_name="X", **fields)
        compiled = AnnDataEngine(adata, axis=axis).compile(agg(layer, op))
        assert compiled.axis == axis
        np.testing.assert_array_equal(np.asarray(compiled(adata)), expected, strict=True)

    @pytest.mark.parametrize(
        ("build", "fields", "op", "expected", "return_type"),
        [
            (where, {"value": 2, "operator": ">"}, "any", [False, True, True, True], "values"),
            (col, {}, "mean", [0.5, 2.5, 4.5, 6.5], "computed"),
        ],
        ids=["any", "mean"],
    )
    def test_rows_reduce_when_wide(self, wide, build, fields, op, expected, return_type):
        """``X_pca`` is ``arange(8).reshape(4, 2)``; each cell reduces over its two columns."""
        compiled = AnnDataEngine(wide).compile(agg(build("X_pca", **fields), op))
        expected_data = (ReadShape.FLAT, "obs", return_type)
        assert (compiled.shape, compiled.axis, compiled.return_type) == expected_data
        np.testing.assert_array_equal(compiled(wide), expected, strict=True)

    def test_string_extremes_reduce_rows_when_wide(self, wide):
        """A wide string read takes each cell's ``min`` and ``max`` over its two columns."""
        pairs = [["b", "a"], ["d", "c"], ["f", "e"], ["h", "g"]]
        wide.obsm["S"] = np.array(pairs, dtype=object)
        engine = AnnDataEngine(wide)
        out = [engine.execute(agg("S", op)) for op in ("min", "max")]
        np.testing.assert_array_equal(out, [["a", "c", "e", "g"], ["b", "d", "f", "h"]])

    def test_column_collapses_to_scalar_when_reduced(self, adata):
        """A column reduces to an axis-free scalar skipping ``NaN``, or to its identity."""
        adata.X = np.ma.masked_array(adata.X, mask=adata.X <= 10)
        adata.obs["m"] = [1.0, np.nan, 3.0, 1.0]
        adata.obs["name"] = ["pear", "apple", "fig", "kiwi"]
        engine = AnnDataEngine(adata)
        scalar = engine.compile(agg("m", "mean"))
        assert (scalar.return_type, scalar.axis) == ("scalar", None)
        assert scalar(adata) == pytest.approx(5 / 3)
        assert [engine.execute(agg("name", op)) for op in ("min", "max")] == ["apple", "pear"]
        assert engine.execute(agg("m", "count")) == 3
        assert engine.execute(agg(agg("m", "mean"), "nunique")) == 1
        mean = engine.execute(agg("var2", "mean"))
        assert np.isnan(mean)
        assert not np.ma.isMaskedArray(mean)
        for op in ("sum", "nunique"):
            total = engine.execute(agg("var2", op))
            assert (total, np.asarray(total).dtype.kind) == (0, "i")
        for op in ("any", "all"):
            out = engine.execute(agg(where("var2", 0, ">"), op))
            assert (out, np.asarray(out).dtype.kind) == (False, "b")

    @pytest.mark.parametrize(
        ("values", "expected"),
        [(["pear", None, "fig", "kiwi"], ["fig", "pear"]), ([None] * 4, [np.nan] * 2)],
        ids=["one-missing", "none-present"],
    )
    def test_string_extremes_skip_missing_when_reduced(self, adata, values, expected):
        """``min`` and ``max`` reduce the present strings, and give ``NaN`` with none present."""
        adata.obs["name"] = np.array(values, dtype=object)
        engine = AnnDataEngine(adata)
        out = [engine.execute(agg("name", op)) for op in ("min", "max")]
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            ("sum", [0.0, 209.0, 321.0, 330.0]),
            ("count", [0, 2, 3, 3]),
            ("mean", [np.nan, 104.5, 107.0, 110.0]),
            ("min", [np.nan, 104.0, 106.0, 109.0]),
            ("max", [np.nan, 105.0, 108.0, 111.0]),
        ],
        ids=["sum", "count", "mean", "min", "max"],
    )
    def test_row_skips_nan_when_layer_reduces(self, nan_layer, op, expected):
        """A ``NaN`` is skipped; a row of only ``NaN`` takes the identity, plain and typed."""
        out = AnnDataEngine(nan_layer).execute(agg(col(layer_name="normalized"), op))
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, expected, strict=True)

    @pytest.mark.parametrize(
        ("operand", "op", "expected", "kind"),
        [
            ((col, "awk:a"), "sum", [0, 0, 9, 0], "computed"),
            ((col, "awk:a"), "count", [0, 0, 2, 0], "computed"),
            ((col, "awk:a"), "nunique", [0, 0, 2, 0], "computed"),
            ((col, "awk:a"), "mean", [np.nan, np.nan, 4.5, np.nan], "computed"),
            ((col, "awk:a"), "min", [np.nan, np.nan, 4.0, np.nan], "computed"),
            ((col, "awk:a"), "max", [np.nan, np.nan, 5.0, np.nan], "computed"),
            ((where, "awk:a", 5, "eq"), "any", [False, False, True, False], "values"),
            ((where, "awk:a", 5, "eq"), "all", [False, False, False, False], "values"),
            ((where, "awk:a", 0, "ge"), "all", [False, False, True, False], "values"),
        ],
        ids=["sum", "count", "nunique", "mean", "min", "max", "any", "all", "all-skips-none"],
    )
    def test_each_row_reduces_when_ragged(self, adata_awkward, operand, op, expected, kind):
        """A missing ``awk:a`` element is skipped; a row with none present is the identity."""
        compiled = AnnDataEngine(adata_awkward).compile(agg(operand[0](*operand[1:]), op))
        expected_data = (ReadShape.FLAT, "obs", kind)
        assert (compiled.shape, compiled.axis, compiled.return_type) == expected_data
        out = compiled(adata_awkward)
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, expected, strict=True)

    def test_distinct_count_skips_missing_when_reduced(self, adata_missing):
        """``m`` holds its low value twice, a high one, and a missing one, so it counts 2."""
        assert AnnDataEngine(adata_missing).execute(agg("m", "nunique")) == 2

    @pytest.mark.parametrize(
        ("field", "op", "keys", "match"),
        [
            pytest.param(None, "nunique", None, "distinct values", id="matrix-ungrouped"),
            pytest.param(None, "nunique", "group", "distinct values", id="matrix-grouped"),
            pytest.param("X_pca", "nunique", None, "distinct values", id="wide-ungrouped"),
            pytest.param("X_pca", "nunique", "group", "distinct values", id="wide-grouped"),
            pytest.param("str", "min", "group", "not numeric", id="str-grouped"),
            pytest.param("object", "max", "group", "not numeric", id="object-grouped"),
            pytest.param("category", "min", "group", "not numeric", id="categorical-grouped"),
            pytest.param("awk:x", "max", "group", "not numeric", id="ragged-grouped"),
            pytest.param("awk:x", "min", None, "not numeric", id="ragged-ungrouped"),
        ],
    )
    def test_operand_is_refused_when_unfit_for_reducer(self, wide, field, op, keys, match):
        """A block has no one column to count, nor a grouped or ragged string a number."""
        for dtype in ("str", "object", "category"):
            wide.obs[dtype] = pd.Series(list("badc"), index=wide.obs_names, dtype=dtype)
        plan = select(column=agg(col(field), op), groupby=keys)
        with pytest.raises(CompileError, match=match):
            AnnDataEngine(wide).compile(plan)

    def test_reduced_mask_filters_flat_when_anded(self, adata_awkward):
        """A reduced ragged predicate is flat and filters rows beside a flat one."""
        engine = AnnDataEngine(adata_awkward)
        reduced = agg(where("awk:a", 5, "eq"), "any")
        flat = select(column="group", where=and_(reduced, where("group", "A")))
        assert engine.compile(flat.where).shape is ReadShape.FLAT
        np.testing.assert_array_equal(engine.select_masks(flat), [False, False, True, False])

    def test_grain_survives_only_when_a_ragged_read_reduces(self, adata, adata_awkward):
        """A flat reduction clears the grain; a row-aligned ragged one keeps it."""
        compiled = AnnDataEngine(adata).compile(agg("score", "mean", instance_key="cell_id"))
        assert compiled.instance_key is None
        ragged = where(col("awk:a", instance_key="cell_id"), 5, "eq")
        compiled = AnnDataEngine(adata_awkward).compile(agg(ragged, "any"))
        assert compiled.instance_key == "cell_id"


class TestSelectEvaluation:
    """A plan projects its columns, filtered by a mask whose shape and axis must reach them."""

    def test_filter_cuts_the_column_or_matrix_when_one_projects(self, adata):
        """A filter cuts the projected column, or the matrix if none; the source stays.

        A projected reduction reads only the kept rows.
        """
        engine, matrix = AnnDataEngine(adata), np.arange(12).reshape(4, 3)
        out = engine.select_data(select(column="group", where={"group": "A"}))
        assert (list(out), list(out.categories)) == (["A", "A"], ["A", "B", "C"])
        assert list(adata.obs["group"]) == ["A", "B", "A", "C"]
        mean = engine.select_data(select(column=agg("score", "mean"), where={"group": "A"}))
        assert mean == pytest.approx(2.0)
        np.testing.assert_array_equal(engine.execute(Select()), matrix)
        obs = engine.select_data(select(where={"group": "A"}))
        np.testing.assert_array_equal(obs, [[0, 1, 2], [6, 7, 8]])

    def test_scalar_predicate_is_refused_as_a_mask_when_it_compares_a_reduction(self, adata):
        """A scalar comparison is no mask, alone or anded."""
        engine = AnnDataEngine(adata)
        predicate = where(agg("score", "mean"), 2, "gt")
        assert engine.compile(predicate).return_type == "scalar"
        assert engine.compile(and_(predicate, predicate)).return_type == "scalar"
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.compile(select(column="score", where=predicate))

    def test_data_form_is_masked_in_shape_when_the_mask_reaches_it(self, adata_awkward):
        """A layer mask masks a matrix in shape and a ragged one keeps elements; others refuse.

        The mask form keeps its spanning or ragged shape beside a flat projection.
        """
        engine = AnnDataEngine(adata_awkward)
        spanning, is_5 = where(col(), 5, ">"), where("awk:a", 5, "eq")
        hidden = [[True] * 3] * 2 + [[False] * 3] * 2
        out = engine.select_data(select(where=spanning))
        assert np.ma.getmaskarray(out).tolist() == hidden
        assert out.compressed().tolist() == [6, 7, 8, 9, 10, 11]
        out = engine.select_data(select(column=col(layer_name="normalized"), where=spanning))
        assert np.ma.getmaskarray(out).tolist() == hidden
        assert out.compressed().tolist() == [106, 107, 108, 109, 110, 111]
        out = engine.select_data(select(column=col("awk:a").alias("a"), where=is_5))
        assert isinstance(out, ak.Array)
        assert ak.to_list(out) == [[], [], [5], []]
        expected = [[None], [None, None], [False, True, None], []]
        assert ak.to_list(engine.select_masks(select(column="score", where=is_5))) == expected
        masks = engine.select_masks(select(column="score", where=spanning))
        assert (~masks).tolist() == hidden
        with pytest.raises(CompileError, match="the mask reads spanning"):
            engine.compile(select(column="score", where=spanning))
        with pytest.raises(CompileError, match="mask of an incompatible shape"):
            engine.compile(select(column=agg("score", "mean"), where=spanning))
        with pytest.raises(CompileError, match="the mask reads ragged"):
            engine.select_data(select(where=is_5))

    def test_output_is_framed_and_labeled_when_columns_project(self, wide):
        """Columns frame by source row, seating scalars; an alias labels a series or column."""
        wide.obs.index.name = "obs_id"
        engine = AnnDataEngine(wide)
        out = engine.execute(select(column=["group", "score"]))
        assert isinstance(out, pd.DataFrame)
        assert (list(out.columns), out.index.tolist()) == (["group", "score"], [0, 1, 2, 3])
        values = (["A", "B", "A", "C"], [1, 2, 3, 4])
        assert (out["group"].tolist(), out["score"].tolist()) == values
        out = engine.execute(select(column=["obs_id", "score"], where=where("score", 3, ">=")))
        assert (out["obs_id"].tolist(), out["score"].tolist()) == (["obs3", "obs4"], [3, 4])
        assert out.index.tolist() == [2, 3]
        plan = select(column=[agg("score", "mean").alias("m"), agg("score", "any").alias("a")])
        out = engine.execute(plan)
        assert list(out.columns) == ["m", "a"]
        assert (out["m"].tolist(), out["a"].tolist()) == ([2.5], [True])
        plan = select(column=col("score").alias("s"), where=where("score", 2, ">="))
        out = engine.execute(plan)
        assert isinstance(out, pd.Series)
        assert (out.name, out.tolist()) == ("s", [2, 3, 4])
        frame = engine.execute(select(column=[col("group").alias("phenotype"), col("score")]))
        assert list(frame.columns) == ["phenotype", "score"]
        assert isinstance(engine.execute(select(column=col("X_pca").alias("pca"))), np.ndarray)

    def test_store_is_masked_in_shape_only_when_the_plan_projects_it(self, wide):
        """``X_pca`` is masked in shape only when projected; the mask form is always 2-D."""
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
        for column in ("score", "X_umap"):
            plan = select(column=column, where=where("X_pca", 2, ">"))
            with pytest.raises(CompileError, match="the mask reads wide"):
                engine.select_data(plan)
            assert (~engine.select_masks(plan)).tolist() == hidden

    def test_non_flat_read_projects_only_when_alone_or_in_a_subset_table(self, wide):
        """A scalar sits beside a flat column; a block or ragged read, alone or in a subset."""
        engine = AnnDataEngine(wide)
        refused = (
            (["X_pca", "score"], "[('X_pca', 'wide'), ('score', 'flat')]"),
            (["group", "awk:a"], "[('group', 'wide'), ('awk:a', 'ragged')]"),
        )
        for column, match in refused:
            with pytest.raises(CompileError, match=match):
                engine.compile(select(column=column))
        out = engine.select_data(select(column=[agg("score", "mean").alias("m"), "group"]))
        assert (out["m"].tolist(), out["group"].tolist()) == ([2.5] * 4, ["A", "B", "A", "C"])
        block = engine.select_data(select(column="X_pca"))
        np.testing.assert_array_equal(block, wide.obsm["X_pca"])
        subset = engine.select_table(select(column=[col(layer_name="normalized"), "group"]))
        np.testing.assert_array_equal(subset.layers["normalized"], wide.layers["normalized"])
        assert subset.obs["group"].tolist() == ["A", "B", "A", "C"]

    def test_filter_cuts_a_store_only_when_bound_to_its_axis(self, both_axes):
        """A filter reaches only its own axis's stores, naming each it misses."""
        engine = AnnDataEngine(both_axes, axis="var")
        unreached = select(column=["awk:a", "X_pca"], where={"gene_id": "ENSG1"})
        with pytest.raises(CompileError, match="does not reach the projection") as err:
            engine.select_data(unreached)
        assert all(name in str(err.value) for name in ("awk:a", "X_pca"))
        noop = select(column="awk:a", where={"gene_id": None})
        assert ak.to_list(engine.select_data(noop)) == [[None], [None, None], [4, 5, None], []]
        cut = engine.on_sampleid(select(column="X_pca"), "test")
        assert engine.select_data(cut).tolist() == [[0, 1], [2, 3]]
        kept = where("gene_id", ["ENSG1", "ENSG2"], "in")
        loadings = engine.select_data(select(column="loadings", where=kept))
        np.testing.assert_array_equal(loadings, [[0, 1], [4, 5]])


class TestGroupStep:
    """A grouped plan returns its projection, restricted and filtered before grouping."""

    def test_projection_forms_a_plain_frame_when_the_plan_groups(self, adata):
        """A key keeps its dtype, a reduction takes its label, a filter compares rows."""
        engine = AnnDataEngine(adata)
        mean = select(column=["group", agg("score", "mean")], groupby="group")
        out = engine.select_data(mean)
        plan = select(column=["group", agg(col(id_column="score2"), "sum")], groupby="group")
        named = engine.select_data(plan)
        above = where("score", agg("score", "mean"), ">")
        plan = select(column=["group", agg("score", "count")], groupby="group", where=above)
        filtered = engine.select_data(plan)
        #
        assert isinstance(out, pd.DataFrame)
        assert (list(out.columns), out.index.tolist()) == (["group", "score"], [0, 1, 2])
        assert list(out["group"].cat.categories) == ["A", "B", "C"]
        assert out.to_numpy().tolist() == [["A", 2.0], ["B", 2.0], ["C", 4.0]]
        assert list(named.columns) == ["group", "score2"]
        assert named.to_numpy().tolist() == [["A", 0], ["B", 5], ["C", 5]]
        assert filtered.to_numpy().tolist() == [["A", 1], ["C", 1]]

    @pytest.mark.parametrize(
        ("field", "op", "expected", "dtype"),
        [
            pytest.param("m", "mean", [2.0, np.nan, np.nan], np.float64, id="nullable-mean"),
            pytest.param("s", "count", [1, 0, 1], np.int64, id="string-count"),
            pytest.param("m", "nunique", [2, 0, 0], np.int64, id="nullable-nunique"),
            pytest.param("s", "nunique", [1, 0, 1], np.int64, id="string-nunique"),
        ],
    )
    def test_reducer_gives_identity_when_no_value(self, adata, field, op, expected, dtype):
        """``B`` is filtered out but listed, ``C`` holds no ``m``, and ``A`` one ``s``."""
        adata.obs["m"] = pd.array([1, None, 3, None], dtype="Int64")
        adata.obs["s"] = pd.array(["x", "y", None, "z"], dtype="string")
        listed, kept = groupby("group", groups=["A", "B", "C"]), {"group": ["A", "C"]}
        plan = select(column=["group", agg(field, op)], groupby=listed, where=kept)
        out = AnnDataEngine(adata).select_data(plan)
        #
        assert out["group"].tolist() == ["A", "B", "C"]
        np.testing.assert_array_equal(out.iloc[:, 1], expected)
        assert out.iloc[:, 1].dtype == dtype

    def test_groups_form_per_observed_tuple_when_keys_compose(self, adata):
        """Groups sort by each key in turn; a row the filter keeps is its own index group."""
        adata.obs.index.name = "obs_id"
        engine, total, kept = AnnDataEngine(adata), agg("score", "sum"), where("score", 1, ">")
        plan = select(column=["group", "var1", total], groupby=groupby("group", "var1"))
        out = engine.select_data(plan)
        index = select(column=["obs_id", total], groupby="obs_id", where=kept)
        keys = ["obs_id", "group"]
        composed = select(column=[*keys, total], groupby=keys, where=kept)
        #
        assert out.to_numpy().tolist() == [["A", 0, 1], ["A", 6, 3], ["B", 3, 2], ["C", 9, 4]]
        assert out["var1"].dtype == np.int64
        expected = [["obs2", 2], ["obs3", 3], ["obs4", 4]]
        assert engine.select_data(index).to_numpy().tolist() == expected
        expected = [["obs2", "B", 2], ["obs3", "A", 3], ["obs4", "C", 4]]
        assert engine.select_data(composed).to_numpy().tolist() == expected

    def test_each_key_leads_under_its_label_when_two_share_a_field(self, adata):
        """``var1`` from ``X`` and from a layer are two keys, each under its own alias."""
        first, second = col("var1"), col("var1", layer_name="normalized")
        columns = [first.alias("x"), second.alias("layer"), agg("score", "sum")]
        plan = select(column=columns, groupby=GroupBy(keys=(first, second)))
        out = AnnDataEngine(adata).select_data(plan)
        #
        assert list(out.columns) == ["x", "layer", "score"]
        assert out.to_numpy().tolist() == [[0, 100, 1], [3, 103, 2], [6, 106, 3], [9, 109, 4]]

    def test_key_forms_no_group_when_missing_or_unobserved(self, adata):
        """A missing key drops its row, alone or composite; an unseen category is no group."""
        adata.obs["m"] = pd.Categorical(["x", None, "y", "x"], categories=["y", "z", "x"])
        engine = AnnDataEngine(adata)
        #
        single = engine.select_data(select(column=["m", agg("score", "sum")], groupby="m"))
        plan = select(column=["group", "m", agg("score", "count")], groupby=["group", "m"])
        composite = engine.select_data(plan)
        #
        assert single.to_numpy().tolist() == [["y", 3], ["x", 5]]
        assert single["m"].dtype == adata.obs["m"].dtype
        assert composite.to_numpy().tolist() == [["A", "y", 1], ["A", "x", 1], ["C", "x", 1]]

    def test_keys_are_refused_naming_each_when_not_plain_obs_columns(self, adata):
        """Each key that is no obs column is named."""
        keys = [col(field="frac"), col(field="feature_type"), col(layer_name="normalized")]
        plan = select(column=keys, groupby=groupby(*keys))
        with pytest.raises(CompileError, match="a grouping key is a column") as raised:
            AnnDataEngine(adata).compile(plan)
        named = ("frac", "feature_type", "normalized")
        assert not [name for name in named if name not in str(raised.value)]

    def test_groups_are_refused_naming_each_when_values_are_foreign(self, adata):
        """Each listed value outside its key's categories is named."""
        keys = [col(field="group"), col(field="shared", table_key="obs")]
        listed = [["A", "absent", "unseen"], ["X", "other"]]
        plan = select(column=keys, groupby=groupby(*keys, groups=listed))
        with pytest.raises(CompileError, match="outside a categorical key") as raised:
            AnnDataEngine(adata).compile(plan)
        named = ("absent", "unseen", "other")
        assert not [name for name in named if name not in str(raised.value)]

    def test_group_accumulates_in_float64_when_values_are_float32(self, float32_pair):
        """``2**24 + 1`` and its half survive where a float32 accumulator gives ``2**24``."""
        engine = AnnDataEngine(float32_pair)
        for op, expected in (("sum", 16777217.0), ("mean", 8388608.5)):
            out = engine.select_data(select(column=["group", agg("v", op)], groupby="group"))
            #
            assert out.iloc[0, 1] == expected, op
            assert out.iloc[:, 1].dtype == np.float64, op

    def test_unsigned_sum_stays_int64_when_narrower_than_64_bits(self, adata):
        """Group ``A``'s two uint32 maxima sum past uint32 to ``2**33 - 2`` in ``int64``."""
        adata.obs["u"] = np.full(adata.n_obs, 2**32 - 1, dtype=np.uint32)
        plan = select(column=agg("u", "sum"), groupby="group")
        out = AnnDataEngine(adata).select_data(plan)
        #
        assert out["u"].tolist() == [2**33 - 2, 2**32 - 1, 2**32 - 1]
        assert out["u"].dtype == np.int64


class TestGroupStepBlocks:
    """A grouped spanning or wide read keeps its labeled axis as a block of columns."""

    @pytest.mark.parametrize("view", [False, True], ids=["table", "view"])
    @pytest.mark.parametrize("adata", [False, True], ids=["dense", "sparse"], indirect=True)
    @pytest.mark.parametrize(
        ("op", "expected", "dtype"),
        [
            ("sum", [[6, 8, 10], [0, 0, 0], [9, 10, 11]], np.int64),
            ("min", [[0, 1, 2], [np.nan] * 3, [9, 10, 11]], np.float64),
        ],
        ids=["sum", "min"],
    )
    def test_block_reduces_with_identity_when_grouped(self, adata, view, op, expected, dtype):
        """``B`` is filtered out but listed; ``min`` still sees the zero ``X[0, 0]``."""
        listed, kept = groupby("group", groups=["A", "B", "C"]), {"group": ["A", "C"]}
        plan = select(column=["group", agg(col(), op)], groupby=listed, where=kept)
        with refuse_densify():
            out = AnnDataEngine(adata[:] if view else adata).select_data(plan)
        #
        assert list(out.columns) == ["group", "var1", "var2", "var3"]
        assert out["group"].tolist() == ["A", "B", "C"]
        np.testing.assert_array_equal(out[["var1", "var2", "var3"]].to_numpy(), expected)
        assert (out[["var1", "var2", "var3"]].dtypes == dtype).all()

    def test_block_is_grouped_when_over_100_columns(self):
        """A 150-feature ``X`` groups with no pandas warning; ``A`` sums ``300 + 2j``."""
        obs_cols = {"group": ["A", "B", "A"]}
        config = AnnDataConfig(count=3, n_vars=150, layers=None, obs_cols=obs_cols)
        plan = select(column=["group", agg(col(), "sum")], groupby="group")
        out = AnnDataEngine(create_anndata(config)).select_data(plan)
        #
        names, features = [f"var{j + 1}" for j in range(150)], np.arange(150)
        assert list(out.columns) == ["group", *names]
        assert out["group"].tolist() == ["A", "B"]
        expected = [300 + 2 * features, 150 + features]
        np.testing.assert_array_equal(out[names].to_numpy(), expected)
        assert (out[names].dtypes == np.int64).all()

    def test_nan_entry_is_skipped_when_a_block_reduces(self, nan_layer):
        """A ``NaN`` entry is absent; a cell ``NaN`` throughout its group is the identity."""
        plan = select(column=agg(col(layer_name="normalized"), "mean"), groupby="group")
        out = AnnDataEngine(nan_layer).select_data(plan)
        #
        expected = [[106, 107, 108], [np.nan, 104, 105], [109, 110, 111]]
        np.testing.assert_array_equal(out[["var1", "var2", "var3"]].to_numpy(), expected)

    @pytest.mark.parametrize("adata", [False, True], ids=["dense", "sparse"], indirect=True)
    @pytest.mark.parametrize(
        ("label", "own", "mask", "expected"),
        [
            (None, None, (None, 4, ">"), [[1, 1, 1], [0, 0, 1], [1, 1, 1]]),
            ("X", None, (None, 4, ">"), [[1, 1, 1], [0, 0, 1], [1, 1, 1]]),
            (None, None, (None, 3, "<"), [[1, 1, 1], [0, 0, 0], [0, 0, 0]]),
            (None, (None, 4, ">"), None, [[1, 1, 1], [0, 0, 1], [1, 1, 1]]),
            (None, (None, 3, "<"), None, [[1, 1, 1], [0, 0, 0], [0, 0, 0]]),
            (None, (None, 3, "<"), (None, 4, ">"), [[0, 0, 0]] * 3),
            (None, ("score", 2, ">"), None, [[1, 1, 1], [0, 0, 0], [1, 1, 1]]),
        ],
        ids=["plan", "plan-alias", "plan-keeps-zero", "own", "own-keeps-zero", "both", "rows"],
    )
    def test_block_counts_kept_entries_when_masked(self, adata, label, own, mask, expected):
        """``X > 4`` hides the zero ``X[0, 0]`` and ``X < 3`` keeps it; plan and own compose.

        A reduction's own ``score > 2`` leaves rows 0 and 1 out of its groups.
        """
        operand = alias(col(), label) if label else col()
        reduction = agg(operand, "count", where=own and where(*own))
        plan = select(column=reduction, groupby="group", where=mask and where(*mask))
        with refuse_densify():
            out = AnnDataEngine(adata).select_data(plan)
        #
        np.testing.assert_array_equal(out[["var1", "var2", "var3"]].to_numpy(), expected)

    GENES = ("gene_id", ["ENSG1", "AB1"], "in")

    @pytest.mark.parametrize("adata", [False, True], ids=["dense", "sparse"], indirect=True)
    @pytest.mark.parametrize(
        ("operand", "own", "mask", "expected"),
        [
            (None, None, None, [["protein", 1, 4, 7, 10], ["rna", 2, 8, 14, 20]]),
            (None, None, (None, 4, ">"), [["protein", 0, 0, 7, 10], ["rna", 0, 5, 14, 20]]),
            ((None, 4, ">"), None, None, [["protein", 0, 0, 1, 1], ["rna", 0, 1, 2, 2]]),
            (None, None, ("feature_type", "rna"), [["rna", 2, 8, 14, 20]]),
            (None, (None, 4, ">"), None, [["protein", 0, 0, 7, 10], ["rna", 0, 5, 14, 20]]),
            (None, GENES, None, [["protein", 1, 4, 7, 10], ["rna", 0, 3, 6, 9]]),
        ],
        ids=["bare", "plan-mask", "predicate", "plan-rows", "own-mask", "own-rows"],
    )
    def test_block_has_cell_columns_when_var_plan(self, adata, operand, own, mask, expected):
        """``X`` summed bare, under ``X > 4``, as it, or over ``rna`` has a column per cell."""
        reduction = agg(operand and where(*operand), "sum", where=own and where(*own))
        columns = ["feature_type", reduction]
        plan = select(column=columns, groupby="feature_type", where=mask and where(*mask))
        out = AnnDataEngine(adata, axis="var").select_data(plan)
        #
        assert list(out.columns) == ["feature_type", "obs1", "obs2", "obs3", "obs4"]
        assert out.to_numpy().tolist() == expected

    def test_wide_block_is_named_by_its_store_when_grouped(self, wide):
        """An array names its block by position, a frame by column; a ragged pool beside."""
        engine = AnnDataEngine(wide)
        columns = ["group", agg("awk:c", "mean"), agg("embedding", "mean")]
        out = engine.select_data(select(column=columns, groupby="group"))
        plan = select(column=["group", agg("coords", "mean")], groupby="group")
        frame = engine.select_data(plan)
        #
        assert list(out.columns) == ["group", "awk:c", "embedding_0", "embedding_1"]
        assert out["group"].tolist() == ["A", "B", "C"]
        expected = [[8.5, 2.0, 3.0], [0.0, 2.0, 3.0], [np.nan, 6.0, 7.0]]
        np.testing.assert_array_equal(out.iloc[:, 1:].to_numpy(), expected)
        assert list(frame.columns) == ["group", "u", "v"]
        np.testing.assert_array_equal(frame[["u", "v"]], [[202, 203], [202, 203], [206, 207]])

    def test_block_is_refused_when_it_cannot_take_its_columns(self, both_axes):
        """A block that cannot take its columns under its keys is refused, naming repeats."""
        block, layer = agg(col(), "sum"), agg(col(layer_name="normalized"), "mean")
        refused = [
            (alias(block, "total"), "group"),
            (block, "var1"),
            ([block, layer], "group"),
            (agg("loadings", "sum"), "group"),
            (agg("embedding", "mean"), "awk:y"),
        ]
        for column, key in refused:
            with pytest.raises(CompileError, match="in this grouped plan"):
                AnnDataEngine(both_axes).compile(select(column=column, groupby=key))
        repeats = select(column=[block, agg("score", "sum").alias("var2")], groupby="var1")
        with pytest.raises(CompileError, match="in this grouped plan") as err:
            AnnDataEngine(both_axes).compile(repeats)
        assert all(name in str(err.value) for name in ("var1", "var2"))

    @pytest.mark.parametrize("adata", [True], ids=["sparse"], indirect=True)
    @pytest.mark.parametrize(
        "slot",
        ["plan", "own"],
    )
    def test_sparse_block_is_refused_when_another_store_filters_it(self, adata, slot):
        """A plan's or a reduction's filter on another layer would densify the sparse ``X``."""
        other = where(col(layer_name="normalized"), 105, ">")
        own, mask = {"plan": (None, other), "own": (other, None)}[slot]
        reduction = agg(col(), "sum", where=own)
        plan = select(column=reduction, groupby="group", where=mask)
        with pytest.raises(CompileError, match="would densify the store"):
            AnnDataEngine(adata).compile(plan)


class TestGroupStepRagged:
    """A ragged field groups at record grain as a key and pools when reduced once.

    In ``adata_awkward``, ``awk:c`` is ``[[None], [None, 0], [8, None, 9], []]``,
    ``awk:y`` is ``[["i"], [None, "g"], ["h", None, None], []]``, ``full:a`` is
    ``[[1], [2, 3], [4, 5, 6], []]``, and ``group`` is ``A, B, A, C``.
    """

    @pytest.mark.parametrize(
        ("field", "ops", "expected"),
        [
            pytest.param("awk:c", ["count"], [2, 1, 0], id="pooled-count-empty-row-identity"),
            pytest.param("awk:c", ["count", "count"], [2, 1, 1], id="two-stage-count"),
            pytest.param("full:a", ["mean"], [4.0, 2.5, np.nan], id="pooled-mean-records"),
            pytest.param("full:a", ["mean", "mean"], [3.0, 2.5, np.nan], id="two-stage-mean"),
        ],
    )
    def test_ragged_field_pools_when_reduced(self, adata_awkward, field, ops, expected):
        """A field reduces once or twice, rows first; ``C``'s empty row keeps its group."""
        reduction = field
        for op in ops:
            reduction = agg(reduction, op)
        plan = select(column=["group", reduction], groupby="group")
        out = AnnDataEngine(adata_awkward).select_data(plan)
        #
        assert out["group"].tolist() == ["A", "B", "C"]
        np.testing.assert_array_equal(out.iloc[:, 1], expected)

    def test_distinct_count_pools_records_when_nested(self, adata_awkward):
        """Distinct values pool over nested records, counting 2, 1, 1, 0 per row."""
        rows = [["b", "c"], [None, "b"], ["b", "b"], []]
        adata_awkward.obsm["s"] = ak.Array([[{"v": v} for v in row] for row in rows])
        engine, counted = AnnDataEngine(adata_awkward), agg("s:v", "nunique")
        kept = alias(agg("s:v", "nunique", where=where("score", 2, ">")), "kept")
        pooled = engine.select_data(select(column=["group", counted, kept], groupby="group"))
        plan = select(column=["group", agg(counted, "sum")], groupby="group")
        nested = engine.select_data(plan)
        #
        np.testing.assert_array_equal(engine.execute(counted), [2, 1, 1, 0], strict=True)
        assert pooled.to_numpy().tolist() == [["A", 2, 1], ["B", 1, 0], ["C", 0, 0]]
        assert nested.to_numpy().tolist() == [["A", 3], ["B", 1], ["C", 0]]
        assert (pooled.dtypes.iloc[1:] == np.int64).all()

    def test_field_reduces_as_flat_when_it_holds_one_value_per_row(self, adata_awkward):
        """A record field of one value per row is a flat column; ``x`` is missing in ``C``."""
        x, s, lists = [1.0, 2.0, 3.0, None], ["p", "q", None, "p"], [[1, 2], [], [5], [7, 7]]
        rows = zip(x, s, lists, strict=True)
        adata_awkward.obsm["rec"] = ak.Array([{"x": a, "s": b, "l": c} for a, b, c in rows])
        engine = AnnDataEngine(adata_awkward)
        reductions = (agg("rec:x", "sum"), agg("rec:x", "nunique"), agg("rec:s", "count"))
        grouped = [
            engine.select_data(select(column=["group", reduction], groupby="group"))
            for reduction in reductions
        ]
        sums, distinct, counts = grouped
        #
        assert sums.to_numpy().tolist() == [["A", 4.0], ["B", 2.0], ["C", 0.0]]
        assert distinct.to_numpy().tolist() == [["A", 2], ["B", 1], ["C", 0]]
        assert counts.to_numpy().tolist() == [["A", 1], ["B", 1], ["C", 1]]
        dtypes = [out.iloc[:, 1].dtype for out in grouped]
        assert dtypes == [np.float64, np.int64, np.int64]
        assert engine.execute(agg("rec:x", "nunique")) == 3

    def test_row_holds_no_record_when_missing_as_a_whole(self, none_row):
        """Row 1 counts nothing and row 2's missing record is absent, so ``B`` counts one."""
        plan = select(column=["group", agg("r:v", "count")], groupby="group")
        out = AnnDataEngine(none_row).select_data(plan)
        #
        assert out.to_numpy().tolist() == [["A", 2], ["B", 1]]

    def test_flat_columns_broadcast_when_a_ragged_key_groups_records(self, adata_awkward):
        """A ``None`` record drops; a flat key reaches its row's records, missing or not."""
        adata_awkward.obs["m"] = pd.array(["x", "x", None, "x"], dtype="string")
        engine, count = AnnDataEngine(adata_awkward), agg("awk:c", "count")
        n, full = alias(count, "n"), alias(agg("full:a", "sum"), "full")
        plan = select(column=["awk:y", n, full, agg("score", "mean")], groupby="awk:y")
        out = engine.select_data(plan)
        keys = ["group", "awk:y"]
        beside = engine.select_data(select(column=[*keys, count], groupby=keys))
        keys = ["m", "awk:y"]
        missing = engine.select_data(select(column=[*keys, count], groupby=keys))
        #
        expected = [["g", 1, 3, 2.0], ["h", 1, 4, 3.0], ["i", 0, 1, 1.0]]
        assert out.to_numpy().tolist() == expected
        assert beside.to_numpy().tolist() == [["A", "h", 1], ["A", "i", 0], ["B", "g", 1]]
        assert missing.to_numpy().tolist() == [["x", "g", 1], ["x", "i", 0]]

    @pytest.mark.parametrize(
        ("kept", "column", "expected"),
        [
            (("awk:c", 5, ">"), ("awk:c", "count"), [["h", 1]]),
            (("score", 1, ">"), ("awk:c", "count"), [["g", 1], ["h", 1]]),
            (("score", 2, "eq"), ("regular:a", "sum"), [["g", 6]]),
        ],
        ids=["ragged-cuts-records", "flat-cuts-instances", "pairs-only-kept-rows"],
    )
    def test_filter_cuts_first_when_records_group(self, adata_awkward, kept, column, expected):
        """The filter cuts records or rows before grouping, and before structures must pair."""
        plan = select(column=["awk:y", agg(*column)], groupby="awk:y", where=where(*kept))
        out = AnnDataEngine(adata_awkward).select_data(plan)
        #
        assert out.to_numpy().tolist() == expected

    @pytest.mark.parametrize(
        ("keys", "expected"),
        [
            (["group"], [["A", 2, 15, 4], ["B", 0, 5, 0], ["C", 0, 0, 0]]),
            (["awk:y"], [["g", 0, 3, 0], ["h", 1, 4, 3], ["i", 0, 0, 1]]),
            (
                ["group", "awk:y"],
                [["A", "h", 1, 4, 3], ["A", "i", 0, 0, 1], ["B", "g", 0, 3, 0]],
            ),
        ],
        ids=["flat", "ragged", "both"],
    )
    def test_reduction_reads_kept_entries_when_grouped(self, adata_awkward, keys, expected):
        """Each reduction's filter applies per record first; a group keeping none is listed."""
        above = agg("awk:c", "count", where=where("awk:c", 5, ">"))
        rows = agg("full:a", "sum", where=where("score", 1, ">"))
        in_a = agg("score", "sum", where=where("group", "A"))
        plan = select(column=[*keys, above, rows, in_a], groupby=keys)
        out = AnnDataEngine(adata_awkward).select_data(plan)
        #
        assert out.to_numpy().tolist() == expected

    def test_ragged_reads_are_refused_when_structures_differ(self, adata_awkward):
        """Every ragged operand of another list structure than the ragged key is named."""
        plan = select(column=[agg("awk:c", "sum"), agg("full:a", "sum")], groupby="regular:a")
        with pytest.raises(CompileError, match="list structures differ") as err:
            AnnDataEngine(adata_awkward).select_data(plan)
        assert all(name in str(err.value) for name in ("awk:c", "full:a"))
