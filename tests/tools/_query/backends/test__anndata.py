"""Behavior tests for the AnnData query backend: what compiles and what it computes."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from anndata import acc

from sidus.logging.exceptions import CompileError, CompileLookUpError, QueryPlanTypeError
from sidus.tools._query import agg, and_, col, not_, or_, select, where
from sidus.tools._query._expr import Agg, Column, Join, Select
from sidus.tools._query._types import AggregateOperator, ReadShape
from sidus.tools._query.backends._anndata import AnnDataEngine

MISSING_ROW = {
    "nullable-integer": (pd.array([1, pd.NA, 3, 1], dtype="Int64"), 1),
    "nullable-string": (pd.array(["A", pd.NA, "B", "A"], dtype="string"), "A"),
    "categorical": (pd.Categorical(["A", None, "B", "A"]), "A"),
    "float": (np.array([1.0, np.nan, 3.0, 1.0]), 1.0),
}
"""Per dtype, an ``obs`` column ``m`` missing on row 1 and the low value rows 0 and 3 hold."""

EQUAL = [True, False, False, True]
"""Rows 0 and 3 hold the low value; row 1 is missing."""

NEGATED = [False, False, True, False]
"""Row 2 alone holds a present value other than the low one."""

THREE_VALUED_CASES = [
    *(
        pytest.param(dtype, operator, expected, negated, id=f"{operator}-{dtype}")
        for operator, expected, negated in [
            ("eq", EQUAL, NEGATED),
            ("ne", NEGATED, EQUAL),
            ("not_in", NEGATED, EQUAL),
        ]
        for dtype in MISSING_ROW
    ),
    *(
        pytest.param(dtype, "gt", NEGATED, EQUAL, id=f"gt-{dtype}")
        for dtype in ("nullable-integer", "float")
    ),
]
"""Each comparison against the low value per dtype; ``>`` takes only a numeric value."""


def _with_missing_row(adata, dtype):
    """Return a copy of ``adata`` carrying the ``m`` column of ``dtype`` and its low value."""
    values, low = MISSING_ROW[dtype]
    adata = adata.copy()
    adata.obs["m"] = pd.Series(values, index=adata.obs_names)
    return adata, low


def _nan_float_field():
    """Return a ragged record store whose ``v`` field is ``[[1.0, NaN], [NaN], [2.0], []]``."""
    rows = [[1.0, np.nan], [np.nan], [2.0], []]
    return ak.Array([[{"v": v} for v in row] for row in rows])


def _with_nan_layer(adata):
    """Return a copy of ``adata`` with float ``normalized``, ``NaN`` on row 0 and at ``103``."""
    adata = adata.copy()
    layer = adata.layers["normalized"].astype(float)
    layer[0] = np.nan
    layer[1, 0] = np.nan
    adata.layers["normalized"] = layer
    return adata


class TestWhereEvaluation:
    """Comparisons lower to masks over the addressed column."""

    @pytest.mark.parametrize(
        ("field", "operator", "value", "expected"),
        [
            pytest.param("score", "eq", 2, [False, True, False, False], id="eq"),
            pytest.param("score", "ne", 2, [True, False, True, True], id="ne"),
            pytest.param("score", "gt", 2, [False, False, True, True], id="gt"),
            pytest.param("score", "ge", 2, [False, True, True, True], id="ge"),
            pytest.param("score", "lt", 2, [True, False, False, False], id="lt"),
            pytest.param("score", "le", 2, [True, True, False, False], id="le"),
            pytest.param("score", "in", [1, 3], [True, False, True, False], id="in"),
            pytest.param("score", "not_in", [1, 3], [False, True, False, True], id="not_in"),
            pytest.param("score", "in", [], [False] * 4, id="in-empty"),
            pytest.param("score", "not_in", [], [True] * 4, id="not_in-empty"),
            pytest.param("score", "between", [1, 2], [True, True, False, False], id="between"),
            pytest.param("group", None, None, [True] * 4, id="noop"),
        ],
    )
    def test_each_operator_lowers_to_the_mask_it_names_when_a_column_is_compared(
        self, adata, field, operator, value, expected
    ):
        """Each supported operator lowers to the mask it names."""
        out = AnnDataEngine(adata).execute(where(field=field, value=value, operator=operator))
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("field", "expected"),
        [("score", [True, False, True, False]), ("var2", [True, False, True, False])],
        ids=["pandas-column", "numpy-feature-read"],
    )
    def test_the_bits_are_tested_nonzero_when_an_integer_read_is_compared_bitwise(
        self, adata, field, expected
    ):
        """``& 1`` selects odd values and ``| 1`` is nonzero everywhere, in both containers."""
        out = AnnDataEngine(adata).execute(where(field=field, value=1, operator="&"))
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), expected)
        # ``x | 1`` is nonzero everywhere
        out = AnnDataEngine(adata).execute(where(field=field, value=1, operator="|"))
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), [True, True, True, True])

    @pytest.mark.parametrize(
        ("left", "right", "left_expr", "right_expr", "operator", "expected"),
        [
            (("score",), ("score2",), col, col, "gt", [True, False, True, False]),
            (("flag",), ("group", "A"), col, where, "eq", [True, True, True, True]),
            (("score",), ("score", "mean"), col, agg, "gt", [False, False, True, True]),
            (("score", "mean"), ("score",), agg, col, "lt", [False, False, True, True]),
        ],
        ids=[
            "two-obs-columns",
            "boolean-where-right-side",
            "scalar-reduction-on-the-right",
            "scalar-on-the-left-is-not-reversed",
        ],
    )
    def test_the_right_side_compares_elementwise_when_it_is_flat(
        self, adata, left, right, left_expr, right_expr, operator, expected
    ):
        """A compiled right side compares element-wise against the left column's read."""
        plan = where(left_expr(*left), value=right_expr(*right), operator=operator)
        out = AnnDataEngine(adata).execute(plan)
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("expr", "right", "operator", "expected"),
        [
            (col, ("score",), "ge", [[None], [None, None], [True, True, None], []]),
            (agg, ("score", "mean"), "gt", [[None], [None, None], [True, True, None], []]),
            (col, ("awk:c",), "gt", [[None], [None, None], [False, None, None], []]),
        ],
        ids=[
            "flat-broadcasts-into-ragged",
            "scalar-broadcasts-into-ragged",
            "ragged-vs-ragged",
        ],
    )
    def test_the_operands_compare_elementwise_when_either_side_is_ragged(
        self, adata_awkward, expr, right, operator, expected
    ):
        """A flat, scalar, or ragged right side compares element-wise; missing stays missing."""
        plan = where("awk:a", value=expr(*right), operator=operator)
        assert AnnDataEngine(adata_awkward).compile(plan).shape is ReadShape.RAGGED
        out = ak.to_list(AnnDataEngine(adata_awkward).compile(plan)(adata_awkward))
        assert out == expected

    def test_the_comparison_raises_when_its_sides_align_to_different_axes(self, adata):
        """An obs column has no row to pair with each row of a ``varm`` store."""
        plan = where("score", col("loadings", table_key="varm"), "<")
        with pytest.raises(CompileError, match="different axes"):
            AnnDataEngine(adata).compile(plan)

    def test_the_flat_side_broadcasts_across_the_matrix_when_compared_to_a_layer(self, adata):
        """Each row's flat value compares against every entry of that row of the matrix."""
        predicate = where("score2", col(), "<")
        assert AnnDataEngine(adata).compile(predicate).shape is ReadShape.SPANNING
        expected = [[False, True, True], [False] * 3, [True] * 3, [True] * 3]
        np.testing.assert_array_equal(AnnDataEngine(adata).execute(predicate), expected)

    def test_the_comparison_raises_when_the_operand_shapes_are_incompatible(
        self, wide, adata_awkward
    ):
        """Shape and layout mismatches between operands raise at evaluation."""
        # incompatible dense
        right = col(layer_name="normalized", table_key="layers")
        with pytest.raises(CompileError, match="incompatible outputs"):
            AnnDataEngine(wide).execute(where("X_pca", value=right, operator="eq"))
        # awkward args
        engine = AnnDataEngine(adata_awkward)
        with pytest.raises(CompileError, match="incompatible outputs"):
            engine.execute(where("awk:a", value=col("regular:a"), operator="eq"))
        # ragged against a two-dimensional read
        with pytest.raises(CompileError, match="incompatible outputs"):
            engine.execute(where("awk:a", value=col(layer_name="normalized"), operator="eq"))

    def test_raggedness_is_reported_when_a_flat_left_meets_a_ragged_right(self, adata_awkward):
        """A ragged right side makes the pair ragged, so the ragged-filter guard fires."""
        plan = select(column="score", where=where("score2", value=col("awk:a"), operator="eq"))
        assert AnnDataEngine(adata_awkward).compile(plan.where).shape is ReadShape.RAGGED
        with pytest.raises(
            CompileError,
            match=r"projection reads flat A\.obs\['score'\] and the mask reads ragged 'awk:a'",
        ):
            AnnDataEngine(adata_awkward).execute(plan)

    @pytest.mark.parametrize(
        ("field", "operator", "value", "field_kind", "value_kind"),
        [
            pytest.param("awk:a", "eq", "0", "numeric", "string", id="ragged-int-eq-string"),
            pytest.param("awk:a", "in", ["0", "1"], "numeric", "string", id="ragged-int-in"),
            pytest.param("awk:a", "in", [1, "1"], "numeric", "string", id="ragged-int-mixed"),
            pytest.param("awk:x", "eq", 0, "string", "numeric", id="ragged-str-eq-number"),
            pytest.param("awk:x", "in", [0], "string", "numeric", id="ragged-str-in"),
            pytest.param("score", "eq", "x", "numeric", "string", id="flat-int-eq-string"),
            pytest.param("score", "in", ["x"], "numeric", "string", id="flat-int-in"),
            pytest.param("group", "eq", 1, "string", "numeric", id="flat-category-eq-number"),
            pytest.param("group", "in", [1], "string", "numeric", id="flat-category-in"),
            pytest.param("group", "eq", True, "string", "numeric", id="boolean-is-numeric"),
        ],
    )
    def test_the_comparison_raises_at_compile_when_the_value_kind_mismatches_the_field(
        self, adata_awkward, field, operator, value, field_kind, value_kind
    ):
        """A literal whose kind disagrees with the field's kind is refused before any read."""
        plan = where(field, value=value, operator=operator)
        match = rf"{field!r} holds {field_kind} values .* the {value_kind} value"
        with pytest.raises(CompileError, match=match):
            AnnDataEngine(adata_awkward).compile(plan)

    @pytest.mark.parametrize(
        ("field", "operator", "value", "expected"),
        [
            ("awk:x", "in", ["j"], [[None], [None, True], [None, None, True], []]),
            ("awk:a", "in", [5], [[None], [None, None], [False, True, None], []]),
            ("group", "in", ["A"], [True, False, True, False]),
            ("group", "ne", "A", [False, True, False, True]),
            ("group", "not_in", ["A", "C"], [False, True, False, False]),
        ],
        ids=[
            "ragged-string",
            "ragged-numeric",
            "flat-category",
            "flat-category-ne",
            "flat-category-not_in",
        ],
    )
    def test_the_comparison_evaluates_when_the_value_kind_matches_the_field(
        self, adata_awkward, field, operator, value, expected
    ):
        """A matching kind compiles and keeps the mask the field's values give."""
        out = AnnDataEngine(adata_awkward).compile(
            where(field, value=value, operator=operator)
        )
        assert ak.to_list(out(adata_awkward)) == expected

    def test_an_object_column_is_left_unchecked_when_compared_to_a_number(self, adata):
        """An object column has no kind, so a numeric literal compiles and compares."""
        adata = adata.copy()
        adata.obs["o"] = pd.Series([1, 2, 3, 4], index=adata.obs_names, dtype=object)
        out = AnnDataEngine(adata).execute(where("o", value=1, operator="eq"))
        np.testing.assert_array_equal(np.asarray(out), [True, False, False, False])

    @pytest.mark.parametrize(("dtype", "operator", "expected", "negated"), THREE_VALUED_CASES)
    def test_no_comparison_nor_its_negation_selects_the_row_when_its_value_is_missing(
        self, adata, dtype, operator, expected, negated
    ):
        """Row 1 is missing, so every comparison drops it, and ``not`` of it drops it too.

        The mask form returns a plain boolean array for every flat filter.
        """
        adata, low = _with_missing_row(adata, dtype)
        engine = AnnDataEngine(adata)
        predicate = where("m", low, operator)
        for filter_, rows in ((predicate, expected), (not_(predicate), negated)):
            out = engine.select_masks(select(where=filter_))
            assert type(out) is np.ndarray
            assert out.dtype == bool
            np.testing.assert_array_equal(out, rows)

    def test_the_index_compares_like_a_flat_column_when_the_field_names_it(
        self, adata_awkward
    ):
        """A named obs index compares like any flat column and combines with a ragged mask.

        Only row 2 is ``obs3``, so ``and`` is ``False`` on every element of the other rows,
        missing ones included, and row 2 keeps its ragged reading.
        """
        adata_awkward.obs.index.name = "obs_id"
        engine = AnnDataEngine(adata_awkward)
        index_mask = engine.execute(where("obs_id", "obs3"))
        assert type(index_mask) is type(engine.execute(where("score", 3)))
        np.testing.assert_array_equal(index_mask, [False, False, True, False])
        #
        plan = and_(where("awk:a", 5, "eq"), where("obs_id", ["obs3"]))
        compiled = engine.compile(plan)
        assert compiled.shape is ReadShape.RAGGED
        expected = [[False], [False, False], [False, True, None], []]
        assert ak.to_list(compiled(adata_awkward)) == expected


class TestRaggedSemantics:
    """Ragged obsm fields are obs-aligned but ragged within each row."""

    def test_layout_is_kept_and_source_reported_when_the_field_is_ragged(self, adata_awkward):
        """Raggedness is orthogonal to the axis; a comparison keeps the layout; no label applies."""
        engine = AnnDataEngine(adata_awkward)
        compiled = engine.compile(col("awk:a"))
        expected = ("obs", ReadShape.RAGGED, "awk:a")
        assert (compiled.axis, compiled.shape, compiled.column_key) == expected
        out = engine.execute(where(field="awk:a", value=5, operator="eq"))
        assert ak.to_list(out) == [[None], [None, None], [False, True, None], []]
        assert isinstance(engine.execute(select(column=col("awk:a").alias("a"))), ak.Array)

    @pytest.mark.parametrize(
        ("clause", "expected"),
        [
            (("awk:y", ["i", "g"], "in"), [[True], [None, True], [False, None, None], []]),
            (("awk:c", [8, 9], "in"), [[None], [None, False], [True, None, True], []]),
            (("awk:c", [8, 9], "not_in"), [[None], [None, True], [False, None, False], []]),
            (("awk:y", ["j"], "not_in"), [[True], [None, True], [True, None, None], []]),
            (
                ("regular:a", [4, 5], "in"),
                [[False, False], [True, False], [True, False], [False, False]],
            ),
            (("full:a", None, None), [[True], [True, True], [True, True, True], []]),
        ],
        ids=[
            "string-membership",
            "numeric-membership",
            "numeric-not-in",
            "string-not-in",
            "regular-rows-membership",
            "no-op",
        ],
    )
    def test_the_filter_is_elementwise_when_membership_or_a_noop_meets_a_ragged_field(
        self, adata_awkward, clause, expected
    ):
        """Membership and no-op filters are element-wise; missing elements stay missing."""
        assert ak.to_list(AnnDataEngine(adata_awkward).execute(where(*clause))) == expected

    def test_missing_stays_missing_when_membership_meets_a_regular_layout(self, adata_awkward):
        """Equal row lengths keep a missing element missing; ``all`` never passes it."""
        rows = [[None], [1], [9], [3]]
        adata_awkward.obsm["even"] = ak.Array([[{"a": v} for v in row] for row in rows])
        engine = AnnDataEngine(adata_awkward)
        is_in = engine.execute(where("even:a", [1, 9], "in"))
        not_in = engine.execute(where("even:a", [1, 9], "not_in"))
        assert ak.to_list(is_in) == [[None], [True], [True], [False]]
        assert ak.to_list(not_in) == [[None], [False], [False], [True]]
        all_ = engine.execute(agg(where("even:a", [1, 9], "not_in"), "all"))
        np.testing.assert_array_equal(all_, [False, False, False, True])

    @pytest.mark.parametrize(
        ("operator", "value", "expected"),
        [
            pytest.param("ne", 1.0, [[False, None], [None], [True], []], id="ne"),
            pytest.param("not_in", [1.0], [[False, None], [None], [True], []], id="not_in"),
            pytest.param("gt", 1.0, [[False, None], [None], [True], []], id="gt"),
            pytest.param("eq", 1.0, [[True, None], [None], [False], []], id="eq"),
        ],
    )
    def test_a_nan_element_stays_missing_when_a_ragged_float_field_is_compared(
        self, adata_awkward, operator, value, expected
    ):
        """A stored ``NaN`` is missing, so no comparison selects it, the negative ones included.

        ``f:v`` is ``[[1.0, NaN], [NaN], [2.0], []]``.
        """
        adata_awkward.obsm["f"] = _nan_float_field()
        out = AnnDataEngine(adata_awkward).execute(where("f:v", value, operator))
        assert ak.to_list(out) == expected

    def test_the_nan_element_is_skipped_when_a_ragged_float_field_is_selected_or_reduced(
        self, adata_awkward
    ):
        """The data form drops the ``NaN`` and ``all`` never passes a row holding only one.

        A flat ``NaN`` compared pairwise is missing too. ``f:v`` is
        ``[[1.0, NaN], [NaN], [2.0], []]`` and ``m`` is ``[1.0, 1.0, NaN, 1.0]``.
        """
        adata_awkward.obsm["f"] = _nan_float_field()
        adata_awkward.obs["m"] = [1.0, 1.0, np.nan, 1.0]
        engine = AnnDataEngine(adata_awkward)
        selected = engine.select_data(select(column="f:v", where=where("f:v", 1.0, "ne")))
        assert ak.to_list(selected) == [[], [], [2.0], []]
        all_ = engine.execute(agg(where("f:v", [1.0], "not_in"), "all"))
        np.testing.assert_array_equal(all_, [False, False, True, False])
        pairwise = engine.execute(where("f:v", col("m"), "ne"))
        assert ak.to_list(pairwise) == [[False, None], [None], [None], []]

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            ("in", [[False], [None, False], [False, None, None], []]),
            ("not_in", [[True], [None, True], [True, None, None], []]),
        ],
        ids=["in", "not_in"],
    )
    def test_every_present_element_is_decided_when_membership_takes_an_empty_list(
        self, adata_awkward, operator, expected
    ):
        """An empty list matches no present element; a missing element stays missing."""
        out = AnnDataEngine(adata_awkward).execute(where("awk:y", [], operator))
        assert ak.to_list(out) == expected

    @pytest.mark.parametrize(
        ("combine", "value_a", "value_c", "expected", "any_", "all_"),
        [
            pytest.param(
                and_,
                5,
                9,
                [[None], [None, False], [False, None, None], []],
                [False] * 4,
                [False] * 4,
                id="and-different-elements-satisfy-each-side",
            ),
            pytest.param(
                and_,
                4,
                8,
                [[None], [None, False], [True, False, False], []],
                [False, False, True, False],
                [False] * 4,
                id="and-one-element-satisfies-both",
            ),
            pytest.param(
                or_,
                5,
                9,
                [[None], [None, None], [False, True, True], []],
                [False, False, True, False],
                [False] * 4,
                id="or-different-elements-satisfy-each-side",
            ),
        ],
    )
    def test_each_element_combines_three_valued_when_ragged_predicates_connect(
        self, adata_awkward, combine, value_a, value_c, expected, any_, all_
    ):
        """Connectives are element-wise and Kleene: a deciding side outweighs a missing one.

        ``and`` is False where either side is False and ``or`` is True where either side is
        True, whatever the other side holds; otherwise a missing side leaves it missing.
        """
        left = where(field="awk:a", value=value_a, operator="eq")
        right = where(field="awk:c", value=value_c, operator="eq")
        engine = AnnDataEngine(adata_awkward)
        assert ak.to_list(engine.execute(combine(left, right))) == expected
        np.testing.assert_array_equal(engine.execute(agg(combine(left, right), "any")), any_)
        np.testing.assert_array_equal(engine.execute(agg(combine(left, right), "all")), all_)

    def test_missing_stays_missing_when_a_ragged_predicate_is_negated(self, adata_awkward):
        """``not`` inverts each present element and leaves a missing one missing."""
        out = AnnDataEngine(adata_awkward).execute(not_(where("awk:a", 5, "eq")))
        assert ak.to_list(out) == [[None], [None, None], [True, False, None], []]

    @pytest.mark.parametrize(
        ("field", "value", "expected"),
        [
            ("awk:a", 5, [[None], [False, False], [False, True, None], []]),
            ("awk:b", 2, [[None], [False, False], [None, None, False], []]),
        ],
        ids=["row-2-is-group-A-so-the-element-is-kept", "row-1-is-group-B-so-b-2-is-false"],
    )
    def test_the_flat_mask_broadcasts_across_rows_when_combined_with_a_ragged_one(
        self, adata_awkward, field, value, expected
    ):
        """A flat obs mask broadcasts across each ragged row rather than being reduced.

        The flat side is never missing, so it combines three-valued: row 1 is group B, and
        its ``False`` decides ``and`` over every ragged element, missing ones included.
        """
        left = where(field=field, value=value, operator="eq")
        right = where(field="group", value=["A"])
        compiled = AnnDataEngine(adata_awkward).compile(and_(left, right))
        expected_data = (ReadShape.RAGGED, field, "obs")
        assert (compiled.shape, compiled.column_key, compiled.axis) == expected_data
        assert ak.to_list(compiled(adata_awkward)) == expected

    def test_a_flat_true_decides_or_when_the_ragged_row_is_missing_throughout(
        self, adata_awkward
    ):
        """``or`` with a flat ``True`` is ``True`` on every element, so ``any`` keeps the row.

        Rows 0 and 1 hold only missing ``awk:a`` values and have ``score <= 2``; row 2 fails
        the flat side and keeps its ragged reading.
        """
        plan = or_(where("awk:a", 4, "eq"), where("score", 2, "le"))
        engine = AnnDataEngine(adata_awkward)
        expected = [[True], [True, True], [True, False, None], []]
        assert ak.to_list(engine.execute(plan)) == expected
        any_ = engine.execute(agg(plan, "any"))
        np.testing.assert_array_equal(any_, [True, True, True, False])

    def test_the_predicates_combine_elementwise_when_their_layouts_match(self, adata_awkward):
        """Two obsm names sharing a layout combine element-wise."""
        source = adata_awkward.obsm["awk"]
        adata_awkward.obsm["other"] = ak.Array(
            [[{"a": 5} for _ in row] for row in ak.to_list(source["a"])]
        )
        left = where(field="awk:a", value=5, operator="eq")
        right = where(field="other:a", value=5, operator="eq")
        compiled = AnnDataEngine(adata_awkward).compile(and_(left, right))
        out = compiled(adata_awkward)
        assert ak.to_list(out) == [[None], [None, None], [False, True, None], []]
        #
        data = [[{"a": 1}], [{"a": 5}], [{"a": 5}], [{"a": 3}]]
        adata_awkward.obsm["other"] = ak.Array(data)
        with pytest.raises(CompileError, match="different sources"):
            AnnDataEngine(adata_awkward).execute(and_(left, right))

    def test_combination_is_refused_naming_both_sources_when_a_ragged_mask_meets_a_dense_one(
        self, wide
    ):
        """A layer or wide mask has no element per ragged row, so the connective refuses it.

        The message names the broadest operand and the first that cannot align with it, so
        a flat operand that broadcasts across the ragged rows is passed over. A wide store
        is refused at compile.
        """
        engine = AnnDataEngine(wide)
        ragged, layer = where("awk:a", 5, "eq"), where(col(), 4, ">")
        with pytest.raises(CompileError, match=r"different sources \('awk:a' and A\.X\)"):
            engine.execute(and_(ragged, layer))
        with pytest.raises(CompileError, match=r"different sources \('awk:a' and A\.X\)"):
            engine.execute(or_(where("group", "A"), ragged, layer))
        with pytest.raises(CompileError, match=r" sources \('awk:a' and A\.obsm\['X_pca'\]\)"):
            engine.compile(and_(ragged, where("X_pca", 2, ">")))

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            pytest.param(("awk:a", "awk:c"), "awk:a", id="a-then-c"),
            pytest.param(("awk:c", "awk:a"), "awk:c", id="c-then-a"),
            pytest.param(("score", "awk:a"), "awk:a", id="flat-then-ragged"),
        ],
    )
    def test_the_logical_reports_the_first_ragged_key_when_operands_are_ordered(
        self, adata_awkward, fields, expected
    ):
        """The key follows operand order among the ragged operands, whatever a flat one's place."""
        left = where(field=fields[0], value=5, operator="eq")
        right = where(field=fields[1], value=9, operator="eq")
        plan = and_(left, right)
        assert AnnDataEngine(adata_awkward).compile(plan).column_key == expected

    def test_the_operands_stay_distinct_when_they_read_the_same_key(self, adata_awkward):
        """Two predicates over one key combine by their data, not the name they share."""
        left = where(field="awk:a", value=5, operator="eq")
        right = where(field="awk:a", value=4, operator="eq")
        out = AnnDataEngine(adata_awkward).execute(and_(left, right))
        assert ak.to_list(out) == [[None], [None, None], [False, False, None], []]

    def test_no_rows_are_dropped_when_a_ragged_selection_meets_an_empty_field(self, adata):
        """Element selection happens first, and rows are never dropped."""
        expected = [[9.0], [], [9.0, 9.0], [9.0]]
        rows = [[1.0, 9.0], [], [9.0, 3.0, 9.0], [9.0]]
        adata.obsm["awk"] = ak.Array([[{"a": value} for value in row] for row in rows])
        plan = select(column="awk:a", where={"field": "awk:a", "operator": "eq", "value": 9.0})
        assert isinstance(AnnDataEngine(adata).execute(plan), ak.Array)
        assert ak.to_list(AnnDataEngine(adata).execute(plan)) == expected

    def test_a_missing_element_is_skipped_when_a_ragged_predicate_selects(self, adata_awkward):
        """The data form keeps only the ``True`` elements; the mask form keeps ``None``.

        ``awk:a`` is ``[[None], [None, None], [4, 5, None], []]``, so only row 2's second
        element equals 5 and every missing element's predicate is missing.
        """
        engine = AnnDataEngine(adata_awkward)
        plan = select(column="awk:a", where=where("awk:a", 5, "eq"))
        assert ak.to_list(engine.select_data(plan)) == [[], [], [5], []]
        expected_mask = [[None], [None, None], [False, True, None], []]
        assert ak.to_list(engine.select_masks(plan)) == expected_mask


class TestLogicalEvaluation:
    """Boolean combination of flat predicates."""

    @pytest.mark.parametrize(
        ("combine", "left", "right", "expected"),
        [
            pytest.param(and_, ("group", ["A"]), ("score", 2, "gt"), [0, 0, 1, 0], id="and"),
            pytest.param(or_, ("group", ["C"]), ("score", 1, "eq"), [1, 0, 0, 1], id="or"),
        ],
    )
    def test_the_masks_combine_when_a_connective_is_applied(
        self, adata, combine, left, right, expected
    ):
        """``and`` keeps rows both predicates select; ``or`` rows either selects."""
        out = AnnDataEngine(adata).execute(combine(where(*left), where(*right)))
        np.testing.assert_array_equal(np.asarray(out), np.asarray(expected, dtype=bool))

    def test_the_mask_inverts_when_negated(self, adata):
        """``not`` inverts its one operand."""
        out = AnnDataEngine(adata).execute(not_(where("group", ["A"])))
        np.testing.assert_array_equal(np.asarray(out), [False, True, False, True])

    @pytest.mark.parametrize("dtype", list(MISSING_ROW))
    @pytest.mark.parametrize(
        ("other", "expected"),
        [
            pytest.param(("score", 2, "ge"), [True, False, True, False], id="undecided"),
            pytest.param(("score", 2, "gt"), [True, True, True, False], id="false-decides"),
        ],
    )
    def test_not_keeps_missing_missing_when_a_conjunction_has_a_missing_operand(
        self, adata, dtype, other, expected
    ):
        """``and`` with a missing operand is missing unless the other side decides it.

        ``m`` is missing on row 1: ``and`` with a ``True`` stays missing and ``not`` drops
        the row, while ``and`` with a ``False`` is ``False`` and ``not`` keeps it.
        """
        adata, low = _with_missing_row(adata, dtype)
        plan = select(where=not_(and_(where("m", low, "eq"), where(*other))))
        np.testing.assert_array_equal(AnnDataEngine(adata).select_masks(plan), expected)

    def test_not_inverts_a_known_boolean_when_a_reduction_or_a_noop_decides_missing(
        self, adata_awkward
    ):
        """A reduction fills a missing element before ``not``; the no-op keeps every row.

        ``awk:a`` holds only missing elements on rows 0 and 1 and none on row 3, so ``any``
        is ``False`` there and ``not`` keeps them.
        """
        engine = AnnDataEngine(adata_awkward)
        reduced = not_(agg(where("awk:a", 5, "eq"), "any"))
        out = engine.select_masks(select(where=reduced))
        np.testing.assert_array_equal(out, [True, True, False, True])
        #
        noop = select(column="score", where=where("group", None))
        np.testing.assert_array_equal(engine.select_data(noop), [1, 2, 3, 4])

    def test_not_inverts_a_known_boolean_when_a_matrix_row_is_missing_throughout(self, adata):
        """Row 0 of ``X`` is ``NaN`` throughout, so ``any`` is ``False`` and ``not`` keeps it."""
        matrix = adata.X.astype(float)
        matrix[0] = np.nan
        adata.X = matrix
        reduced = not_(agg(where(col(), 4, ">"), "any"))
        out = AnnDataEngine(adata).select_masks(select(where=reduced))
        np.testing.assert_array_equal(out, [True, False, False, False])

    def test_the_logical_raises_when_its_predicates_land_on_different_axes(self, adata):
        """A logical node refuses predicates that land on, or cross into, different axes."""
        left = where(field="score", value=1, operator="gt")
        right = where(field="loadings", table_key="varm", value=1, operator="gt")
        with pytest.raises(CompileError, match="different axes"):
            AnnDataEngine(adata).compile(and_(left, right))

    def test_masks_combine_when_a_pinned_feature_aligns_to_frame_columns_axis(self, adata):
        """A feature pinned on ``var`` reads one value per ``obs``, so it joins an ``obs`` mask."""
        plan = and_(where("score", 1, "gt"), where("var2", 4, "gt"))
        out = AnnDataEngine(adata).execute(plan)
        np.testing.assert_array_equal(np.asarray(out), [False, False, True, True])

    @pytest.mark.parametrize(
        ("left", "expected"),
        [
            pytest.param(("awk:a", 5, "eq"), ReadShape.RAGGED, id="ragged"),
            pytest.param(("X_pca", 2, "gt"), ReadShape.WIDE, id="wide"),
            pytest.param(("score", 1, "gt"), ReadShape.FLAT, id="flat"),
            pytest.param((None, 5, "gt"), ReadShape.SPANNING, id="spanning"),
        ],
    )
    def test_the_combination_takes_the_broadest_shape_when_a_flat_mask_is_anded(
        self, wide, left, expected
    ):
        """A flat mask anded with another takes its shape; a reduction of it is flat."""
        combination = and_(where(*left), where("group", "A"))
        assert AnnDataEngine(wide).compile(combination).shape is expected
        assert AnnDataEngine(wide).compile(agg(combination, "any")).shape is ReadShape.FLAT

    @pytest.mark.parametrize(
        ("axis", "right", "expected", "kept", "reduced"),
        [
            (
                "obs",
                ("group", "A"),
                [[False] * 3] * 2 + [[True] * 3, [False] * 3],
                [6, 7, 8],
                [0, 0, 1, 0],
            ),
            (
                "var",
                ("feature_type", "rna"),
                [[False] * 3] * 2 + [[True, False, True]] * 2,
                [6, 8, 9, 11],
                [1, 0, 1],
            ),
        ],
        ids=["obs", "var"],
    )
    def test_flat_mask_broadcasts_along_the_query_axis_when_combined_with_a_matrix_mask(
        self, adata, axis, right, expected, kept, reduced
    ):
        """A flat mask anded with a layer mask applies to every entry of its row or column."""
        mask = and_(where(col(layer_name="normalized"), 105, ">"), where(*right))
        engine = AnnDataEngine(adata, axis=axis)
        np.testing.assert_array_equal(engine.execute(mask), expected)
        assert engine.select_data(select(where=mask)).compressed().tolist() == kept
        np.testing.assert_array_equal(
            engine.execute(agg(mask, "any")), np.array(reduced, bool)
        )

    def test_var_reduced_mask_broadcasts_along_columns_when_combined_with_a_matrix_mask(
        self, adata
    ):
        """On an ``obs`` plan a mask reduced onto ``var`` applies to every entry of its column."""
        adata.varm["loadings"] = np.array([[0, 1], [2, 3], [4, 5]])
        reduced = agg(where("loadings", 1, ">"), "any")
        expected = [[False, True, True]] * 2 + [[True] * 3] * 2
        for mask in (or_(where(col(), 5, ">"), reduced), or_(reduced, where(col(), 5, ">"))):
            np.testing.assert_array_equal(AnnDataEngine(adata).execute(mask), expected)
        compared = where(col(), agg("loadings", "sum"), ">")
        expected = [[False] * 3, [True, False, False], [True, True, False], [True] * 3]
        np.testing.assert_array_equal(AnnDataEngine(adata).execute(compared), expected)

    def test_combination_is_refused_when_dense_masks_cannot_broadcast(self, wide):
        """A ``(4, 2)`` store mask and a ``(4, 3)`` layer mask share no element-wise shape.

        The store is the broadest operand, so the message names it first whatever its place.
        """
        plan = or_(where(col(), 4, ">"), where("X_pca", 2, ">"))
        with pytest.raises(CompileError, match=r"sources \(A\.obsm\['X_pca'\] and A\.X\)"):
            AnnDataEngine(wide).execute(plan)

    def test_scalar_broadcasts_across_matrix_when_combined_with_a_matrix_mask(self, adata):
        """A reduced-to-scalar mask applies to every entry of the matrix mask."""
        mask = and_(where(col(), 4, ">"), agg(where("score", 2, ">"), "any"))
        expected = [[False] * 3, [False, False, True], [True] * 3, [True] * 3]
        np.testing.assert_array_equal(AnnDataEngine(adata).execute(mask), expected)


class TestAggEvaluation:
    """Reductions over flat columns; the ragged-to-flat boundary is ``TestRaggedReduction``."""

    @pytest.mark.parametrize(
        ("operator", "expected"),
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
    def test_the_column_collapses_to_a_scalar_when_a_reduction_is_applied(
        self, adata, operator, expected
    ):
        """A reduction over a flat column collapses it entirely, so the artifact has no axis."""
        compiled = AnnDataEngine(adata).compile(agg("score", operator))
        assert compiled(adata) == expected
        assert (compiled.return_type, compiled.axis) == ("scalar", None)

    @pytest.mark.parametrize(
        ("axis", "build", "fields", "operator", "expected"),
        [
            ("obs", where, {"value": 5, "operator": ">"}, "any", [False, False, True, True]),
            ("var", where, {"value": 5, "operator": ">"}, "all", [False, False, False]),
            ("obs", col, {}, "sum", [3, 12, 21, 30]),
            ("var", col, {}, "count", [4, 4, 4]),
            ("obs", col, {}, "min", [0, 3, 6, 9]),
            ("var", col, {}, "max", [9, 10, 11]),
        ],
        ids=[
            "any-over-features-per-obs",
            "all-over-observations-per-var",
            "sum-over-features-per-obs",
            "count-over-observations-per-var",
            "min-over-features-per-obs",
            "max-over-observations-per-var",
        ],
    )
    def test_the_layer_collapses_onto_the_query_axis_when_a_whole_layer_reduces(
        self, adata, axis, build, fields, operator, expected
    ):
        """A whole-layer read or predicate reduces along the other axis onto the query axis."""
        layer = build(layer_name="X", **fields)
        compiled = AnnDataEngine(adata, axis=axis).compile(agg(layer, operator))
        assert compiled.axis == axis
        np.testing.assert_array_equal(np.asarray(compiled(adata)), expected)

    def test_return_type_stays_scalar_when_a_reduction_is_compared_and_combined(self, adata):
        """A scalar reduction compared to a literal, or two such anded, stays a scalar."""
        predicate = where(agg("score", "mean"), value=2, operator="gt")
        assert AnnDataEngine(adata).compile(predicate).return_type == "scalar"
        joined = and_(predicate, predicate)
        assert AnnDataEngine(adata).compile(joined).return_type == "scalar"

    def test_the_predicate_is_refused_as_a_mask_when_it_is_scalar(self, adata):
        """A scalar comparison or a bare reduction neither filters a projection nor is a mask."""
        engine = AnnDataEngine(adata)
        predicate = where(agg("score", "mean"), value=2, operator="gt")
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.compile(select(column="score", where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.select_masks(select(where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.compile(Select(column=(col("score"),), where=agg("score", "mean")))

    @pytest.mark.parametrize(
        ("build", "fields", "operator", "expected", "return_type"),
        [
            pytest.param(
                where,
                {"value": 2, "operator": ">"},
                "any",
                [False, True, True, True],
                "values",
                id="any",
            ),
            pytest.param(col, {}, "mean", [0.5, 2.5, 4.5, 6.5], "computed", id="mean"),
        ],
    )
    def test_each_row_reduces_onto_the_obs_axis_when_a_wide_obsm_read_reduces(
        self, wide, build, fields, operator, expected, return_type
    ):
        """``X_pca`` is ``arange(8).reshape(4, 2)``; each cell reduces over its two columns."""
        compiled = AnnDataEngine(wide).compile(agg(build("X_pca", **fields), operator))
        assert (compiled.shape, compiled.axis, compiled.return_type) == (
            ReadShape.FLAT,
            "obs",
            return_type,
        )
        np.testing.assert_array_equal(compiled(wide), expected)

    def test_each_row_reduces_onto_the_var_axis_and_is_refused_beside_obs_when_varm_reduces(
        self, adata
    ):
        """A ``varm`` store reduces to one value per variable, which no obs mask can join."""
        adata.varm["loadings"] = np.array([[0, 1], [2, 3], [4, 5]])
        engine = AnnDataEngine(adata)
        compiled = engine.compile(agg("loadings", "sum"))
        assert (compiled.shape, compiled.axis, compiled.return_type) == (
            ReadShape.FLAT,
            "var",
            "computed",
        )
        np.testing.assert_array_equal(compiled(adata), [1, 5, 9])
        reduced = agg(where("loadings", 1, ">"), "any")
        with pytest.raises(CompileError, match=r"different axes \(obs and var\)"):
            engine.compile(or_(reduced, where("score", 1, ">")))

    @pytest.mark.parametrize(
        ("operator", "expected", "kind"),
        [
            pytest.param("sum", [0, 209, 321, 330], "i", id="sum"),
            pytest.param("count", [0, 2, 3, 3], "i", id="count"),
            pytest.param("mean", [np.nan, 104.5, 107.0, 110.0], "f", id="mean"),
            pytest.param("min", [np.nan, 104.0, 106.0, 109.0], "f", id="min"),
            pytest.param("max", [np.nan, 105.0, 108.0, 111.0], "f", id="max"),
        ],
    )
    def test_each_row_skips_hidden_entries_and_takes_the_identity_when_a_masked_layer_reduces(
        self, adata, operator, expected, kind
    ):
        """An earlier subset hides row 0 of ``normalized`` throughout and ``103`` on row 1.

        A hidden row reads like an empty ragged row: ``sum`` and ``count`` fill ``0``;
        ``mean``, ``min``, and ``max`` fill ``NaN``, promoting integer ``min`` and ``max``.
        The bare and aliased data forms read the same plain array.
        """
        hidden = select(where=where(col(layer_name="normalized"), 103, ">"))
        engine = AnnDataEngine(AnnDataEngine(adata).select_table(hidden))
        reduced = agg(col(layer_name="normalized"), operator)
        out = engine.execute(reduced)
        assert type(out) is np.ndarray
        assert out.dtype.kind == kind
        np.testing.assert_array_equal(out, expected)
        #
        bare = engine.select_data(select(column=reduced))
        aliased = engine.select_data(select(column=reduced.alias(operator)))
        assert type(bare) is np.ndarray
        np.testing.assert_array_equal(bare, expected)
        np.testing.assert_array_equal(np.asarray(aliased), expected)

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param("ne", [False, True, True, True], id="ne"),
            pytest.param("gt", [False, True, True, True], id="gt"),
            pytest.param("lt", [False] * 4, id="lt"),
        ],
    )
    def test_a_hidden_row_never_matches_when_a_masked_reduction_is_compared(
        self, adata, operator, expected
    ):
        """Row 0's ``NaN`` mean is missing, so no comparison selects it, ``ne`` included."""
        hidden = select(where=where(col(layer_name="normalized"), 103, ">"))
        masked = AnnDataEngine(adata).select_table(hidden)
        compared = where(agg(col(layer_name="normalized"), "mean"), 0, operator)
        out = AnnDataEngine(masked).select_masks(select(where=compared))
        np.testing.assert_array_equal(out, expected)

    def test_the_flat_operand_reduces_to_the_identity_scalar_when_hidden_throughout(
        self, adata
    ):
        """``X > 10`` keeps only ``var3`` on row 3, so the pinned ``var2`` is hidden throughout.

        ``mean`` is a plain ``NaN``; an integer ``sum`` stays integer and ``any`` and ``all``
        stay boolean, and ``not`` inverts that known ``False``.
        """
        masked = AnnDataEngine(adata).select_table(select(where=where(col(), 10, ">")))
        engine = AnnDataEngine(masked)
        mean = engine.execute(agg("var2", "mean"))
        assert np.isnan(mean)
        assert not np.ma.isMaskedArray(mean)
        assert engine.execute(agg("var3", "mean")) == 11.0
        #
        total = engine.execute(agg("var2", "sum"))
        assert (total, np.asarray(total).dtype.kind) == (0, "i")
        for operator in ("any", "all"):
            out = engine.execute(agg(where("var2", 0, ">"), operator))
            assert (out, np.asarray(out).dtype.kind) == (False, "b")
        assert engine.execute(not_(agg(where("var2", 0, ">"), "any"))) is np.True_

    def test_each_hidden_row_takes_the_identity_when_a_masked_wide_store_reduces(self, wide):
        """The subset-table form hides ``X_pca <= 2``; row 0 is hidden throughout."""
        plan = select(column="X_pca", where=where("X_pca", 2, ">"))
        engine = AnnDataEngine(AnnDataEngine(wide).select_table(plan))
        for operator, expected in [("mean", [np.nan, 3.0, 4.5, 6.5]), ("sum", [0, 3, 9, 13])]:
            out = engine.execute(agg("X_pca", operator))
            assert type(out) is np.ndarray
            np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        ("operator", "expected", "kind"),
        [
            pytest.param("sum", [0, 209, 321, 330], "f", id="sum"),
            pytest.param("count", [0, 2, 3, 3], "i", id="count"),
            pytest.param("mean", [np.nan, 104.5, 107.0, 110.0], "f", id="mean"),
            pytest.param("min", [np.nan, 104.0, 106.0, 109.0], "f", id="min"),
            pytest.param("max", [np.nan, 105.0, 108.0, 111.0], "f", id="max"),
        ],
    )
    def test_each_row_skips_a_stored_nan_and_takes_the_identity_when_a_float_layer_reduces(
        self, adata, operator, expected, kind
    ):
        """``normalized`` as float holds ``NaN`` on row 0 throughout and at ``103`` on row 1."""
        engine = AnnDataEngine(_with_nan_layer(adata))
        out = engine.execute(agg(col(layer_name="normalized"), operator))
        assert type(out) is np.ndarray
        assert out.dtype.kind == kind
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param("ne", [False, True, True, True], id="ne"),
            pytest.param("gt", [False, True, True, True], id="gt"),
        ],
    )
    def test_the_all_nan_row_never_matches_when_a_nan_reduction_is_compared(
        self, adata, operator, expected
    ):
        """Row 0's all-``NaN`` mean is missing; row 1's mean skips its ``NaN`` and matches."""
        compared = where(agg(col(layer_name="normalized"), "mean"), 0, operator)
        out = AnnDataEngine(_with_nan_layer(adata)).select_masks(select(where=compared))
        np.testing.assert_array_equal(out, expected)

    def test_the_flat_column_reduces_its_present_values_when_it_holds_a_nan(self, adata):
        """``m`` is ``[1, NaN, 3, 1]``, so ``mean`` is ``5 / 3`` and ``count`` is ``3``."""
        adata, _ = _with_missing_row(adata, "float")
        engine = AnnDataEngine(adata)
        assert engine.execute(agg("m", "mean")) == pytest.approx(5 / 3)
        assert engine.execute(agg("m", "count")) == 3

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param("mean", [np.nan, 3.0, 4.5, 6.5], id="mean"),
            pytest.param("sum", [0, 3, 9, 13], id="sum"),
        ],
    )
    def test_each_nan_row_takes_the_identity_when_a_float_wide_store_reduces(
        self, wide, operator, expected
    ):
        """``X_pca`` as float holds ``NaN`` on row 0 throughout and at ``2`` on row 1."""
        wide.obsm["X_pca"] = wide.obsm["X_pca"].astype(float)
        wide.obsm["X_pca"][0] = np.nan
        wide.obsm["X_pca"][1, 0] = np.nan
        out = AnnDataEngine(wide).execute(agg("X_pca", operator))
        assert type(out) is np.ndarray
        np.testing.assert_array_equal(out, expected)

    def test_the_integer_dtype_is_kept_when_nothing_is_missing_in_a_wide_or_spanning_read(
        self, wide
    ):
        """An integer read carries no ``NaN``, so ``min`` keeps its dtype in either shape."""
        engine = AnnDataEngine(wide)
        store = engine.execute(agg("X_pca", "min"))
        layer = engine.execute(agg(col(layer_name="X"), "min"))
        assert (store.dtype.kind, layer.dtype.kind) == ("i", "i")
        np.testing.assert_array_equal(store, [0, 2, 4, 6])
        np.testing.assert_array_equal(layer, [0, 3, 6, 9])


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param(AggregateOperator.ANY, [False, False, True, False], id="any"),
            pytest.param(AggregateOperator.ALL, [False, False, False, False], id="all"),
        ],
    )
    def test_the_ragged_dimension_flattens_and_the_axis_stays_when_a_predicate_reduces(
        self, adata_awkward, operator, expected
    ):
        """The trailing empty row reduces to False under both operators; missing is not True."""
        engine = AnnDataEngine(adata_awkward)
        predicate = where(field="awk:a", value=5, operator="eq")
        compiled = engine.compile(Agg(column=predicate, operator=operator))
        expected_data = (ReadShape.FLAT, "obs", "values")
        assert (compiled.shape, compiled.axis, compiled.return_type) == expected_data
        assert isinstance(compiled(adata_awkward), np.ndarray)
        assert compiled(adata_awkward).dtype == bool
        np.testing.assert_array_equal(compiled(adata_awkward), expected)

    @pytest.mark.parametrize(
        ("operator", "expected", "kind"),
        [
            pytest.param("sum", [0, 0, 9, 0], "i", id="sum"),
            pytest.param("count", [0, 0, 2, 0], "i", id="count"),
            pytest.param("mean", [np.nan, np.nan, 4.5, np.nan], "f", id="mean"),
            pytest.param("min", [np.nan, np.nan, 4.0, np.nan], "f", id="min"),
            pytest.param("max", [np.nan, np.nan, 5.0, np.nan], "f", id="max"),
        ],
    )
    def test_each_row_reduces_its_present_values_and_takes_the_identity_when_none(
        self, adata_awkward, operator, expected, kind
    ):
        """Rows 0-1 are all missing, row 2 mixes ``4, 5`` with a ``None``, row 3 is empty.

        ``sum`` and ``count`` fill with ``0`` and stay integer; ``mean``, ``min``, and
        ``max`` fill with ``NaN`` and become float. ``count`` skips row 2's ``None``.
        """
        compiled = AnnDataEngine(adata_awkward).compile(agg("awk:a", operator))
        expected_data = (ReadShape.FLAT, "obs", "computed")
        assert (compiled.shape, compiled.axis, compiled.return_type) == expected_data
        out = compiled(adata_awkward)
        assert type(out) is np.ndarray
        assert out.dtype.kind == kind
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param("sum", [4.0, 0.0, 0.0, 4.0], id="sum"),
            pytest.param("count", [2, 0, 0, 1], id="count"),
            pytest.param("mean", [2.0, np.nan, np.nan, 4.0], id="mean"),
        ],
    )
    def test_each_row_skips_a_stored_nan_when_a_ragged_float_field_reduces(
        self, adata_awkward, operator, expected
    ):
        """``nan:v`` is ``[[1, NaN, 3], [NaN, NaN], [], [4]]``; a ``NaN`` counts as ``None``."""
        adata_awkward.obsm["nan"] = ak.Array(
            [
                [{"v": 1.0}, {"v": np.nan}, {"v": 3.0}],
                [{"v": np.nan}, {"v": np.nan}],
                [],
                [{"v": 4.0}],
            ]
        )
        out = AnnDataEngine(adata_awkward).execute(agg("nan:v", operator))
        assert type(out) is np.ndarray
        np.testing.assert_array_equal(out, expected)

    def test_all_reduces_over_values_and_empty_to_false_when_ragged(self, adata_awkward):
        """A row reduces over its present values; an all-missing or empty row is never kept."""
        clause = agg(where("awk:a", value=0, operator="ge"), "all")
        out = AnnDataEngine(adata_awkward).execute(clause)
        np.testing.assert_array_equal(np.asarray(out), [False, False, True, False])

    def test_logical_stays_ragged_only_when_reduced_mask_combines(self, adata_awkward):
        """A reduced mask with a flat one is flat; with a still-ragged one it broadcasts.

        The broadcast reduced mask is never missing, so its ``False`` on rows 0 and 1
        decides ``and`` over the missing ``awk:c`` elements there.
        """
        engine = AnnDataEngine(adata_awkward)
        ragged = where(field="awk:a", value=5, operator="eq")
        reduced = Agg(column=ragged, operator=AggregateOperator.ANY)
        flat = select(where=and_(reduced, where(field="group", value="A")))
        assert engine.compile(flat.where).shape is ReadShape.FLAT
        np.testing.assert_array_equal(engine.select_masks(flat), [False, False, True, False])
        still_ragged = where(field="awk:c", value=9, operator="eq")
        assert engine.compile(and_(ragged, still_ragged)).shape is ReadShape.RAGGED
        compiled = engine.compile(and_(reduced, still_ragged))
        assert compiled.shape is ReadShape.RAGGED
        expected = [[False], [False, False], [False, None, True], []]
        assert ak.to_list(compiled(adata_awkward)) == expected

    def test_the_flat_column_is_filtered_when_the_ragged_mask_is_reduced_and_refused_otherwise(
        self, adata_awkward
    ):
        """Once reduced, a ragged predicate is a normal obs mask; unreduced it is refused."""
        engine = AnnDataEngine(adata_awkward)
        predicate = where(field="awk:a", value=5, operator="eq")
        reduced = Agg(column=predicate, operator=AggregateOperator.ANY)
        out = engine.execute(Select(column=(col("group"),), where=reduced))
        np.testing.assert_array_equal(np.asarray(out), ["A"])
        with pytest.raises(CompileError, match="the mask reads ragged 'awk:a'"):
            engine.compile(Select(column=(col("group"),), where=predicate))


class TestInstanceKeyTracking:
    """An asserted grain survives only a ragged reduction, and labels nothing."""

    def test_the_grain_is_kept_when_a_ragged_read_reduces_and_cleared_otherwise(
        self, adata, adata_awkward
    ):
        """A flat or 2-D reduction clears the grain; a ragged one stays row-aligned and keeps it."""
        compiled = AnnDataEngine(adata).compile(agg("score", "mean", instance_key="cell_id"))
        assert compiled.instance_key is None
        layer = col(layer_name="normalized", instance_key="cell_id")
        assert AnnDataEngine(adata).compile(agg(layer, "any")).instance_key is None
        ragged = where(col("awk:a", instance_key="cell_id"), 5, "eq")
        compiled = AnnDataEngine(adata_awkward).compile(agg(ragged, "any"))
        assert compiled.instance_key == "cell_id"

    def test_the_projection_is_unlabeled_when_a_grain_is_asserted(self, adata):
        """An asserted grain labels neither the bare read nor the frame of several columns."""
        engine = AnnDataEngine(adata)
        out = engine.execute(Select(column=(col("score", instance_key="cell_id"),)))
        assert isinstance(out, pd.api.extensions.ExtensionArray)
        np.testing.assert_array_equal(np.asarray(out), [1, 2, 3, 4])
        plan = select(column=[col("group"), col("score", instance_key=("regions", "cell_id"))])
        assert list(engine.execute(plan).columns) == ["group", "score"]
        np.testing.assert_array_equal(engine.execute(plan).index, [0, 1, 2, 3])


class TestSelectEvaluation:
    """Projection with an optional filter."""

    def test_the_projection_keeps_its_categories_and_the_source_is_untouched_when_filtered(
        self, adata
    ):
        """A filter narrows a categorical's values, keeps its category list, and mutates nothing."""
        engine = AnnDataEngine(adata)
        expr = engine.compile(select(field="group", value=["A", "B"]))
        np.testing.assert_array_equal(np.asarray(expr(adata)), ["A", "B", "A"])
        np.testing.assert_array_equal(np.asarray(adata.obs["group"]), ["A", "B", "A", "C"])
        #
        out = engine.select_data(select(column="group", where={"group": "A"}))
        assert list(out) == ["A", "A"]
        assert list(out.categories) == ["A", "B", "C"]

    def test_the_matrix_is_returned_when_the_column_or_select_is_empty(self, adata):
        """An empty column or select returns the matrix by default."""
        array = np.arange(12).reshape(4, 3)
        out = AnnDataEngine(adata).execute(Select(column=col()))
        np.testing.assert_array_equal(array, out)
        np.testing.assert_array_equal(array, AnnDataEngine(adata).execute(Select()))

    @pytest.mark.parametrize(
        ("axis", "predicate", "expected"),
        [
            ("obs", {"group": "A"}, [[0, 1, 2], [6, 7, 8]]),
            ("var", {"feature_type": "rna"}, [[0, 2], [3, 5], [6, 8], [9, 11]]),
        ],
        ids=["obs", "var"],
    )
    def test_the_matrix_is_cut_along_the_query_axis_when_only_a_filter_is_given(
        self, adata, axis, predicate, expected
    ):
        """A filter-only plan returns the primary matrix of the rows or columns it keeps."""
        out = AnnDataEngine(adata, axis=axis).select_data(select(where=predicate))
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        ("axis", "column", "predicate", "expected"),
        [
            ("obs", {"field": "score", "agg": "mean"}, {"group": "A"}, 2.0),
            ("obs", {"layer_name": "X", "agg": "mean"}, {"group": "A"}, [1.0, 7.0]),
            ("var", {"layer_name": "X", "agg": "mean"}, {"feature_type": "rna"}, [4.5, 6.5]),
        ],
        ids=["scalar-of-a-flat-column", "matrix-onto-obs", "matrix-onto-var"],
    )
    def test_the_reduction_summarizes_the_kept_rows_when_filtered(
        self, adata, axis, column, predicate, expected
    ):
        """A flat filter restricts the relation before a projected reduction reads it."""
        plan = select(column=column, where=predicate)
        out = AnnDataEngine(adata, axis=axis).select_data(plan)
        np.testing.assert_allclose(out, expected)

    def test_the_unprojected_matrix_is_masked_when_the_filter_spans_and_refused_when_ragged(
        self, adata_awkward
    ):
        """With nothing projected a spanning filter masks the matrix; a ragged one is refused."""
        engine = AnnDataEngine(adata_awkward)
        plan = select(where={"layer_name": "X", "operator": "gt", "value": 5})
        assert np.ma.isMaskedArray(engine.select_data(plan))
        expected = [[True] * 3, [True] * 3, [False] * 3, [False] * 3]
        assert np.asarray(engine.select_data(plan).mask).tolist() == expected
        assert engine.select_data(plan).compressed().tolist() == [6, 7, 8, 9, 10, 11]
        with pytest.raises(
            CompileError,
            match=r"projection reads spanning A\.X and the mask reads ragged 'awk:a'",
        ):
            engine.select_data(select(where={"field": "awk:a", "value": 5, "operator": "eq"}))

    def test_the_select_is_refused_when_it_groups_even_with_nothing_projected(self, adata):
        """A ``groupby`` is refused even when nothing is projected."""
        with pytest.raises(NotImplementedError, match="groupby"):
            AnnDataEngine(adata).select_data(Select(groupby=(col("group"),)))

    @pytest.mark.parametrize(
        ("value", "rows"),
        [(None, [0, 1, 2, 3]), (["A"], [0, 2])],
        ids=["unfiltered", "filtered"],
    )
    def test_one_frame_is_returned_when_several_columns_are_projected(
        self, adata, value, rows
    ):
        """A multi-column projection yields one frame of named columns keyed by source row."""
        predicate = None if value is None else where(field="group", value=value, operator="in")
        plan = Select(column=(col("group"), col("score")), where=predicate)
        out = AnnDataEngine(adata).compile(plan)(adata)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["group", "score"]
        expected = np.asarray(["A", "B", "A", "C"])
        np.testing.assert_array_equal(np.asarray(out["group"]), expected[rows])
        np.testing.assert_array_equal(np.asarray(out["score"]), np.array([1, 2, 3, 4])[rows])
        np.testing.assert_array_equal(out.index, rows)
        assert out["score"].dtype.kind in "iuf"
        assert isinstance(out["group"].dtype, pd.CategoricalDtype)

    def test_the_axis_index_holds_the_kept_names_when_projected_beside_a_column(self, adata):
        """An axis index read by name sits in the frame at the kept rows, keyed by source row."""
        adata.obs.index.name = "obs_id"
        plan = select(column=["obs_id", "score"], where=where("score", 3, ">="))
        out = AnnDataEngine(adata).select_data(plan)
        assert out["obs_id"].tolist() == ["obs3", "obs4"]
        assert out["score"].tolist() == [3, 4]
        np.testing.assert_array_equal(out.index, [2, 3])

    def test_the_output_is_labeled_and_its_values_unchanged_when_aliased(self, adata):
        """An alias sets the output name wherever a label applies; values are unaffected."""
        engine = AnnDataEngine(adata)
        column = col("group").alias("g")
        assert engine.compile(column).label == "g"
        np.testing.assert_array_equal(np.asarray(engine.execute(column)), ["A", "B", "A", "C"])
        out = engine.execute(select(column=column))
        assert isinstance(out, pd.Series)
        assert out.name == "g"
        np.testing.assert_array_equal(out.to_numpy(), ["A", "B", "A", "C"])
        filtered = select(column=col("score").alias("s"), where=where("score", 2, ">="))
        out = engine.execute(filtered)
        assert out.name == "s"
        assert out.tolist() == [2, 3, 4]
        plan = select(column=[col("group").alias("phenotype"), col("score")])
        assert list(engine.execute(plan).columns) == ["phenotype", "score"]
        adata.obsm["X_pca"] = np.arange(8).reshape(4, 2)
        wide = engine.execute(select(column=col("X_pca").alias("pca")))
        assert isinstance(wide, np.ndarray)
        np.testing.assert_array_equal(wide, [[0, 1], [2, 3], [4, 5], [6, 7]])
        np.testing.assert_array_equal(engine.execute(select(column=col().alias("x"))), adata.X)

    def test_the_frame_holds_two_columns_when_the_same_field_is_projected_twice(self, adata):
        """Projecting one field twice yields two frame columns, not a collapsed one."""
        out = AnnDataEngine(adata).execute(select(column=["score", "score"]))
        assert out.shape == (4, 2)
        np.testing.assert_array_equal(np.asarray(out), [[1, 1], [2, 2], [3, 3], [4, 4]])

    def test_the_reductions_project_as_one_labeled_row_when_both_are_scalar(self, adata):
        """Scalar reductions project as one labeled row instead of crashing."""
        left = agg("score", "mean").alias("mean_score")
        right = agg("score", "any").alias("any_score")
        out = AnnDataEngine(adata).execute(select(column=[left, right]))
        assert list(out.columns) == ["mean_score", "any_score"]
        assert len(out) == 1
        assert out["mean_score"].iloc[0] == 2.5

    def test_a_spanning_mask_masks_the_projection_when_it_is_a_layer_and_is_refused_otherwise(
        self, adata
    ):
        """A layer mask masks a layer in shape; a flat column or its scalar has no row shape."""
        spanning = {"layer_name": "X", "operator": "gt", "value": 5}
        plan = select(column={"layer_name": "normalized"}, where=spanning)
        assert np.ma.isMaskedArray(AnnDataEngine(adata).execute(plan))
        assert AnnDataEngine(adata).execute(plan).shape == (4, 3)
        #
        mask = [[True] * 3, [True] * 3, [False] * 3, [False] * 3]
        assert np.asarray(AnnDataEngine(adata).execute(plan).mask).tolist() == mask
        #
        expected = [106, 107, 108, 109, 110, 111]
        assert AnnDataEngine(adata).execute(plan).compressed().tolist() == expected
        #
        with pytest.raises(
            CompileError,
            match=r"projection reads flat A\.obs\['score'\] and the mask reads spanning",
        ):
            AnnDataEngine(adata).compile(select(column="score", where=spanning))
        reduced = select(column={"field": "score", "agg": "mean"}, where=spanning)
        with pytest.raises(CompileError, match="mask of an incompatible shape"):
            AnnDataEngine(adata).compile(reduced)

    def test_a_hidden_entry_never_matches_when_a_masked_layer_is_compared(self, adata):
        """An earlier subset hides rows 0 and 1 of ``normalized``; no comparison selects them.

        The mask form is a plain boolean array ``False`` at every hidden entry, under ``not``
        too, and the data form composes the read's own mask with the filter's.
        """
        hidden = select(where=where(col(layer_name="normalized"), 105, ">"))
        masked = AnnDataEngine(adata).select_table(hidden)
        engine = AnnDataEngine(masked)
        layer = col(layer_name="normalized")
        expected = [[False] * 3] * 2 + [[True] * 3] * 2
        for predicate in (where(layer, 200, "<"), not_(where(layer, 0, "<"))):
            out = engine.select_masks(select(where=predicate))
            assert type(out) is np.ndarray
            np.testing.assert_array_equal(out, expected)
        #
        out = engine.select_data(select(column=layer, where=where(layer, 110, "<")))
        assert out.compressed().tolist() == [106, 107, 108, 109]
        assert np.ma.getmaskarray(out).tolist() == [[True] * 3] * 2 + [
            [False] * 3,
            [False, True, True],
        ]

    @pytest.mark.parametrize(
        ("predicate", "expected"),
        [
            (
                {"field": "awk:a", "value": 5, "operator": "eq"},
                [[None], [None, None], [False, True, None], []],
            ),
            (
                {"layer_name": "X", "operator": "gt", "value": 5},
                [[False] * 3, [False] * 3, [True] * 3, [True] * 3],
            ),
        ],
        ids=["ragged", "spanning"],
    )
    def test_the_mask_form_keeps_the_filters_shape_when_a_flat_column_is_projected(
        self, adata_awkward, predicate, expected
    ):
        """``select_masks`` returns a ragged or 2-D mask beside a projection it never applies."""
        plan = select(column="score", where=predicate)
        assert ak.to_list(AnnDataEngine(adata_awkward).select_masks(plan)) == expected


WIDE_HIDDEN = [[True, True], [True, False], [False, False], [False, False]]
"""The elements of ``X_pca = arange(8).reshape(4, 2)`` that ``X_pca > 2`` fails."""


class TestWideFilter:
    """A mask read from a dense multi-column ``obsm`` store selects within that store."""

    def test_the_store_is_masked_in_shape_when_the_plan_projects_it(self, wide):
        """The data form masks the failing elements; the mask form returns the 2-D mask."""
        plan = select(column="X_pca", where=where("X_pca", 2, ">"))
        assert np.ma.isMaskedArray(AnnDataEngine(wide).select_data(plan))
        assert np.asarray(AnnDataEngine(wide).select_data(plan).mask).tolist() == WIDE_HIDDEN
        assert AnnDataEngine(wide).select_data(plan).compressed().tolist() == [3, 4, 5, 6, 7]
        assert (~AnnDataEngine(wide).select_masks(plan)).tolist() == WIDE_HIDDEN
        assert not np.ma.isMaskedArray(wide.obsm["X_pca"])

    def test_the_store_is_masked_when_the_flat_side_is_on_the_left(self, wide):
        """``score < X_pca`` carries the store's key and masks it like ``X_pca > score``."""
        plan = select(column="X_pca", where=where("score", col("X_pca"), "<"))
        engine = AnnDataEngine(wide)
        assert engine.compile(plan.where).column_key == acc.A.obsm["X_pca"]
        assert np.asarray(engine.select_data(plan).mask).tolist() == WIDE_HIDDEN
        assert engine.select_data(plan).compressed().tolist() == [3, 4, 5, 6, 7]

    @pytest.mark.parametrize(
        ("column", "name"),
        [(None, "'X'"), ("score", "'score'"), ("X_umap", "'X_umap'")],
        ids=["nothing-projected", "flat-column", "another-store"],
    )
    def test_the_data_form_is_refused_and_the_mask_returned_when_the_store_is_not_projected(
        self, wide, column, name
    ):
        """Only a projection of ``X_pca`` has a shape for its mask; the mask stands alone."""
        plan = select(column=column, where=where("X_pca", 2, ">"))
        with pytest.raises(
            CompileError,
            match=rf"Cannot filter {name} with a mask of an incompatible shape: .* and the "
            r"mask reads wide A\.obsm\['X_pca'\]",
        ):
            AnnDataEngine(wide).select_data(plan)
        assert (~AnnDataEngine(wide).select_masks(plan)).tolist() == WIDE_HIDDEN

    def test_a_flat_projection_keeps_the_rows_when_the_store_mask_is_reduced(self, wide):
        """``any`` over ``X_pca > 2`` keeps rows 1-3, the remedy the wide-filter error names."""
        plan = select(column="score", where=agg(where("X_pca", 2, ">"), "any"))
        np.testing.assert_array_equal(
            np.asarray(AnnDataEngine(wide).select_data(plan)), [2, 3, 4]
        )


OTHER_AXIS_STORES = {
    "ragged": ({"field": "awk:a"}, [[None], [None, None], [4, 5, None], []]),
    "wide": ({"field": "X_pca"}, [[0, 1], [2, 3], [4, 5], [6, 7]]),
    "wide-reduced": ({"field": "X_pca", "agg": "mean"}, [0.5, 2.5, 4.5, 6.5]),
}
"""Each ``obsm`` projection a ``var`` filter does not reach, with its whole read."""

ON_GENE = {"gene_id": "ENSG1"}
"""A ``var`` filter keeping ``var1``."""


class TestQueryAxisFilterReach:
    """In the data form a query-axis filter must reach every projection beside it."""

    @pytest.mark.parametrize(
        ("axis", "column", "plan_where", "sampleid", "name", "bound"),
        [
            ("var", {"field": "awk:a"}, ON_GENE, None, "awk:a", "obs"),
            ("var", {"field": "X_pca"}, ON_GENE, None, "X_pca", "obs"),
            ("var", {"field": "X_pca", "agg": "mean"}, ON_GENE, None, "X_pca", "obs"),
            ("var", {"field": "X_pca"}, ON_GENE, "test", "X_pca", "obs"),
            ("obs", {"field": "loadings"}, {"score": 2}, None, "loadings", "var"),
        ],
        ids=["ragged", "wide", "wide-reduced", "wide-beside-a-restriction", "varm"],
    )
    def test_the_data_form_is_refused_when_a_projection_is_bound_to_the_other_axis(
        self, both_axes, axis, column, plan_where, sampleid, name, bound
    ):
        """A query-axis filter cannot cut an other-axis store, even once a restriction runs."""
        engine = AnnDataEngine(both_axes, axis=axis)
        plan = engine.on_sampleid(select(column=column, where=plan_where), sampleid)
        with pytest.raises(
            CompileError,
            match=rf"does not reach the projection '{name}', which is bound to the '{bound}' "
            rf"axis; query along the '{bound}' axis, or project a read the filter reaches",
        ):
            engine.select_data(plan)

    @pytest.mark.parametrize(
        ("plan_where", "sampleid", "rows"),
        [
            pytest.param(None, None, slice(None), id="no-filter"),
            pytest.param({"gene_id": None}, None, slice(None), id="no-op"),
            pytest.param(None, "test", slice(2), id="sample-restriction"),
        ],
    )
    @pytest.mark.parametrize("store", list(OTHER_AXIS_STORES))
    def test_the_other_axis_store_is_whole_or_restricted_when_no_query_axis_filter_applies(
        self, both_axes, store, plan_where, sampleid, rows
    ):
        """No filter or the no-op returns the whole store; a restriction cuts its rows."""
        column, whole = OTHER_AXIS_STORES[store]
        engine = AnnDataEngine(both_axes, axis="var")
        plan = engine.on_sampleid(select(column=column, where=plan_where), sampleid)
        out = engine.select_data(plan)
        read = ak.to_list(out) if isinstance(out, ak.Array) else np.asarray(out).tolist()
        assert read == whole[rows]

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            pytest.param(None, [[0, 2], [3, 5], [6, 8], [9, 11]], id="matrix"),
            pytest.param("loadings", [[0, 1], [4, 5]], id="varm"),
        ],
    )
    def test_the_matrix_and_a_varm_store_are_cut_along_var_when_a_var_filter_applies(
        self, both_axes, column, expected
    ):
        """A read spanning both axes or bound to ``var`` is reached by a ``var`` filter."""
        plan = select(column=column, where=where("gene_id", ["ENSG1", "ENSG2"], "in"))
        out = AnnDataEngine(both_axes, axis="var").select_data(plan)
        np.testing.assert_array_equal(out, expected)


class TestCompileOnceExecuteMany:
    """The artifact is reusable, which is the point of compiling."""

    def test_artifact_runs_on_any_table_when_schema_is_shared(self, adata, adata_awkward):
        """A plan compiled against a schema executes on any table sharing it."""
        compiled = AnnDataEngine(adata).compile(where(field="group", value=["A"]))
        out = np.asarray(compiled(adata))
        np.testing.assert_array_equal(out, [True, False, True, False])
        awk = np.asarray(compiled(adata_awkward))
        np.testing.assert_array_equal(awk, [True, False, True, False])

    @pytest.mark.parametrize(
        ("field", "value", "expected_axis"),
        [("group", ["A"], "obs"), ("gene_id", ["ENSG1"], "var")],
        ids=["obs-column", "var-column"],
    )
    def test_the_artifact_carries_the_axis_and_return_type_when_compiled(
        self, adata, field, value, expected_axis
    ):
        """The artifact carries the axis, shape and return_type callers need."""
        col_expr = where(field=field, value=value)
        compiled = AnnDataEngine(adata, axis=expected_axis).compile(col_expr)
        expected = (expected_axis, ReadShape.FLAT, "values")
        assert (compiled.axis, compiled.shape, compiled.return_type) == expected


class TestSampleRestriction:
    """``on_sampleid`` restricts a plan to the sample when the table carries it."""

    def test_the_plan_is_restricted_to_the_sample_when_the_table_carries_it(self, adata):
        """The sample filter is anded onto the plan's own, or is the whole filter."""
        engine = AnnDataEngine(adata)
        plan = select(column="score", where=where("score", 1, ">"))
        assert engine.on_sampleid(plan, "test").where == plan.where & where("sampleid", "test")
        unfiltered = engine.on_sampleid(select(column="score"), "test")
        assert unfiltered.where == where("sampleid", "test")

    def test_the_plan_is_returned_unchanged_with_a_warning_when_the_sample_is_not_carried(
        self, adata, caplog
    ):
        """An uncarried sample stands down and names itself in the sidus log."""
        plan = select(column="score")
        with caplog.at_level("WARNING", logger="sidus"):
            assert AnnDataEngine(adata).on_sampleid(plan, "absent") == plan
        assert "Sample 'absent' is not among the values of the sample column" in caplog.text

    @pytest.mark.parametrize(
        ("drop", "sampleid", "plan_where"),
        [
            pytest.param([], None, None, id="no-sample"),
            pytest.param(["sampleid"], "test", None, id="no-sample-column"),
            pytest.param([], "test", {"sampleid": "other"}, id="sample-filtered"),
            pytest.param([], "absent", {"sampleid": "other"}, id="uncarried-sample-filtered"),
        ],
    )
    def test_the_plan_is_returned_unchanged_silently_when_the_restriction_stands_down(
        self, adata, caplog, drop, sampleid, plan_where
    ):
        """No sample, no sample column, or the plan's own sample filter leave the plan be."""
        adata.obs = adata.obs.drop(columns=drop)
        plan = select(column="score", where=plan_where)
        with caplog.at_level("WARNING", logger="sidus"):
            assert AnnDataEngine(adata).on_sampleid(plan, sampleid) == plan
        assert not caplog.records


class TestRegionRestriction:
    """``on_region`` restricts a plan to the element's rows of a table annotating several."""

    def test_the_plan_is_restricted_to_region_when_the_table_declares_it(self, two_samples):
        """The region filter is anded onto the plan's own, or is the whole filter."""
        engine = AnnDataEngine(two_samples)
        plan = select(column="score", where=where("score", 1, ">"))
        restricted = engine.on_region(plan, "test_shapes")
        assert restricted.where == plan.where & where("regions", "test_shapes")
        unfiltered = engine.on_region(select(column="score"), "test_shapes")
        assert unfiltered.where == where("regions", "test_shapes")

    @pytest.mark.parametrize(
        ("drop", "region", "plan_where"),
        [
            pytest.param(["spatialdata_attrs"], "test_shapes", None, id="no-region-key"),
            pytest.param([], "absent_shapes", None, id="region-not-declared"),
            pytest.param([], None, None, id="no-region"),
            pytest.param([], "test_shapes", {"regions": "other_shapes"}, id="region-filtered"),
        ],
    )
    def test_the_plan_is_returned_unchanged_silently_when_the_restriction_stands_down(
        self, two_samples, caplog, drop, region, plan_where
    ):
        """No region key, an undeclared region, or a user's region filter leaves the plan be."""
        for key in drop:
            del two_samples.uns[key]
        plan = select(column="score", where=plan_where)
        with caplog.at_level("WARNING", logger="sidus"):
            assert AnnDataEngine(two_samples).on_region(plan, region) == plan
        assert not caplog.records


class TestRelationRestriction:
    """A conjunct aligned to the opposite axis restricts the relation every form reads."""

    @pytest.mark.parametrize(
        ("restriction", "value"),
        [("on_sampleid", "test"), ("on_region", "test_shapes")],
        ids=["sample", "region"],
    )
    def test_every_form_reads_the_kept_rows_when_a_var_axis_plan_is_restricted(
        self, two_samples, restriction, value
    ):
        """The matrix and copy hold the kept rows and the mask stays ``var``-length."""
        engine = AnnDataEngine(two_samples, axis="var")
        plan = getattr(engine, restriction)(select(where=where("feature_type", "rna")), value)
        table = engine.select_table(plan)

        np.testing.assert_array_equal(engine.select_data(plan), [[0, 2], [3, 5]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, True])
        np.testing.assert_array_equal(table.X, [[0, 2], [3, 5]])
        assert list(table.obs["sampleid"].cat.categories) == ["test"]

    def test_var_meta_conjunct_cuts_the_matrix_columns_when_the_plan_is_on_obs(self, adata):
        """A ``var``-frame predicate restricts the columns an ``obs``-axis plan reads."""
        plan = select(where=where("score", 1, ">") & where("feature_type", "rna"))
        out = AnnDataEngine(adata).select_data(plan)
        np.testing.assert_array_equal(out, [[3, 5], [6, 8], [9, 11]])

    @pytest.mark.parametrize(
        ("operator", "reducer", "negate"),
        [
            pytest.param(">", "any", False, id="reduced"),
            pytest.param("<=", "all", True, id="negated"),
        ],
    )
    def test_varm_reduced_conjunct_cuts_the_matrix_columns_when_the_plan_is_on_obs(
        self, adata, operator, reducer, negate
    ):
        """``any`` over ``loadings > 1``, or its negated complement, keeps ``var2`` and ``var3``."""
        adata.varm["loadings"] = np.array([[0, 1], [2, 3], [4, 5]])
        engine = AnnDataEngine(adata)
        conjunct = agg(where("loadings", 1, operator), reducer)
        plan = select(where=where("score", 1, ">") & (not_(conjunct) if negate else conjunct))
        np.testing.assert_array_equal(engine.select_data(plan), [[4, 5], [7, 8], [10, 11]])
        np.testing.assert_array_equal(engine.select_masks(plan), [False, True, True, True])
        assert list(engine.select_table(plan).var_names) == ["var2", "var3"]

    def test_ragged_reduced_conjunct_cuts_the_obs_rows_when_the_plan_is_on_var(
        self, adata_awkward
    ):
        """``any`` over ``awk:a == 5`` keeps only the third row in every form."""
        engine = AnnDataEngine(adata_awkward, axis="var")
        reduced = agg(where("awk:a", 5, "eq"), "any")
        plan = select(where=reduced & where("gene_id", "ENSG1"))
        np.testing.assert_array_equal(engine.select_data(plan), [[6]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, False])
        assert list(engine.select_table(plan).obs_names) == ["obs3"]

    def test_spanning_mask_holds_the_kept_rows_when_a_var_axis_plan_is_restricted(
        self, two_samples
    ):
        """``X > 2`` under sample ``test`` is a mask over its two rows by every var."""
        engine = AnnDataEngine(two_samples, axis="var")
        spanning = {"layer_name": "X", "operator": "gt", "value": 2}
        plan = engine.on_sampleid(select(where=spanning), "test")
        expected = [[False, False, False], [True, True, True]]
        np.testing.assert_array_equal(engine.select_masks(plan), expected)

    def test_varm_wide_mask_holds_the_kept_var_rows_when_an_obs_axis_plan_is_restricted(
        self, both_axes
    ):
        """``loadings > 1`` under a ``var1``/``var3`` restriction is their rows by width."""
        kept = where("gene_id", ["ENSG1", "ENSG2"], "in")
        plan = select(where=where("loadings", 1, ">") & kept)
        out = AnnDataEngine(both_axes).select_masks(plan)
        np.testing.assert_array_equal(out, [[False, False], [True, True]])

    @pytest.mark.parametrize(
        ("axis", "predicate", "sampleid"),
        [
            pytest.param("obs", {"feature_type": "rna"}, None, id="obs-var-meta"),
            pytest.param("var", {"score": 2}, None, id="var-obs-meta"),
            pytest.param("var", None, "test", id="var-sample"),
        ],
    )
    def test_mask_is_none_when_the_plan_only_restricts(
        self, two_samples, axis, predicate, sampleid
    ):
        """A filter consumed whole as a restriction leaves nothing to mask on the query axis."""
        engine = AnnDataEngine(two_samples, axis=axis)
        plan = select(where=predicate)
        plan = plan if sampleid is None else engine.on_sampleid(plan, sampleid)
        assert engine.select_masks(plan) is None

    def test_the_conjunct_is_refused_when_it_mixes_both_axes(self, adata):
        """A conjunct reading ``var`` and ``obs`` columns together compiles, and fails, as is."""
        plan = select(where=where("feature_type", "rna") | where("score", 1, ">"))
        with pytest.raises(CompileLookUpError):
            AnnDataEngine(adata).select_data(plan)


class TestEngineRefusesJoinedPlans:
    """A plan carrying a relational join is refused at every engine entry point."""

    @pytest.mark.parametrize(
        "name", ["select_data", "select_masks", "select_table", "on_sampleid", "on_region"]
    )
    def test_every_entry_point_refuses_the_plan_when_it_carries_a_join(self, adata, name):
        """Each selection and restriction entry refuses a bound join before compiling it."""
        right = Column(field="cell_id", table_name="t")
        plan = Select(join=Join(left=Column(field="cell_id"), right=right))
        with pytest.raises(NotImplementedError, match="relational join"):
            getattr(AnnDataEngine(adata), name)(plan)


class TestEngineRefusesBareNodes:
    """The selection entry points take a plan; ``compile`` takes any expression."""

    @pytest.mark.parametrize(
        "name", ["select_data", "select_masks", "select_table", "on_sampleid", "on_region"]
    )
    def test_every_entry_point_refuses_the_input_when_it_is_not_a_plan(self, adata, name):
        """A bare predicate and a raw plan mapping are refused rather than wrapped."""
        entry_point = getattr(AnnDataEngine(adata), name)
        with pytest.raises(QueryPlanTypeError, match="take a plan; got a 'where'"):
            entry_point(where("group", "A"))
        with pytest.raises(QueryPlanTypeError, match="take a plan; got a 'dict'"):
            entry_point(select(where=where("group", "A")).model_dump())

    def test_a_bare_column_compiles_when_handed_to_compile(self, adata):
        """``compile`` lowers a bare column, as the coordinator's existence check needs."""
        compiled = AnnDataEngine(adata).compile(col("group"))
        assert list(compiled(adata)) == ["A", "B", "A", "C"]
