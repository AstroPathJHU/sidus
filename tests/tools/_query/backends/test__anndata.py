"""Behavior tests for the AnnData query backend: what compiles and what it computes."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from anndata import acc

from sidus.logging.exceptions import CompileError, CompileLookUpError
from sidus.tools._query import agg, and_, col, not_, or_, select, where
from sidus.tools._query._expr import Agg, Column, Join, Select
from sidus.tools._query._types import AggregateOperator, ReadShape
from sidus.tools._query.backends._anndata import AnnDataEngine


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
            pytest.param("score", "between", [1, 2], [True, True, False, False], id="between"),
            pytest.param("group", None, None, [True] * 4, id="noop"),
        ],
    )
    def test_operator_to_mask_when_evaluated(self, adata, field, operator, value, expected):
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
        with pytest.raises(CompileError, match="Cannot filter 'score' with a"):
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
            pytest.param("score", "ne", "x", "numeric", "string", id="flat-int-ne-string"),
            pytest.param("score", "in", ["x"], "numeric", "string", id="flat-int-in"),
            pytest.param("score", "not_in", ["x"], "numeric", "string", id="flat-int-not_in"),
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
        """Membership and no-op filters are element-wise; missing elements read False."""
        assert ak.to_list(AnnDataEngine(adata_awkward).execute(where(*clause))) == expected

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

    def test_combination_is_refused_at_compile_when_a_ragged_mask_meets_wide(self, wide):
        """A ragged field and a wide store have no common layout to combine element-wise."""
        plan = and_(where("awk:a", 5, "eq"), where("X_pca", 2, ">"))
        with pytest.raises(CompileError, match=r" sources \('awk:a' and A\.obsm\['X_pca'\]\)"):
            AnnDataEngine(wide).compile(plan)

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
    def test_combination_takes_broadest_shape_when_compiled(self, wide, left, expected):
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
        ("axis", "layer", "operator", "expected"),
        [
            ("obs", where(col(layer_name="X"), 5, ">"), "any", [False, False, True, True]),
            ("var", where(col(layer_name="X"), 5, ">"), "all", [False, False, False]),
            ("obs", col(layer_name="X"), "sum", [3, 12, 21, 30]),
            ("var", col(layer_name="X"), "count", [4, 4, 4]),
            ("obs", col(layer_name="X"), "min", [0, 3, 6, 9]),
            ("var", col(layer_name="X"), "max", [9, 10, 11]),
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
        self, adata, axis, layer, operator, expected
    ):
        """A whole-layer read or predicate reduces along the other axis onto the query axis."""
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


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param(AggregateOperator.ANY, [False, False, True, False], id="any"),
            pytest.param(AggregateOperator.ALL, [False, False, False, False], id="all"),
        ],
    )
    def test_ragged_dimension_flattens_and_axis_stays_when_reduced(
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

    def test_flat_column_is_filtered_once_ragged_predicate_is_reduced_and_refused_before(
        self, adata_awkward
    ):
        """Once reduced, a ragged predicate is a normal obs mask; unreduced it is refused."""
        engine = AnnDataEngine(adata_awkward)
        predicate = where(field="awk:a", value=5, operator="eq")
        reduced = Agg(column=predicate, operator=AggregateOperator.ANY)
        out = engine.execute(Select(column=(col("group"),), where=reduced))
        np.testing.assert_array_equal(np.asarray(out), ["A"])
        with pytest.raises(CompileError, match="Wrap the array input"):
            engine.compile(Select(column=(col("group"),), where=predicate))


class TestInstanceKeyTracking:
    """An asserted grain survives only a ragged reduction, and labels nothing."""

    def test_the_grain_is_cleared_by_a_flat_or_two_dimensional_reduction_and_kept_by_a_ragged_one(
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

    def test_the_projection_is_masked_and_the_source_untouched_when_filtered(self, adata):
        """The projected column is masked by the predicate; the source is not mutated."""
        expr = AnnDataEngine(adata).compile(select(field="group", value=["A", "B"]))
        np.testing.assert_array_equal(np.asarray(expr(adata)), ["A", "B", "A"])
        np.testing.assert_array_equal(np.asarray(adata.obs["group"]), ["A", "B", "A", "C"])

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

    def test_the_projected_categorical_keeps_its_categories_when_filtered(self, adata):
        """A filter narrows a categorical's values and leaves its category list whole."""
        out = AnnDataEngine(adata).select_data(select(column="group", where={"group": "A"}))
        assert list(out) == ["A", "A"]
        assert list(out.categories) == ["A", "B", "C"]

    def test_the_matrix_is_masked_by_a_spanning_filter_refused_by_ragged(self, adata_awkward):
        """With nothing projected a spanning filter masks the matrix; a ragged one is refused."""
        engine = AnnDataEngine(adata_awkward)
        plan = select(where={"layer_name": "X", "operator": "gt", "value": 5})
        assert np.ma.isMaskedArray(engine.select_data(plan))
        expected = [[True] * 3, [True] * 3, [False] * 3, [False] * 3]
        assert np.asarray(engine.select_data(plan).mask).tolist() == expected
        assert engine.select_data(plan).compressed().tolist() == [6, 7, 8, 9, 10, 11]
        with pytest.raises(CompileError, match="Cannot filter 'X' with a ragged"):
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

    def test_two_frame_columns_when_the_same_field_is_projected_twice(self, adata):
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

    def test_a_spanning_mask_masks_a_layer_projection_and_refuses_flat_or_reduced(self, adata):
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
        with pytest.raises(CompileError, match="'score' with a mask that spans"):
            AnnDataEngine(adata).compile(select(column="score", where=spanning))
        reduced = select(column={"field": "score", "agg": "mean"}, where=spanning)
        with pytest.raises(CompileError, match="spans both table axes"):
            AnnDataEngine(adata).compile(reduced)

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
    def test_the_data_form_refuses_any_target_but_the_store_and_the_mask_form_returns_it(
        self, wide, column, name
    ):
        """Only a projection of ``X_pca`` has a shape for its mask; the mask stands alone."""
        plan = select(column=column, where=where("X_pca", 2, ">"))
        with pytest.raises(
            CompileError,
            match=rf"Cannot filter {name} with a mask read from the multi-column store "
            r"A\.obsm\['X_pca'\]",
        ):
            AnnDataEngine(wide).select_data(plan)
        assert (~AnnDataEngine(wide).select_masks(plan)).tolist() == WIDE_HIDDEN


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

    @pytest.mark.parametrize(
        ("drop", "sampleid", "plan_where"),
        [
            pytest.param([], None, None, id="no-sample"),
            pytest.param([], "absent", None, id="sample-not-carried"),
            pytest.param(["sampleid"], "test", None, id="no-sample-column"),
            pytest.param([], "test", {"sampleid": "other"}, id="sample-filtered"),
        ],
    )
    def test_the_plan_is_returned_unchanged_when_the_restriction_stands_down(
        self, adata, drop, sampleid, plan_where
    ):
        """No sample, one not carried, no sample column, or a sample filter leave the plan be."""
        adata.obs = adata.obs.drop(columns=drop)
        plan = select(column="score", where=plan_where)
        assert AnnDataEngine(adata).on_sampleid(plan, sampleid) == plan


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
            pytest.param([], "test_shapes", {"regions": "other_shapes"}, id="region-filtered"),
        ],
    )
    def test_the_plan_is_returned_unchanged_when_the_restriction_stands_down(
        self, two_samples, drop, region, plan_where
    ):
        """No region key, an undeclared region, or a user's region filter leaves the plan be."""
        for key in drop:
            del two_samples.uns[key]
        plan = select(column="score", where=plan_where)
        assert AnnDataEngine(two_samples).on_region(plan, region) == plan


class TestRelationRestriction:
    """A conjunct on the opposite axis's metadata restricts the relation every form reads."""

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
