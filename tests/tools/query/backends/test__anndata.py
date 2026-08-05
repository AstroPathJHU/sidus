"""Behavior tests for the AnnData query backend.

The expression tree is compiled once against a schema and the resulting
artifact executed against data. These tests cover both halves: what the
compiler rejects at compile time, and what the artifact computes at run time.
"""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from sidus.tools.query._compiler import CompileError
from sidus.tools.query._expr import Agg, Select, agg, and_, col, not_, or_, select, where
from sidus.tools.query._types import AggregateOperator
from sidus.tools.query.backends._anndata import AnnDataCompiler


class TestWhereEvaluation:
    """Comparisons lower to masks over the addressed column."""

    def test_in_operator_masks_matching_rows(self, mock_adata):
        """A sequence value compiles to an IN mask."""
        expr = where(field="group", value=["A"])
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), [True, False, True, False])

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_noop_values_produce_an_all_true_mask(self, mock_adata, value):
        """An unconstrained comparison compiles to an all-True mask.

        The IR-level counterpart is ``test__expr.py``'s ``is_noop`` coverage;
        this asserts what the backend does with such a node.
        """
        expr = where(field="group", value=value)
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), [True] * 4)

    @pytest.mark.parametrize(
        ("operator", "value", "expected"),
        [
            ("eq", 2, [False, True, False, False]),
            ("ne", 2, [True, False, True, True]),
            ("gt", 2, [False, False, True, True]),
            ("ge", 2, [False, True, True, True]),
            ("lt", 2, [True, False, False, False]),
            ("le", 2, [True, True, False, False]),
            ("in", [1, 3], [True, False, True, False]),
            ("not_in", [1, 3], [False, True, False, True]),
            ("between", [1, 2], [True, True, False, False]),
        ],
    )
    def test_every_operator_produces_the_expected_mask(
        self, mock_adata, operator, value, expected
    ):
        """Each supported operator lowers to the mask it names.

        Run over ``obs["score"]``, so this exercises the pandas evaluation
        path; the awkward path is covered by ``TestRaggedSemantics``.
        """
        out = where(field="score", value=value, operator=operator)
        out = out.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_falsy_value_is_a_real_constraint(self, mock_adata):
        """``0`` is a value, not a no-op.

        Regression: operator resolution previously read ``value or self.value``
        through the class and raised ``AttributeError`` on any falsy value.
        """
        expr = where(field="score", value=0, operator="in")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), [False] * 4)

    def test_evaluation_does_not_mutate_the_source_column(self, mock_adata):
        """Compiling and running a query leaves caller-owned data unchanged."""
        before = mock_adata.obs["group"].copy()
        expr = where(field="group", value=["A"])
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), [True, False, True, False])
        np.testing.assert_array_equal(np.asarray(mock_adata.obs["group"]), np.asarray(before))


class TestJoinEvaluation:
    """Boolean combination of flat predicates."""

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            pytest.param(
                lambda: and_(
                    where(field="group", value=["A"]),
                    where(field="score", value=2, operator="gt"),
                ),
                [False, False, True, False],
                id="and",
            ),
            pytest.param(
                lambda: or_(
                    where(field="group", value=["C"]),
                    where(field="score", value=1, operator="eq"),
                ),
                [True, False, False, True],
                id="or",
            ),
            pytest.param(
                lambda: not_(where(field="group", value=["A"])),
                [False, True, False, True],
                id="not",
            ),
        ],
    )
    def test_logical_operators(self, mock_adata, build, expected):
        """AND, OR and NOT combine masks as expected."""
        expr = build()
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_rejects_predicates_on_different_axes(self, mock_adata):
        """An obs predicate and a var predicate cannot be combined."""
        mixed = and_(
            where(field="group", value=["A"]),
            where(field="gene_id", value=["ENSG1"]),
        )
        with pytest.raises(CompileError, match="different axes"):
            mixed.compile(AnnDataCompiler(mock_adata))


class TestCompileOnceExecuteMany:
    """The artifact is reusable, which is the point of compiling."""

    def test_one_artifact_runs_against_two_tables(self, mock_adata, mock_adata_awkward):
        """A plan compiled against a schema executes on any table sharing it."""
        expr = where(field="group", value=["A"])
        compiled = expr.compile(AnnDataCompiler(mock_adata))

        np.testing.assert_array_equal(
            np.asarray(compiled(mock_adata)), [True, False, True, False]
        )
        np.testing.assert_array_equal(
            np.asarray(compiled(mock_adata_awkward)), [True, False, True, False]
        )

    def test_compiled_metadata_describes_the_result(self, mock_adata):
        """The artifact carries the axis, raggedness and kind callers need."""
        expr = where(field="group", value=["A"])
        compiled = expr.compile(AnnDataCompiler(mock_adata))
        assert (compiled.axis, compiled.is_awkfield, compiled.kind) == ("obs", False, "mask")

    def test_var_columns_report_the_var_axis(self, mock_adata):
        """Axis comes from the resolved storage location."""
        expr = where(field="gene_id", value=["ENSG1"])
        compiled = expr.compile(AnnDataCompiler(mock_adata))
        assert compiled.axis == "var"


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them."""

    def test_selects_obs_column(self, mock_adata):
        """An obs column reads from obs."""
        expr = col("group")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])

    def test_selects_var_column_via_layer(self, mock_adata):
        """A var-identified feature reads the layer restricted to that feature.

        Regression: this path called ``get_layer(query=...)`` against a
        parameter named ``column``, so it raised ``TypeError`` for every
        ``var_column`` lookup.
        """
        expr = col("ENSG1", var_column="gene_id", layer_name="normalized")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), [100, 103, 106, 109])

    def test_selects_named_layer(self, mock_adata):
        """A layer name reads the whole layer."""
        expr = col(layer_name="normalized")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        assert np.asarray(out).shape == (4, 3)

    def test_aliases_are_transparent_in_memory(self, mock_adata):
        """An alias compiles to its underlying expression."""
        expr = col("group").alias("g")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])


class TestReadsAreNotCopied:
    """Reads hand back the stored buffer; only the boundary materializes."""

    def test_a_metadata_read_shares_the_frame_buffer(self, mock_adata):
        """An obs column is read as ``df[k].array``, not copied out of it."""
        expr = col("score")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        assert np.shares_memory(np.asarray(out), mock_adata.obs["score"].to_numpy())

    def test_a_feature_read_is_a_view_into_the_layer(self, mock_adata):
        """A single feature slices the layer basically, so it stays a view.

        ``X[:, 1]`` shares the layer's buffer where ``X[:, [1]]`` would copy
        and then need ravelling back to one dimension.
        """
        expr = col("var2")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        assert np.shares_memory(out, mock_adata.X)

    def test_a_categorical_is_not_densified_to_objects(self, mock_adata):
        """A category column is compared as categories, not as objects.

        Sending a ``Categorical`` through :func:`numpy.isin` densifies it to an
        object array first, which is what the pandas dispatch avoids.
        """
        expr = col("group")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)
        assert isinstance(out, pd.Categorical)

    def test_reading_a_sparse_layer_leaves_the_stored_matrix_alone(self, mock_adata):
        """Reading does not reach back into the table's storage.

        ``eliminate_zeros()`` used to be called on the caller's matrix while
        densifying, dropping explicitly-stored zeros in place.
        """
        # Built from the CSR triple so ``data[0]`` is a stored zero; assigning
        # one after the fact would restructure the matrix instead.
        mock_adata.layers["sparse"] = csr_matrix(
            (
                np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
                np.array([0, 2, 0, 1, 2]),
                np.array([0, 2, 3, 3, 5]),
            ),
            shape=(4, 3),
        )
        before = mock_adata.layers["sparse"].nnz

        expr = col(layer_name="sparse")
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)

        assert mock_adata.layers["sparse"].nnz == before
        assert isinstance(out, np.ndarray)


class TestInstanceKeyIndex:
    """A column's ``instance_key`` labels the projection it belongs to."""

    def test_a_scalar_key_labels_the_projection(self, mock_adata):
        """The result carries the join key, not the table's own labels."""
        expr = Select(columns=(col("score", instance_key="cell_id"),))
        out = expr.compile(AnnDataCompiler(mock_adata))(mock_adata)

        assert isinstance(out, pd.Series)
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])

    def test_a_multi_column_projection_is_labeled_too(self, mock_adata):
        """One key labels the whole frame, whichever column names it."""
        plan = Select(columns=(col("group"), col("score", instance_key="cell_id")))
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)

        assert list(out.columns) == ["group", "score"]
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])

    def test_a_pair_key_identifies_rows_that_a_single_key_cannot(self, mock_adata):
        """Instance ids repeat across regions, so the pair is what identifies.

        ``regions`` plus ``cell_id`` is unique where ``cell_id`` alone need not
        be, which is why the field accepts a pair.
        """
        plan = Select(columns=(col("score", instance_key=("regions", "cell_id")),))
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)

        assert isinstance(out.index, pd.MultiIndex)
        assert list(out.index.names) == ["regions", "cell_id"]


class TestSelectEvaluation:
    """Projection with an optional filter."""

    def test_select_applies_the_filter(self, mock_adata):
        """The projected column is masked by the predicate."""
        plan = select(field="group", value=["A", "B"])
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A"])

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_noop_filter_returns_the_whole_column(self, mock_adata, value):
        """A no-op predicate selects everything."""
        plan = select(field="group", value=value)
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])

    def test_select_without_a_filter_returns_the_column(self, mock_adata):
        """No predicate means no masking."""
        plan = select(field="score")
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), [1, 2, 3, 4])

    def test_multiple_projections_return_one_frame(self, mock_adata):
        """A multi-column projection yields one frame, a column per field."""
        plan = Select(columns=(col("group"), col("score")))
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)

        assert list(out.columns) == ["group", "score"]
        np.testing.assert_array_equal(np.asarray(out["group"]), ["A", "B", "A", "C"])
        np.testing.assert_array_equal(np.asarray(out["score"]), [1, 2, 3, 4])

    def test_a_filter_applies_to_a_multi_column_projection(self, mock_adata):
        """A mask selects rows of the projection.

        Regression: the projection used to be a tuple, which a boolean mask
        cannot index at all -- so any multi-column ``Select`` carrying a
        ``where`` raised ``TypeError`` rather than filtering.
        """
        plan = Select(
            columns=(col("group"), col("score")),
            where=where(field="group", value=["A"], operator="in"),
        )
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)

        assert list(out.columns) == ["group", "score"]
        np.testing.assert_array_equal(np.asarray(out["score"]), [1, 3])


class TestAggEvaluation:
    """Reductions over flat columns.

    The ragged-to-flat boundary is ``TestRaggedReduction`` below.
    """

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            (AggregateOperator.MEAN, 2.5),
            (AggregateOperator.ANY, True),
            (AggregateOperator.ALL, True),
        ],
    )
    def test_reduces_a_flat_column_to_a_scalar(self, mock_adata, operator, expected):
        """A reduction over a flat column collapses it entirely.

        Regression: ``compile_agg`` previously compiled the ``Agg`` node
        through itself, recursing until the stack ran out.
        """
        plan = agg("score", operator)
        expr = plan.compile(AnnDataCompiler(mock_adata))
        out = expr(mock_adata)
        assert out == expected

    def test_flat_reduction_reports_a_scalar(self, mock_adata):
        """The artifact advertises that it no longer has an axis."""
        expr = agg("score", AggregateOperator.MEAN)
        compiled = expr.compile(AnnDataCompiler(mock_adata))
        assert (compiled.kind, compiled.axis) == ("scalar", None)


class TestRaggedSemantics:
    """Ragged obsm fields are obs-aligned but ragged within each row.

    The fixture's row 2 holds ``a=5`` and ``c=9`` on different elements, which
    is what separates element-wise combination from reduce-then-combine.
    """

    def test_ragged_column_reports_obs_axis_and_its_source(self, mock_adata_awkward):
        """Raggedness is orthogonal to the axis, not a third axis value."""
        expr = col("awk:a")
        compiled = expr.compile(AnnDataCompiler(mock_adata_awkward))
        assert (compiled.axis, compiled.is_awkfield, compiled.column_key) == (
            "obs",
            True,
            "awk:a",
        )

    def test_ragged_predicate_masks_element_wise(self, mock_adata_awkward):
        """A comparison over a ragged field keeps the ragged layout."""
        expr = where(field="awk:a", value=5, operator="eq")
        compiled = expr.compile(AnnDataCompiler(mock_adata_awkward))
        out = compiled(mock_adata_awkward)
        assert ak.to_list(out) == [[False], [False, False], [False, True, False], []]

    def test_same_element_must_satisfy_both_ragged_predicates(self, mock_adata_awkward):
        """The case an eager reduction gets wrong.

        Row 2 has ``a=5`` on element 1 and ``c=9`` on element 2. Element-wise
        AND is therefore empty. Reducing each side first would give
        ``any(a==5) and any(c==9)`` -- True -- which answers a different and
        weaker question.
        """
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="awk:c", value=9, operator="eq"),
        )
        compiled = plan.compile(AnnDataCompiler(mock_adata_awkward))
        out = compiled(mock_adata_awkward)
        assert ak.to_list(out) == [[False], [False, False], [False, False, False], []]

    def test_same_element_satisfying_both_is_kept(self, mock_adata_awkward):
        """The positive control: row 2 element 0 holds both ``a=4`` and ``c=8``."""
        plan = and_(
            where(field="awk:a", value=4, operator="eq"),
            where(field="awk:c", value=8, operator="eq"),
        )
        compiled = plan.compile(AnnDataCompiler(mock_adata_awkward))
        out = compiled(mock_adata_awkward)
        assert ak.to_list(out) == [[False], [False, False], [True, False, False], []]

    def test_flat_predicate_broadcasts_into_a_ragged_one(self, mock_adata_awkward):
        """A flat obs mask is broadcast across each ragged row, not reduced."""
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="group", value=["A"]),
        )
        compiled = plan.compile(AnnDataCompiler(mock_adata_awkward))

        assert (compiled.is_awkfield, compiled.column_key, compiled.axis) == (
            True,
            "awk:a",
            "obs",
        )
        # Row 2 is group "A" and has a==5, so the broadcast keeps that element.
        assert ak.to_list(compiled(mock_adata_awkward)) == [
            [False],
            [False, False],
            [False, True, False],
            [],
        ]

    def test_broadcast_excludes_rows_the_flat_predicate_rejects(self, mock_adata_awkward):
        """Row 1 has ``b=2`` but is group "B", so the broadcast masks it out."""
        plan = and_(
            where(field="awk:b", value=2, operator="eq"),
            where(field="group", value=["A"]),
        )
        compiled = plan.compile(AnnDataCompiler(mock_adata_awkward))
        out = compiled(mock_adata_awkward)
        assert ak.to_list(out) == [[False], [False, False], [False, False, False], []]

    def test_rejects_ragged_predicates_whose_layouts_differ(self, mock_adata_awkward):
        """Ragged sources shaped differently have no element-wise correspondence.

        ``awk`` has row lengths ``[1, 2, 3, 0]``; giving ``other`` one element
        per row leaves no pairing to combine over.
        """
        mock_adata_awkward.obsm["other"] = ak.Array(
            [
                [{"a": 1}],
                [{"a": 5}],
                [{"a": 5}],
                [{"a": 3}],
            ]
        )
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="other:a", value=5, operator="eq"),
        )
        with pytest.raises(CompileError, match="different sources"):
            plan.compile(AnnDataCompiler(mock_adata_awkward))(mock_adata_awkward)

    def test_combines_ragged_predicates_across_matching_layouts(self, mock_adata_awkward):
        """Two obsm names sharing a layout combine element-wise.

        Per-element annotations of one underlying list are stored separately
        but line up row for row, so the name they are stored under says nothing
        about whether they can be combined -- only the layout does.
        """
        source = mock_adata_awkward.obsm["awk"]
        mock_adata_awkward.obsm["other"] = ak.Array(
            [[{"a": 5} for _ in row] for row in ak.to_list(source["a"])]
        )
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="other:a", value=5, operator="eq"),
        )
        compiled = plan.compile(AnnDataCompiler(mock_adata_awkward))
        out = compiled(mock_adata_awkward)

        # Both operands match wherever ``awk:a == 5`` does, since ``other`` is
        # 5 throughout. Missing reads as False, as everywhere else.
        assert ak.to_list(out) == ak.to_list(ak.fill_none(source["a"] == 5, value=False))


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    def test_any_reduces_a_ragged_mask_to_the_obs_axis(self, mock_adata_awkward):
        """The reduction flattens the ragged dimension and keeps the axis."""
        plan = Agg(
            column=where(field="awk:a", value=5, operator="eq"),
            operator=AggregateOperator.ANY,
        )
        compiled = plan.compile(AnnDataCompiler(mock_adata_awkward))
        assert (compiled.is_awkfield, compiled.axis, compiled.kind) == (False, "obs", "mask")

    def test_any_over_a_single_predicate_matches_the_eager_reduction(self, mock_adata_awkward):
        """Reducing at the end agrees with reducing eagerly, given one predicate.

        Combining element-wise and reducing at the end is the general rule, but
        with a *single* ragged predicate there is nothing to combine, so it has
        to match a plain ``ak.any`` over the raw ragged mask.
        """
        predicate = where(field="awk:a", value=5, operator="eq")
        ragged = predicate.compile(AnnDataCompiler(mock_adata_awkward))(mock_adata_awkward)
        reduced_predicate = Agg(column=predicate, operator=AggregateOperator.ANY)
        reduced = reduced_predicate.compile(AnnDataCompiler(mock_adata_awkward))(
            mock_adata_awkward
        )
        # The eager reduction is the reference, since it is the simplest and most
        np.testing.assert_array_equal(np.asarray(reduced), np.asarray(ak.any(ragged, axis=1)))
        np.testing.assert_array_equal(np.asarray(reduced), [False, False, True, False])

    def test_empty_row_reduces_to_true_under_all_and_false_under_any(self, mock_adata_awkward):
        """The trailing empty row reduces to True under ALL, False under ANY."""
        predicate = where(field="awk:a", value=5, operator="eq")
        any_predicate = Agg(column=predicate, operator=AggregateOperator.ANY)
        all_predicate = Agg(column=predicate, operator=AggregateOperator.ALL)
        any_out = any_predicate.compile(AnnDataCompiler(mock_adata_awkward))(
            mock_adata_awkward
        )
        all_out = all_predicate.compile(AnnDataCompiler(mock_adata_awkward))(
            mock_adata_awkward
        )
        assert bool(np.asarray(any_out)[-1]) is False
        assert bool(np.asarray(all_out)[-1]) is True

    def test_reduced_ragged_predicate_can_filter_a_flat_column(self, mock_adata_awkward):
        """Once reduced, a ragged predicate is a normal obs mask."""
        predicate = where(field="awk:a", value=5, operator="eq")
        plan = Select(
            columns=(col("group"),),
            where=Agg(column=predicate, operator=AggregateOperator.ANY),
        )
        compiled = plan.compile(AnnDataCompiler(mock_adata_awkward))
        out = compiled(mock_adata_awkward)
        np.testing.assert_array_equal(np.asarray(out), ["A"])

    def test_rejects_filtering_a_flat_column_with_a_ragged_predicate(self, mock_adata_awkward):
        """The compiler refuses to reduce implicitly, and says how to fix it."""
        plan = Select(
            columns=(col("group"),),
            where=where(field="awk:a", value=5, operator="eq"),
        )
        with pytest.raises(CompileError, match="Wrap the predicate in an 'any'"):
            plan.compile(AnnDataCompiler(mock_adata_awkward))
