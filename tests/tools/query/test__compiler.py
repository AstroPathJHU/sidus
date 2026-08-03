"""Behavior tests for the AnnData query backend.

The expression tree is compiled once against a schema and the resulting
artifact executed against data. These tests cover both halves: what the
compiler rejects at compile time, and what the artifact computes at run time.
"""

from typing import Any

import awkward as ak
import numpy as np
import pytest
from anndata import AnnData

from sidus.tools.query._compiler import CompiledExpr, CompileError
from sidus.tools.query._expr import Agg, Expr, Select, agg, and_, col, not_, or_, select, where
from sidus.tools.query._types import AggregateOperator
from sidus.tools.query.backends._anndata import AnnDataCompiler


def compile_for(table: AnnData, expr: Expr, **kwargs: Any) -> CompiledExpr:
    """Compile ``expr`` against ``table``'s schema.

    Args:
        table: The table to resolve columns against.
        expr: The expression to lower.
        **kwargs: Compiler settings, such as ``axis``.

    Returns:
        The compiled artifact, not yet executed.
    """
    return expr.compile(AnnDataCompiler(table, **kwargs))


def run(table: AnnData, expr: Expr, **kwargs: Any) -> Any:
    """Compile against ``table`` and immediately execute against it.

    Args:
        table: The table used both as the schema and as the data.
        expr: The expression to lower and run.
        **kwargs: Compiler settings, such as ``axis``.

    Returns:
        Whatever the artifact produces -- a mask, a column of values, a scalar,
        or a tuple of those for a multi-column projection.
    """
    return compile_for(table, expr, **kwargs)(table)


class TestWhereEvaluation:
    """Comparisons lower to masks over the addressed column."""

    def test_in_operator_masks_matching_rows(self, mock_adata):
        """A sequence value compiles to an IN mask."""
        out = run(mock_adata, where(field="group", value=["A"]))
        np.testing.assert_array_equal(np.asarray(out), [True, False, True, False])

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_noop_values_produce_an_all_true_mask(self, mock_adata, value):
        """An unconstrained comparison compiles to an all-True mask.

        The IR-level counterpart is ``test__expr.py``'s ``is_noop`` coverage;
        this asserts what the backend does with such a node.
        """
        out = run(mock_adata, where(field="group", value=value))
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
        out = run(mock_adata, where(field="score", value=value, operator=operator))
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_falsy_value_is_a_real_constraint(self, mock_adata):
        """``0`` is a value, not a no-op.

        Regression: operator resolution previously read ``value or self.value``
        through the class and raised ``AttributeError`` on any falsy value.
        """
        out = run(mock_adata, where(field="score", value=0, operator="in"))
        np.testing.assert_array_equal(np.asarray(out), [False] * 4)

    def test_evaluation_does_not_mutate_the_source_column(self, mock_adata):
        """Compiling and running a query leaves caller-owned data unchanged."""
        before = mock_adata.obs["group"].copy()
        run(mock_adata, where(field="group", value=["A"]))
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
        np.testing.assert_array_equal(np.asarray(run(mock_adata, build())), expected)

    def test_rejects_predicates_on_different_axes(self, mock_adata):
        """An obs predicate and a var predicate cannot be combined."""
        mixed = and_(
            where(field="group", value=["A"]),
            where(field="gene_id", value=["ENSG1"]),
        )
        with pytest.raises(CompileError, match="different axes"):
            compile_for(mock_adata, mixed)


class TestCompileOnceExecuteMany:
    """The artifact is reusable, which is the point of compiling."""

    def test_one_artifact_runs_against_two_tables(self, mock_adata, mock_adata_awkward):
        """A plan compiled against a schema executes on any table sharing it."""
        compiled = compile_for(mock_adata, where(field="group", value=["A"]))

        np.testing.assert_array_equal(
            np.asarray(compiled(mock_adata)), [True, False, True, False]
        )
        np.testing.assert_array_equal(
            np.asarray(compiled(mock_adata_awkward)), [True, False, True, False]
        )

    def test_compiled_metadata_describes_the_result(self, mock_adata):
        """The artifact carries the axis, raggedness and kind callers need."""
        compiled = compile_for(mock_adata, where(field="group", value=["A"]))
        assert (compiled.axis, compiled.ragged, compiled.kind) == ("obs", False, "mask")

    def test_var_columns_report_the_var_axis(self, mock_adata):
        """Axis comes from the resolved storage location."""
        compiled = compile_for(mock_adata, where(field="gene_id", value=["ENSG1"]))
        assert compiled.axis == "var"


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them."""

    def test_selects_obs_column(self, mock_adata):
        """An obs column reads from obs."""
        out = run(mock_adata, col("group"))
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])

    def test_selects_var_column_via_layer(self, mock_adata):
        """A var-identified feature reads the layer restricted to that feature.

        Regression: this path called ``get_layer(query=...)`` against a
        parameter named ``column``, so it raised ``TypeError`` for every
        ``var_column`` lookup.
        """
        out = run(mock_adata, col("ENSG1", var_column="gene_id", layer_name="normalized"))
        np.testing.assert_array_equal(np.asarray(out), [100, 103, 106, 109])

    def test_selects_named_layer(self, mock_adata):
        """A layer name reads the whole layer."""
        out = run(mock_adata, col(layer_name="normalized"))
        assert np.asarray(out).shape == (4, 3)

    def test_aliases_are_transparent_in_memory(self, mock_adata):
        """An alias compiles to its underlying expression."""
        out = run(mock_adata, col("group").alias("g"))
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])


class TestSelectEvaluation:
    """Projection with an optional filter."""

    def test_select_applies_the_filter(self, mock_adata):
        """The projected column is masked by the predicate."""
        out = run(mock_adata, select(field="group", value=["A", "B"]))
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A"])

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_noop_filter_returns_the_whole_column(self, mock_adata, value):
        """A no-op predicate selects everything."""
        out = run(mock_adata, select(field="group", value=value))
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])

    def test_select_without_a_filter_returns_the_column(self, mock_adata):
        """No predicate means no masking."""
        out = run(mock_adata, select(field="score"))
        np.testing.assert_array_equal(np.asarray(out), [1, 2, 3, 4])

    def test_multiple_projections_return_a_tuple(self, mock_adata):
        """A multi-column projection yields one result per column."""
        plan = Select(columns=(col("group"), col("score")))
        first, second = run(mock_adata, plan)
        np.testing.assert_array_equal(np.asarray(first), ["A", "B", "A", "C"])
        np.testing.assert_array_equal(np.asarray(second), [1, 2, 3, 4])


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
        out = run(mock_adata, agg("score", operator))
        assert out == expected

    def test_flat_reduction_reports_a_scalar(self, mock_adata):
        """The artifact advertises that it no longer has an axis."""
        compiled = compile_for(mock_adata, agg("score", AggregateOperator.MEAN))
        assert (compiled.kind, compiled.axis) == ("scalar", None)

    def test_rejects_an_unsupported_aggregation(self, mock_adata):
        """A backend that does not implement a reduction says so clearly.

        Reaches ``_reducers`` directly: an unknown aggregation cannot be built
        into an ``Agg`` node, so the public compile path never carries one this
        far.
        """
        compiler = AnnDataCompiler(mock_adata)
        with pytest.raises(CompileError, match="Unsupported aggregation"):
            compiler._reducers("median")


class TestRaggedSemantics:
    """Ragged obsm fields are obs-aligned but ragged within each row.

    The fixture's row 2 holds ``a=5`` and ``c=9`` on different elements, which
    is what separates element-wise combination from reduce-then-combine.
    """

    def test_ragged_column_reports_obs_axis_and_its_source(self, mock_adata_awkward):
        """Raggedness is orthogonal to the axis, not a third axis value."""
        compiled = compile_for(mock_adata_awkward, col("awk:a"))
        assert (compiled.axis, compiled.ragged, compiled.source) == ("obs", True, "awk")

    def test_ragged_predicate_masks_element_wise(self, mock_adata_awkward):
        """A comparison over a ragged field keeps the ragged layout."""
        out = run(mock_adata_awkward, where(field="awk:a", value=5, operator="eq"))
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
        out = run(mock_adata_awkward, plan)
        assert ak.to_list(out) == [[False], [False, False], [False, False, False], []]

    def test_same_element_satisfying_both_is_kept(self, mock_adata_awkward):
        """The positive control: row 2 element 0 holds both ``a=4`` and ``c=8``."""
        plan = and_(
            where(field="awk:a", value=4, operator="eq"),
            where(field="awk:c", value=8, operator="eq"),
        )
        out = run(mock_adata_awkward, plan)
        assert ak.to_list(out) == [[False], [False, False], [True, False, False], []]

    def test_flat_predicate_broadcasts_into_a_ragged_one(self, mock_adata_awkward):
        """A flat obs mask is broadcast across each ragged row, not reduced."""
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="group", value=["A"]),
        )
        compiled = compile_for(mock_adata_awkward, plan)

        assert (compiled.ragged, compiled.source, compiled.axis) == (True, "awk", "obs")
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
        out = run(mock_adata_awkward, plan)
        assert ak.to_list(out) == [[False], [False, False], [False, False, False], []]

    def test_rejects_ragged_predicates_from_different_sources(self, mock_adata_awkward):
        """Two ragged sources have incompatible layouts and cannot combine.

        Their rows are independently ragged, so there is no element-wise
        correspondence between them to combine over.
        """
        mock_adata_awkward.obsm["other"] = ak.Array(
            [
                [{"a": 1}],
                [{"a": 5}, {"a": 2}],
                [{"a": 5}, {"a": 1}, {"a": 3}],
                [],
            ]
        )
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="other:a", value=5, operator="eq"),
        )
        with pytest.raises(CompileError, match="different sources"):
            compile_for(mock_adata_awkward, plan)


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    def test_any_reduces_a_ragged_mask_to_the_obs_axis(self, mock_adata_awkward):
        """The reduction flattens the ragged dimension and keeps the axis."""
        plan = Agg(
            column=where(field="awk:a", value=5, operator="eq"),
            operator=AggregateOperator.ANY,
        )
        compiled = compile_for(mock_adata_awkward, plan)
        assert (compiled.ragged, compiled.axis, compiled.kind) == (False, "obs", "mask")

    def test_any_over_a_single_predicate_matches_the_eager_reduction(self, mock_adata_awkward):
        """Reducing at the end agrees with reducing eagerly, given one predicate.

        Combining element-wise and reducing at the end is the general rule, but
        with a *single* ragged predicate there is nothing to combine, so it has
        to match a plain ``ak.any`` over the raw ragged mask.
        """
        predicate = where(field="awk:a", value=5, operator="eq")
        ragged = run(mock_adata_awkward, predicate)
        reduced = run(
            mock_adata_awkward,
            Agg(column=predicate, operator=AggregateOperator.ANY),
        )
        np.testing.assert_array_equal(np.asarray(reduced), np.asarray(ak.any(ragged, axis=1)))
        np.testing.assert_array_equal(np.asarray(reduced), [False, False, True, False])

    def test_empty_row_reduces_to_true_under_all_and_false_under_any(self, mock_adata_awkward):
        """The trailing empty row reduces to True under ALL, False under ANY."""
        predicate = where(field="awk:a", value=5, operator="eq")
        any_out = run(
            mock_adata_awkward, Agg(column=predicate, operator=AggregateOperator.ANY)
        )
        all_out = run(
            mock_adata_awkward, Agg(column=predicate, operator=AggregateOperator.ALL)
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
        out = run(mock_adata_awkward, plan)
        np.testing.assert_array_equal(np.asarray(out), ["A"])

    def test_rejects_filtering_a_flat_column_with_a_ragged_predicate(self, mock_adata_awkward):
        """The compiler refuses to reduce implicitly, and says how to fix it."""
        plan = Select(
            columns=(col("group"),),
            where=where(field="awk:a", value=5, operator="eq"),
        )
        with pytest.raises(CompileError, match="Wrap the predicate in an 'any'"):
            compile_for(mock_adata_awkward, plan)
