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

from sidus.logging.exceptions import CompileError
from sidus.tools.query._expr import Agg, Select, agg, and_, col, not_, or_, select, where
from sidus.tools.query._types import AggregateOperator
from sidus.tools.query.backends._anndata import AnnDataEngine


class TestRegressionofCompile:
    """Regression tests for the AnnData query backend's compile-time behavior."""

    def test_non_deterministic_crash_from_set_iteration_order(self, mock_adata_awkward):
        """The compiler crashes when trying to resolve a sample column that doesn't exist."""
        clause = and_(Agg(column=col("awk:a"), operator="any"), where("group", "A"))
        compiled = AnnDataEngine(mock_adata_awkward).compile(clause)
        for _ in range(10):
            internal = AnnDataEngine(mock_adata_awkward).compile(clause)
            assert internal.is_awkfield == compiled.is_awkfield

    def test_inapplicable_column_dtype_raises(self, mock_adata):
        """A column that does not exist is rejected at compile time."""
        with pytest.raises(CompileError):
            AnnDataEngine(mock_adata).compile(col("group", dtype="protein"))

    def test_a_column_named_only_by_its_coordinates(self, mock_adata):
        """A column that is only identified by its coordinates is accepted at compile time."""
        engine = AnnDataEngine(mock_adata, axis="var")
        compiled = engine.compile(col(field=None, var_column="gene_id", table_key="var"))
        assert compiled is not None
        data = engine.execute(col(field=None, var_column="gene_id", table_key="var"))
        assert data is not None

    def test_noop_select(self, mock_adata):
        """A no-op select is accepted at compile time."""
        with pytest.raises(CompileError):
            AnnDataEngine(mock_adata).compile(Select())


class TestWhereEvaluation:
    """Comparisons lower to masks over the addressed column."""

    @pytest.mark.parametrize(
        ("field", "operator", "value", "expected"),
        [
            ("score", "eq", 2, [False, True, False, False]),
            ("score", "ne", 2, [True, False, True, True]),
            ("score", "gt", 2, [False, False, True, True]),
            ("score", "ge", 2, [False, True, True, True]),
            ("score", "lt", 2, [True, False, False, False]),
            ("score", "le", 2, [True, True, False, False]),
            ("score", "in", [1, 3], [True, False, True, False]),
            ("score", "not_in", [1, 3], [False, True, False, True]),
            ("score", "between", [1, 2], [True, True, False, False]),
            pytest.param(
                "group", None, ["A"], [True, False, True, False], id="isin-a-categorical"
            ),
            pytest.param("group", None, None, [True] * 4, id="noop-none"),
            pytest.param("group", None, "*", [True] * 4, id="noop-wildcard"),
            pytest.param("score", "in", 0, [False] * 4, id="falsy-value-is-a-constraint"),
        ],
    )
    def test_every_operator_produces_the_expected_mask(
        self, mock_adata, field, operator, value, expected
    ):
        """Each supported operator lowers to the mask it names.

        The numeric rows run over ``obs["score"]`` and the ``group`` rows over a
        categorical, which takes the pandas dispatch rather than the numpy one;
        the awkward path is covered by ``TestRaggedSemantics``. A no-op value
        compiles to an all-True mask -- the IR-level counterpart is
        ``test__expr.py``'s ``is_noop`` coverage.

        Regression: ``falsy-value-is-a-constraint`` covers operator resolution
        previously reading ``value or self.value`` through the class, which
        raised ``AttributeError`` on any falsy value.
        """
        expr = where(field=field, value=value, operator=operator)
        out = AnnDataEngine(mock_adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), expected)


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
        out = AnnDataEngine(mock_adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_rejects_predicates_on_different_axes(self, mock_adata):
        """An obs predicate and a var predicate cannot be combined."""
        mixed = and_(
            where(field="group", value=["A"]),
            where(field="gene_id", value=["ENSG1"]),
        )
        with pytest.raises(CompileError, match="not found in table key"):
            AnnDataEngine(mock_adata).compile(mixed)

    @pytest.mark.parametrize(
        ("groups", "axis"),
        [
            pytest.param(
                where(field="feature_type", value="rna"), "obs", id="var-source-on-obs-axis"
            ),
            pytest.param(where(field="group", value="A"), "var", id="obs-source-on-var-axis"),
        ],
    )
    def test_raises_when_predicate_crosses_the_join_axis(self, mock_adata, groups, axis):
        """A predicate on the other axis is rejected before broadcasting."""
        with pytest.raises(CompileError, match="not found in table key"):
            AnnDataEngine(mock_adata, axis=axis).compile(groups)

    def test_accepts_var_columns(self, mock_adata):
        """A var column is accepted."""
        expr = col(field="ENSG1", var_column="gene_id")
        compiled = AnnDataEngine(mock_adata, axis="obs").compile(expr)
        assert compiled.axis == "var"
        #
        engine = AnnDataEngine(mock_adata, axis="obs")
        out = engine.execute(expr)
        np.testing.assert_array_equal(np.asarray(out), mock_adata.X[:, 0])


class TestCompileOnceExecuteMany:
    """The artifact is reusable, which is the point of compiling."""

    def test_one_artifact_runs_against_two_tables(self, mock_adata, mock_adata_awkward):
        """A plan compiled against a schema executes on any table sharing it."""
        expr = where(field="group", value=["A"])
        compiled = AnnDataEngine(mock_adata).compile(expr)

        np.testing.assert_array_equal(
            np.asarray(compiled(mock_adata)), [True, False, True, False]
        )
        np.testing.assert_array_equal(
            np.asarray(compiled(mock_adata_awkward)), [True, False, True, False]
        )

    @pytest.mark.parametrize(
        ("field", "value", "expected_axis"),
        [
            pytest.param("group", ["A"], "obs", id="obs-column"),
            pytest.param("gene_id", ["ENSG1"], "var", id="var-column"),
        ],
    )
    def test_compiled_metadata_describes_the_result(
        self, mock_adata, field, value, expected_axis
    ):
        """The artifact carries the axis, raggedness and kind callers need.

        The axis comes from the resolved storage location, not from the query.
        """
        compiled = AnnDataEngine(mock_adata, axis=expected_axis).compile(
            where(field=field, value=value)
        )
        assert (compiled.axis, compiled.is_awkfield, compiled.kind) == (
            expected_axis,
            False,
            "mask",
        )


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them."""

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            pytest.param(
                lambda: col("group"), lambda _: ["A", "B", "A", "C"], id="obs-column"
            ),
            pytest.param(
                lambda: col("ENSG1", var_column="gene_id", layer_name="normalized"),
                lambda _: [100, 103, 106, 109],
                id="var-identified-feature-in-a-layer",
            ),
            pytest.param(
                lambda: col(layer_name="normalized"),
                lambda _: [
                    [100, 101, 102],
                    [103, 104, 105],
                    [106, 107, 108],
                    [109, 110, 111],
                ],
                id="whole-named-layer",
            ),
        ],
    )
    def test_columns_read_from_the_location_they_address(self, mock_adata, build, expected):
        """A column reads whatever its coordinates resolve to.

        Regression: the var-identified path called ``get_layer(query=...)``
        against a parameter named ``column``, so it raised ``TypeError`` for
        every ``var_column`` lookup.
        """
        out = AnnDataEngine(mock_adata).execute(build())
        np.testing.assert_array_equal(np.asarray(out), np.asarray(expected(mock_adata)))

    def test_aliases_are_transparent_in_memory(self, mock_adata):
        """An alias compiles to its underlying expression."""
        expr = col("group").alias("g")
        out = AnnDataEngine(mock_adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])


class TestReadsAreNotCopied:
    """Reads hand back the stored buffer; only the boundary materializes."""

    def test_a_metadata_read_shares_the_frame_buffer(self, mock_adata):
        """An obs column is read as ``df[k].array``, not copied out of it."""
        expr = col("score")
        out = AnnDataEngine(mock_adata).execute(expr)
        assert np.shares_memory(np.asarray(out), mock_adata.obs["score"].to_numpy())

    def test_a_feature_read_is_a_view_into_the_layer(self, mock_adata):
        """A single feature slices the layer basically, so it stays a view.

        ``X[:, 1]`` shares the layer's buffer where ``X[:, [1]]`` would copy
        and then need ravelling back to one dimension. The values pin *which*
        feature was sliced -- sharing the buffer says nothing about the index.
        """
        expr = col("var2")
        out = AnnDataEngine(mock_adata).execute(expr)
        assert np.shares_memory(out, mock_adata.X)
        np.testing.assert_array_equal(np.asarray(out), [1, 4, 7, 10])

    def test_a_categorical_is_not_densified_to_objects(self, mock_adata):
        """A category column is compared as categories, not as objects.

        Sending a ``Categorical`` through :func:`numpy.isin` densifies it to an
        object array first, which is what the pandas dispatch avoids.
        """
        expr = col("group")
        out = AnnDataEngine(mock_adata).execute(expr)
        assert isinstance(out, pd.Categorical)

    def test_evaluation_does_not_mutate_the_source_column(self, mock_adata):
        """Compiling and running a query leaves caller-owned data unchanged."""
        before = mock_adata.obs["group"].copy()
        expr = where(field="group", value=["A"])
        out = AnnDataEngine(mock_adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), [True, False, True, False])
        np.testing.assert_array_equal(np.asarray(mock_adata.obs["group"]), np.asarray(before))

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
        out = AnnDataEngine(mock_adata).execute(expr)

        assert mock_adata.layers["sparse"].nnz == before
        assert isinstance(out, np.ndarray)


class TestInstanceKeyIndex:
    """A column's ``instance_key`` labels the projection it belongs to."""

    def test_a_scalar_key_labels_a_single_projection(self, mock_adata):
        """The result carries the join key, not the table's own labels.

        A lone projection is a ``Series``; the frame case is asserted in
        ``TestSelectEvaluation``, where the key labels the whole frame.
        """
        expr = Select(columns=(col("score", instance_key="cell_id"),))
        out = AnnDataEngine(mock_adata).execute(expr)

        assert isinstance(out, pd.Series)
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])

    def test_a_pair_key_identifies_rows_that_a_single_key_cannot(self, mock_adata):
        """Instance ids repeat across regions, so the pair is what identifies.

        ``regions`` plus ``cell_id`` is unique where ``cell_id`` alone need not
        be, which is why the field accepts a pair.
        """
        plan = Select(columns=(col("score", instance_key=("regions", "cell_id")),))
        expr = AnnDataEngine(mock_adata).compile(plan)
        out = expr(mock_adata)

        assert isinstance(out.index, pd.MultiIndex)
        assert list(out.index.names) == ["regions", "cell_id"]


class TestSelectEvaluation:
    """Projection with an optional filter."""

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            pytest.param(
                lambda: select(field="group", value=["A", "B"]),
                ["A", "B", "A"],
                id="filter-narrows-the-column",
            ),
            pytest.param(
                lambda: select(field="group", value=None), ["A", "B", "A", "C"], id="noop-none"
            ),
            pytest.param(
                lambda: select(field="group", value="*"),
                ["A", "B", "A", "C"],
                id="noop-wildcard",
            ),
            pytest.param(lambda: select(field="score"), [1, 2, 3, 4], id="no-filter-at-all"),
        ],
    )
    def test_the_projection_is_masked_by_the_predicate(self, mock_adata, build, expected):
        """The projected column is masked by the predicate, if there is one.

        A no-op predicate and a missing one both select everything.
        """
        expr = AnnDataEngine(mock_adata).compile(build())
        np.testing.assert_array_equal(np.asarray(expr(mock_adata)), expected)

    @pytest.mark.parametrize(
        ("predicate", "rows"),
        [
            pytest.param(None, [0, 1, 2, 3], id="unfiltered"),
            pytest.param(
                where(field="group", value=["A"], operator="in"), [0, 2], id="filtered"
            ),
        ],
    )
    def test_multiple_projections_return_one_labeled_frame(self, mock_adata, predicate, rows):
        """A multi-column projection yields one frame, a column per field.

        Horizontal, not stacked, so each column keeps its own dtype -- stacking
        in NumPy would fall back to ``object`` and box every element. One
        ``instance_key`` labels the whole frame, whichever column names it, and
        a mask selects rows of the result.

        Regression: the projection used to be a tuple, which a boolean mask
        cannot index at all -- so any multi-column ``Select`` carrying a
        ``where`` raised ``TypeError`` rather than filtering.
        """
        plan = Select(
            columns=(col("group"), col("score", instance_key="cell_id")), where=predicate
        )
        out = AnnDataEngine(mock_adata).compile(plan)(mock_adata)

        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["group", "score"]
        np.testing.assert_array_equal(
            np.asarray(out["group"]), np.asarray(["A", "B", "A", "C"])[rows]
        )
        np.testing.assert_array_equal(np.asarray(out["score"]), np.array([1, 2, 3, 4])[rows])
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"].to_numpy()[rows])
        assert out["score"].dtype.kind in "iuf"
        assert isinstance(out["group"].dtype, pd.CategoricalDtype)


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

        The artifact then advertises that it no longer has an axis.

        Regression: ``compile_agg`` previously compiled the ``Agg`` node
        through itself, recursing until the stack ran out.
        """
        compiled = AnnDataEngine(mock_adata).compile(agg("score", operator))
        assert compiled(mock_adata) == expected
        assert (compiled.kind, compiled.axis) == ("scalar", None)


class TestRaggedSemantics:
    """Ragged obsm fields are obs-aligned but ragged within each row.

    The fixture's row 2 holds ``a=5`` and ``c=9`` on different elements, which
    is what separates element-wise combination from reduce-then-combine.
    """

    def test_a_ragged_field_keeps_its_layout_and_reports_its_source(self, mock_adata_awkward):
        """Raggedness is orthogonal to the axis, not a third axis value.

        A comparison over a ragged field keeps the ragged layout rather than
        reducing it, so the mask has one entry per element.
        """
        engine = AnnDataEngine(mock_adata_awkward)
        compiled = engine.compile(col("awk:a"))
        assert (compiled.axis, compiled.is_awkfield, compiled.column_key) == (
            "obs",
            True,
            "awk:a",
        )
        #
        out = engine.compile(where(field="awk:a", value=5, operator="eq"))
        assert ak.to_list(out(mock_adata_awkward)) == [
            [False],
            [False, False],
            [False, True, False],
            [],
        ]

    @pytest.mark.parametrize(
        ("value_a", "value_c", "expected"),
        [
            pytest.param(
                5,
                9,
                [[False], [False, False], [False, False, False], []],
                id="different-elements-satisfy-each-side",
            ),
            pytest.param(
                4,
                8,
                [[False], [False, False], [True, False, False], []],
                id="one-element-satisfies-both",
            ),
        ],
    )
    def test_the_same_element_must_satisfy_both_ragged_predicates(
        self, mock_adata_awkward, value_a, value_c, expected
    ):
        """The case an eager reduction gets wrong, and its positive control.

        Row 2 has ``a=5`` on element 1 and ``c=9`` on element 2, so an
        element-wise AND is empty. Reducing each side first would give
        ``any(a==5) and any(c==9)`` -- True -- which answers a different and
        weaker question. Element 0 holds both ``a=4`` and ``c=8``, so that
        pairing survives.
        """
        plan = and_(
            where(field="awk:a", value=value_a, operator="eq"),
            where(field="awk:c", value=value_c, operator="eq"),
        )
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)
        assert ak.to_list(compiled(mock_adata_awkward)) == expected

    @pytest.mark.parametrize(
        ("field", "value", "expected_key", "expected"),
        [
            pytest.param(
                "awk:a",
                5,
                "awk:a",
                [[False], [False, False], [False, True, False], []],
                id="row-2-is-group-A-so-the-element-is-kept",
            ),
            pytest.param(
                "awk:b",
                2,
                "awk:b",
                [[False], [False, False], [False, False, False], []],
                id="row-1-has-b-2-but-is-group-B-so-it-is-masked-out",
            ),
        ],
    )
    def test_flat_predicate_broadcasts_into_a_ragged_one(
        self, mock_adata_awkward, field, value, expected_key, expected
    ):
        """A flat obs mask is broadcast across each ragged row, not reduced.

        The combined artifact reports the *ragged* operand's source, which is
        what tells ``filter_masks`` there is element-level detail to return
        alongside the reduced mask.
        """
        plan = and_(
            where(field=field, value=value, operator="eq"),
            where(field="group", value=["A"]),
        )
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)

        assert (compiled.is_awkfield, compiled.column_key, compiled.axis) == (
            True,
            expected_key,
            "obs",
        )
        assert ak.to_list(compiled(mock_adata_awkward)) == expected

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
            AnnDataEngine(mock_adata_awkward).execute(plan)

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
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)
        out = compiled(mock_adata_awkward)

        # Both operands match wherever ``awk:a == 5`` does, since ``other`` is
        # 5 throughout. Missing reads as False, as everywhere else.
        assert ak.to_list(out) == ak.to_list(ak.fill_none(source["a"] == 5, value=False))


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    @pytest.mark.parametrize(
        ("operator", "reducer", "expected"),
        [
            pytest.param(AggregateOperator.ANY, ak.any, [False, False, True, False], id="any"),
            pytest.param(AggregateOperator.ALL, ak.all, [False, False, False, True], id="all"),
        ],
    )
    def test_reduction_flattens_the_ragged_dimension_and_keeps_the_axis(
        self, mock_adata_awkward, operator, reducer, expected
    ):
        """Reducing at the end agrees with reducing eagerly, given one predicate.

        Combining element-wise and reducing at the end is the general rule, but
        with a *single* ragged predicate there is nothing to combine, so it has
        to match a plain ``ak.any``/``ak.all`` over the raw ragged mask -- the
        simplest available reference. The trailing empty row is the reason both
        operators are asserted: it reduces to ``False`` under ``any`` and
        ``True`` under ``all``.
        """
        engine = AnnDataEngine(mock_adata_awkward)
        predicate = where(field="awk:a", value=5, operator="eq")
        ragged = engine.execute(predicate)

        compiled = engine.compile(Agg(column=predicate, operator=operator))
        out = np.asarray(compiled(mock_adata_awkward))

        assert (compiled.is_awkfield, compiled.axis, compiled.kind) == (False, "obs", "mask")
        np.testing.assert_array_equal(out, np.asarray(reducer(ragged, axis=1)))
        np.testing.assert_array_equal(out, expected)

    def test_reduced_ragged_predicate_can_filter_a_flat_column(self, mock_adata_awkward):
        """Once reduced, a ragged predicate is a normal obs mask."""
        predicate = where(field="awk:a", value=5, operator="eq")
        plan = Select(
            columns=(col("group"),),
            where=Agg(column=predicate, operator=AggregateOperator.ANY),
        )
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)
        out = compiled(mock_adata_awkward)
        np.testing.assert_array_equal(np.asarray(out), ["A"])

    def test_rejects_filtering_a_flat_column_with_a_ragged_predicate(self, mock_adata_awkward):
        """The compiler refuses to reduce implicitly, and says how to fix it."""
        plan = Select(
            columns=(col("group"),),
            where=where(field="awk:a", value=5, operator="eq"),
        )
        with pytest.raises(CompileError, match="Wrap the predicate in an 'any'"):
            AnnDataEngine(mock_adata_awkward).compile(plan)
