"""Behavior tests for the AnnData query backend.

The expression tree is compiled once against a schema and the resulting
artifact executed against data. These tests cover both halves: what the
compiler rejects at compile time, and what the artifact computes at run time.
"""

from collections.abc import Callable
from typing import ClassVar

import anndata as ad
import awkward as ak
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, issparse

from sidus.logging.exceptions import CompileError
from sidus.tools.query._expr import Agg, Select
from sidus.tools.query._query import Query
from sidus.tools.query._types import AggregateOperator, Operator
from sidus.tools.query.backends import _anndata as backend
from sidus.tools.query.backends._anndata import (
    AnnDataEngine,
    _AnnDataExpr,
    _AnnDataSelector,
    _OperatorEvaluator,
)
from sidus.tools.query.dsl import agg, alias, and_, col, not_, or_, select, where


class TestGetQueryKeys:
    """Resolving a column to the AnnData location holding its field."""

    @pytest.mark.parametrize(
        ("table_name", "dtype", "element_id"),
        [
            pytest.param("other", None, "this", id="table-name-addresses-another-table"),
            pytest.param(None, "protein", None, id="dtype-addresses-another-datatype"),
        ],
    )
    def test_a_column_that_does_not_apply_resolves_to_none(
        self, mock_adata, table_name, dtype, element_id
    ):
        """A failed gate means the column addresses elsewhere, not an error.

        Raising instead is opt-in through ``strict``, which
        ``TestColumnSelection`` covers.
        """
        column = col("score", table_name=table_name, dtype=dtype)
        assert backend.get_query_keys(column, mock_adata, element_id=element_id) is None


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

    @pytest.mark.parametrize(
        ("col_fields", "where_fields", "axis", "expected"),
        [
            (
                {"var_column": "gene_id"},
                ("ENSG1", 104, ">"),
                "obs",
                [False, False, True, True],
            ),
            (
                {"obs_column": "shared", "table_key": "obs"},
                ("Y", 103, ">"),
                "var",
                [False, True, True],
            ),
        ],
        ids=["var-identified-filter-on-obs", "obs-identified-filter-on-var"],
    )
    def test_cross_axis_identified_filters(
        self, mock_adata, col_fields, where_fields, axis, expected
    ):
        """A feature identified from the other axis filters along the query axis."""
        build = where(*where_fields, layer_name="normalized", **col_fields)
        out = AnnDataEngine(mock_adata, axis=axis).execute(build)
        np.testing.assert_array_equal(np.asarray(out), expected)


class TestExpressionOperands:
    """A compiled right side compares element-wise against the left read."""

    def test_two_obs_columns_compare_elementwise(self, mock_adata):
        """The mask marks rows where score is larger than score2."""
        mock_adata.obs["score2"] = [0, 5, 0, 5]
        out = AnnDataEngine(mock_adata).execute(
            where("score", value=col("score2"), operator="gt")
        )
        np.testing.assert_array_equal(np.asarray(out), [True, False, True, False])

    def test_a_var_identified_feature_read_is_a_valid_right_side(self, mock_adata):
        """Different source axes with compatible obs-aligned outputs compare fine.

        X column 0 is [0, 3, 6, 9]; score is [1, 2, 3, 4].
        """
        out = AnnDataEngine(mock_adata).execute(
            where("score", value=col("ENSG1", var_column="gene_id"), operator="ge")
        )
        np.testing.assert_array_equal(np.asarray(out), [True, False, False, False])

    def test_a_mask_right_side_compares_against_a_boolean_column(self, mock_adata):
        """A right-side Where produces a mask the left boolean column matches."""
        mock_adata.obs["flag"] = [True, False, True, False]
        out = AnnDataEngine(mock_adata).execute(
            where("flag", value=where("group", value="A"), operator="eq")
        )
        np.testing.assert_array_equal(np.asarray(out), [True, True, True, True])

    def test_a_scalar_reduction_broadcasts_on_the_right(self, mock_adata):
        """The above-average filter is score greater than mean(score)."""
        out = AnnDataEngine(mock_adata).execute(
            where("score", value=agg("score", "mean"), operator="gt")
        )
        np.testing.assert_array_equal(np.asarray(out), [False, False, True, True])

    def test_a_scalar_left_side_is_not_reversed(self, mock_adata):
        """mean(score) < score must equal score > mean(score), not its mirror."""
        out = AnnDataEngine(mock_adata).execute(
            where(agg("score", "mean"), value=col("score"), operator="lt")
        )
        np.testing.assert_array_equal(np.asarray(out), [False, False, True, True])

    def test_mismatched_dense_shapes_raise(self, mock_adata):
        """A flat column cannot compare against a whole-layer 2-D read."""
        with pytest.raises(CompileError, match="incompatible outputs"):
            AnnDataEngine(mock_adata).execute(
                where(
                    "score",
                    value=col(layer_name="normalized", table_key="layers"),
                    operator="eq",
                )
            )

    def test_a_flat_column_broadcasts_across_a_ragged_field(self, mock_adata_awkward):
        """Each row's scalar spreads across its sublist; missing stays missing.

        awk:a is [[None], [None, None], [4, 5, None], []], measured from the
        fixture; num broadcasts one scalar per row across that row's sublist.
        """
        mock_adata_awkward.obs["num"] = [1.0, 2.0, 3.0, 4.0]
        out = AnnDataEngine(mock_adata_awkward).execute(
            where("awk:a", value=col("num"), operator="ge")
        )
        assert ak.to_list(out) == [[None], [None, None], [True, True, None], []]

    def test_two_ragged_fields_compare_elementwise(self, mock_adata_awkward):
        """Same-source ragged operands combine; None propagates from either side."""
        out = AnnDataEngine(mock_adata_awkward).execute(
            where("awk:a", value=col("awk:c"), operator="gt")
        )
        assert ak.to_list(out) == [[None], [None, None], [False, None, None], []]
        #
        out = AnnDataEngine(mock_adata_awkward).execute(
            where("awk:a", value=col("awk:c"), operator="lt")
        )
        assert ak.to_list(out) == [[None], [None, None], [True, None, None], []]

    def test_incompatible_ragged_layouts_raise(self, mock_adata_awkward):
        """A second, differently-shaped ragged field cannot combine element-wise."""
        array_2 = [[{"a": 1}], [{"a": 5}], [{"a": 5}], [{"a": 3}]]
        mock_adata_awkward.obsm["other"] = ak.Array(array_2)
        with pytest.raises(CompileError, match="incompatible outputs"):
            AnnDataEngine(mock_adata_awkward).execute(
                where("awk:a", value=col("other:a"), operator="eq")
            )

    def test_a_flat_left_ragged_right_pair_reports_raggedness_for_the_mask_guard(
        self, mock_adata_awkward
    ):
        """A flat-left/ragged-right pair still flags is_ragged, so RAGGED_FILTER fires.

        Regression: the compiled artifact used to inherit column_key/table_key
        from the left operand unconditionally, so a flat left paired against a
        ragged right reported ``is_ragged=False`` and ``validate_mask_query``'s
        guard never fired -- executing then leaked a raw awkward ``ValueError``
        instead of this ``CompileError``.
        """
        mock_adata_awkward.obs["num"] = [1.0, 2.0, 3.0, 4.0]
        plan = select(
            column="score", where=agg(where("num", value=col("awk:a"), operator="eq"))
        )
        out = AnnDataEngine(mock_adata_awkward).execute(plan)
        #
        plan = select(column="score", where=where("num", value=col("awk:a"), operator="eq"))
        with pytest.raises(CompileError, match="Cannot filter the flat column"):
            AnnDataEngine(mock_adata_awkward).execute(plan)
        reduced = select(
            column="score", where=where("num", value=agg("awk:a", "any"), operator="eq")
        )
        out = AnnDataEngine(mock_adata_awkward).execute(reduced)
        assert len(out) == 0

    def test_a_flat_vector_with_the_wrong_outer_length_raises(self, mock_adata_awkward):
        """Broadcast needs one scalar per ragged row."""
        ragged = AnnDataEngine(mock_adata_awkward).execute(col("awk:a"))
        with pytest.raises(CompileError, match="incompatible outputs"):
            _OperatorEvaluator.evaluate_pairwise(ragged, Operator.GE, np.arange(3))


class TestBitwiseOperators:
    """Bitwise ops read flags out of integer data and produce boolean masks."""

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            pytest.param(
                lambda: where(field="score", value=1, operator="&"),
                [True, False, True, False],
                id="int-obs-column",
            ),
            pytest.param(
                lambda: where(field="var2", value=1, operator="&"),
                [True, False, True, False],
                id="int-feature-read",
            ),
            pytest.param(
                lambda: where(
                    field="ENSG1",
                    var_column="gene_id",
                    layer_name="normalized",
                    value=1,
                    operator="&",
                ),
                [False, True, False, True],
                id="int-layer-read",
            ),
        ],
    )
    def test_bitwise_and_reads_the_flag_bit(self, mock_adata, build, expected):
        """The low bit selects odd values whatever container the read used."""
        out = AnnDataEngine(mock_adata).execute(build())
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_bitwise_or_is_boolean_not_int(self, mock_adata):
        """``x | 1`` is nonzero everywhere, so the mask is all-True — and bool."""
        out = AnnDataEngine(mock_adata).execute(where(field="score", value=1, operator="|"))
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), [True, True, True, True])

    def test_bitwise_on_float_data_raises(self, mock_adata):
        """Floats have no bits to test; numpy's own TypeError surfaces."""
        mock_adata.obs["frac"] = [0.1, 0.2, 0.3, 0.4]
        with pytest.raises(TypeError, match="not supported"):
            AnnDataEngine(mock_adata).execute(where(field="frac", value=1, operator="&"))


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
        with pytest.raises(CompileError, match="not be found"):
            AnnDataEngine(mock_adata).compile(mixed)

    def test_rejects_operands_that_resolve_on_different_axes(self, mock_adata):
        """Both sides resolve here, and the axes they resolve on disagree.

        ``varm`` is var-aligned wherever the query joins, so the conflict shows
        up as mixed axes rather than as a field the obs frame does not hold.
        """
        mixed = and_(
            where(field="score", value=1, operator="gt"),
            where(field="loadings", table_key="varm", value=1, operator="gt"),
        )
        with pytest.raises(CompileError, match="different axes"):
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
        with pytest.raises(CompileError, match="not be found"):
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


class TestCrossAxisErrorContract:
    """A cross-axis request fails by what it actually is, not as 'missing'."""

    def test_cross_axis_metadata_column_is_named_as_such(self, mock_adata):
        """``feature_type`` exists — as var metadata — so 'missing' was a lie."""
        with pytest.raises(CompileError, match="not be found"):
            AnnDataEngine(mock_adata, axis="obs").compile(
                where(field="feature_type", value="rna")
            )

    def test_a_genuinely_missing_field_stays_missing(self, mock_adata):
        """A name in no frame and no id lookup keeps the accurate message."""
        with pytest.raises(CompileError, match="not be found"):
            AnnDataEngine(mock_adata, axis="obs").compile(col("BOGUS", var_column="gene_id"))

    def test_a_non_unique_id_column_is_a_compile_error(self, mock_adata):
        """Duplicate identifiers cannot elect one feature position."""
        mock_adata.var["gene_dup"] = ["G1", "G1", "G2"]
        with pytest.raises(CompileError, match="duplicate values"):
            AnnDataEngine(mock_adata, axis="obs").compile(col("G1", var_column="gene_dup"))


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
        """The artifact carries the axis, raggedness and return_type callers need.

        The axis comes from the resolved storage location, not from the query.
        """
        compiled = AnnDataEngine(mock_adata, axis=expected_axis).compile(
            where(field=field, value=value)
        )
        assert (compiled.axis, compiled.is_ragged, compiled.return_type) == (
            expected_axis,
            False,
            "values",
        )


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them."""

    def test_a_layer_column_reads_the_whole_layer(self, mock_adata):
        """A column named only by its layer reads that layer, not one feature.

        Regression: the var-identified path called ``get_layer(query=...)``
        against a parameter named ``column``, so it raised ``TypeError`` for
        every ``var_column`` lookup.
        """
        out = AnnDataEngine(mock_adata).execute(col(layer_name="normalized"))
        expected = [
            [100, 101, 102],
            [103, 104, 105],
            [106, 107, 108],
            [109, 110, 111],
        ]
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("build", "axis", "expected"),
        [
            pytest.param(
                lambda: col("ENSG1", var_column="gene_id", layer_name="normalized"),
                "obs",
                [100, 103, 106, 109],
                id="var-identified-on-obs",
            ),
            pytest.param(
                lambda: col(
                    "Y", obs_column="shared", layer_name="normalized", table_key="obs"
                ),
                "var",
                [103, 104, 105],
                id="obs-identified-on-var",
            ),
            pytest.param(lambda: col("group"), "obs", ["A", "B", "A", "C"], id="own-axis-obs"),
            pytest.param(
                lambda: col("feature_type"),
                "var",
                ["rna", "protein", "rna"],
                id="own-axis-var",
            ),
        ],
    )
    def test_the_four_axis_branches_read(self, mock_adata, build, axis, expected):
        """Reads work for every (query_axis, identifier home) combination.

        The obs-identified case pins ``table_key="obs"`` because ``shared``
        exists on both axes and would otherwise be ambiguous.
        """
        out = AnnDataEngine(mock_adata, axis=axis).execute(build())
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_an_alias_reads_the_same_values_as_its_underlying_expression(self, mock_adata):
        """An alias's compiled ``fn`` is still the underlying read; only its name differs."""
        expr = col("group").alias("g")
        out = AnnDataEngine(mock_adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])

    def test_an_alias_sets_the_compiled_name(self, mock_adata):
        """``compile_alias`` keeps the output name on the artifact."""
        compiled = AnnDataEngine(mock_adata).compile(col("group").alias("g"))
        assert compiled.label == "g"

    def test_a_column_that_does_not_apply_to_the_table_is_rejected(self, mock_adata):
        """A column addressed at another datatype names nothing here."""
        with pytest.raises(ValueError, match="dtype was not valid for"):
            AnnDataEngine(mock_adata).compile(col("group", dtype="protein"))

    @pytest.mark.parametrize(
        ("field", "table_key"),
        [
            pytest.param("obsp_matrix", "obsp", id="obsp"),
            pytest.param("varp_matrix", "varp", id="varp"),
        ],
    )
    def test_a_pairwise_matrix_is_not_a_selectable_location(
        self, mock_adata, field, table_key
    ):
        """A pairwise matrix spans one axis twice, which no read is shaped for."""
        with pytest.raises(NotImplementedError, match="not supported for selection"):
            AnnDataEngine(mock_adata).compile(col(field, table_key=table_key))

    def test_a_column_named_only_by_its_field_inputs(self, mock_adata):
        """``field=None`` names the column its other field inputs point at.

        On the var axis ``var_column`` is the whole address. Off it there is
        no feature for the field inputs to select, which is an error.
        """
        expr = col(field=None, var_column="gene_id", table_key="var")

        out = AnnDataEngine(mock_adata, axis="var").execute(expr)
        np.testing.assert_array_equal(np.asarray(out), ["ENSG1", "AB1", "ENSG2"])

        with pytest.raises(CompileError, match="not be found"):
            AnnDataEngine(mock_adata, axis="obs").compile(expr)

    def test_a_column_named_only_by_its_field_inputs_on_obs(self, mock_adata):
        """``field=None`` names the column its other field inputs point at.

        On the obs axis ``obs_column`` is the whole address. Off it there is
        no feature for the field inputs to select, which is an error.
        """
        expr = col(field=None, obs_column="group", table_key="obs")

        out = AnnDataEngine(mock_adata, axis="obs").execute(expr)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])

        with pytest.raises(CompileError, match="not be found"):
            AnnDataEngine(mock_adata, axis="var").compile(expr)

    def test_an_axis_name_is_not_a_column_on_its_own_axis(self, mock_adata):
        """``var2`` identifies a feature from obs; on the var axis it is only a name."""
        with pytest.raises(CompileError, match="is an index for the"):
            AnnDataEngine(mock_adata, axis="var").compile(col("var2"))

    def test_a_lone_aliased_read_is_labeled(self, mock_adata):
        """A single aliased column comes back as a Series named by the alias."""
        out = AnnDataEngine(mock_adata).execute(select(column=col("group").alias("g")))
        assert isinstance(out, pd.Series)
        assert out.name == "g"
        np.testing.assert_array_equal(out.to_numpy(), ["A", "B", "A", "C"])

    def test_a_lone_unaliased_read_keeps_its_container(self, mock_adata):
        """No alias, no instance key: the raw read container passes through untouched."""
        out = AnnDataEngine(mock_adata).execute(select(column=col("group")))
        assert not isinstance(out, pd.Series)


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


class TestLayerStorageTypes:
    """A read has the same shape whatever container the layer is stored in.

    The types AnnData accepts for ``X``/``layers`` disagree about slicing:
    ``ndarray[:, 1]`` is flat, ``csr_matrix[:, 1]`` keeps a singleton, and
    slicing a ``csr_array`` returns a ``coo_array``. ``cupy``, ``ZappyArray``
    and ``xarray`` are also accepted but not installed, so are untested.
    """

    BUILDERS: ClassVar[dict[str, Callable[[np.ndarray], object]]] = {
        "ndarray": lambda base: base.copy(),
        "masked-array": lambda base: np.ma.masked_array(
            base.copy(), mask=np.zeros(base.shape, dtype=bool)
        ),
        "csr-matrix": csr_matrix,
        "csc-matrix": csc_matrix,
        "csr-array": csr_array,
        "csc-array": csc_array,
        "dask": lambda base: da.from_array(base.copy(), chunks=(2, 3)),
    }

    @pytest.fixture(
        params=[
            pytest.param(lambda base: base.copy(), id="ndarray"),
            pytest.param(
                lambda base: np.ma.masked_array(
                    base.copy(), mask=np.zeros(base.shape, dtype=bool)
                ),
                id="masked-array",
            ),
            pytest.param(csr_matrix, id="csr-matrix"),
            pytest.param(csc_matrix, id="csc-matrix"),
            pytest.param(csr_array, id="csr-array"),
            pytest.param(csc_array, id="csc-array"),
            pytest.param(lambda base: da.from_array(base.copy(), chunks=(2, 3)), id="dask"),
        ],
    )
    def stored(self, request: pytest.FixtureRequest, mock_adata: ad.AnnData) -> ad.AnnData:
        """``mock_adata`` carrying ``X``'s values in one alternative container."""
        mock_adata.layers["store"] = request.param(np.asarray(mock_adata.X, dtype=float))
        return mock_adata

    @pytest.mark.parametrize(
        ("col_name", "query_axis", "expected"),
        [
            pytest.param("var2", "obs", [1, 4, 7, 10], id="var-col-obs-axis-feature"),
            pytest.param("group", "obs", ["A", "B", "A", "C"], id="obs-col-obs-axis-feature"),
            pytest.param(
                "gene_id", "var", ["ENSG1", "AB1", "ENSG2"], id="var-col-var-axis-feature"
            ),
            pytest.param("obs2", "var", [3, 4, 5], id="obs-col-var-axis-feature"),
        ],
    )
    def test_one_feature_is_one_value_per_axis(self, stored, col_name, query_axis, expected):
        """Every axis feature read is flat, whatever the layer is stored as."""
        ad_expr = _AnnDataExpr.from_table(
            stored, col(col_name, layer_name="store"), query_axis=query_axis
        )
        out = _AnnDataSelector.data_from_table(
            stored, *ad_expr.table_access_keys, is_ragged=ad_expr.is_ragged
        )

        assert np.ndim(out) == 1
        np.testing.assert_array_equal(np.asarray(out), expected)
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    def test_a_whole_layer_keeps_both_dimensions(self, stored):
        """Only a single-feature read collapses; the matrix itself is untouched."""
        ad_expr = _AnnDataExpr.from_table(stored, col(layer_name="store"), query_axis="obs")
        out = _AnnDataSelector.data_from_table(
            stored, *ad_expr.table_access_keys, is_ragged=ad_expr.is_ragged
        )

        assert np.shape(out) == (4, 3)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(stored.X, dtype=float))
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    @pytest.mark.parametrize(
        "shape", [(4, 1), (1, 3)], ids=["one-variable", "one-observation"]
    )
    @pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
    def test_a_degenerate_table_still_reads_as_a_matrix(self, shape, sparse):
        """A whole-layer read keeps both axes even when one is length one.

        Shape alone cannot tell this from a single-feature read, and collapsing
        it leaves a reduction over the other axis with no axis to reduce.
        """
        values = np.arange(shape[0] * shape[1]).reshape(shape).astype(float)
        table = ad.AnnData(
            X=csr_matrix(values) if sparse else values,
            obs=pd.DataFrame(index=[f"o{at}" for at in range(shape[0])]),
            var=pd.DataFrame(index=[f"g{at}" for at in range(shape[1])]),
        )

        ad_expr = _AnnDataExpr.from_table(table, col(), query_axis="obs")
        out = _AnnDataSelector.data_from_table(
            table, *ad_expr.table_access_keys, is_ragged=ad_expr.is_ragged
        )

        assert np.shape(out) == shape
        np.testing.assert_array_equal(np.asarray(out), values)
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    def test_a_masked_layer_keeps_its_mask(self, mock_adata):
        """A masked entry stays masked through the read.

        ``np.asarray`` would hand back the buffer underneath, letting a
        masked-out entry compare as if it were real data.
        """
        values = np.asarray(mock_adata.X, dtype=float)
        mask = np.zeros(values.shape, dtype=bool)
        mask[1, 1] = True
        mock_adata.layers["store"] = np.ma.masked_array(values, mask=mask)

        out = AnnDataEngine(mock_adata).execute(col("var2", layer_name="store"))

        assert np.ma.isMaskedArray(out)
        assert np.ma.is_masked(out[1])
        np.testing.assert_array_equal(np.asarray(out[[0, 2, 3]]), [1, 7, 10])
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    @pytest.mark.parametrize("sparse", [False, True], ids=["h5py-dataset", "csr-dataset"])
    def test_one_feature_is_one_value_per_observation(self, mock_adata, tmp_path, sparse):
        """A backed read is flat too -- ``CSRDataset`` materializes to CSR."""
        if sparse:
            mock_adata.X = csr_matrix(np.asarray(mock_adata.X, dtype=float))
        path = tmp_path / "backed.h5ad"
        mock_adata.write_h5ad(path)
        #
        backed = ad.read_h5ad(path, backed="r")
        #
        assert not isinstance(backed.X, np.ndarray), "the table is not actually backed"

        out = AnnDataEngine(backed).execute(col("var2"))

        assert np.ndim(out) == 1
        np.testing.assert_array_equal(np.asarray(out), [1, 4, 7, 10])
        assert not issparse(out), f"{type(out).__name__} came back sparse"


class TestInstanceKeyIndex:
    """A column's ``instance_key`` labels the projection it belongs to."""

    def test_a_scalar_key_labels_a_single_projection(self, mock_adata):
        """The result carries the join key, not the table's own labels.

        A lone projection is a ``Series``; the frame case is asserted in
        ``TestSelectEvaluation``, where the key labels the whole frame.
        """
        expr = Select(column=(col("score", instance_key="cell_id"),))
        out = AnnDataEngine(mock_adata).execute(expr)

        assert isinstance(out, pd.Series)
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])

    def test_a_pair_key_identifies_rows_that_a_single_key_cannot(self, mock_adata):
        """Instance ids repeat across regions, so the pair is what identifies.

        ``regions`` plus ``cell_id`` is unique where ``cell_id`` alone need not
        be, which is why the field accepts a pair.
        """
        plan = Select(column=(col("score", instance_key=("regions", "cell_id")),))
        expr = AnnDataEngine(mock_adata).compile(plan)
        out = expr(mock_adata)

        assert isinstance(out.index, pd.MultiIndex)
        assert list(out.index.names) == ["regions", "cell_id"]

    def test_an_aliased_column_keeps_its_instance_key_label(self, mock_adata):
        """An ``Alias`` has no ``instance_key`` field, but its column still labels.

        The key travels on the compiled artifact, not the IR node, so wrapping
        the column in an alias does not drop the join-key index -- the result
        is named by the alias *and* indexed by the instance key.
        """
        expr = Select(column=(col("score", instance_key="cell_id").alias("s"),))
        out = AnnDataEngine(mock_adata).execute(expr)

        assert isinstance(out, pd.Series)
        assert out.name == "s"
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])

    def test_an_aggregations_instance_key_does_not_leak_into_the_frame(self, mock_adata):
        """A reduction's ``instance_key`` is cleared, so it never labels a projection.

        The aggregation is listed first, so a leaked key would win the
        "first non-``None`` key" precedence in ``project``; the frame is
        labeled by the column's key instead, unaffected by the agg beside it.
        """
        plan = select(
            column=[
                agg("score", "mean", instance_key="regions").alias("m"),
                col("score", instance_key="cell_id").alias("s"),
            ]
        )
        out = AnnDataEngine(mock_adata).execute(plan)

        assert list(out.columns) == ["m", "s"]
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])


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

    def test_a_select_that_has_an_empty_column_or_select_returns_the_matrix(self, mock_adata):
        """An empty column or select returns the matrix by default."""
        np.testing.assert_array_equal(
            np.asarray(mock_adata.X),
            AnnDataEngine(mock_adata).execute(Select(column=col())),
        )
        # axis change
        np.testing.assert_array_equal(
            np.asarray(mock_adata.X),
            AnnDataEngine(mock_adata, axis="var").execute(Select(column=col())),
        )
        # empty plan
        np.testing.assert_array_equal(
            np.asarray(mock_adata.X), AnnDataEngine(mock_adata).execute(Select())
        )

    def test_a_filter_that_produces_values_rather_than_a_mask_is_rejected(self, mock_adata):
        """``mean`` reduces to a value, and a value selects nothing.

        ``any``/``all`` are the reductions that stay usable as a filter, which
        ``TestRaggedReduction`` covers.
        """
        plan = Select(
            column=(col("score"),),
            where=Agg(column=col("score"), operator=AggregateOperator.MEAN),
        )
        with pytest.raises(CompileError, match="not a boolean mask"):
            AnnDataEngine(mock_adata).compile(plan)

    def test_a_mask_narrows_a_whole_layer_read_along_the_join_axis(self, mock_adata):
        """A whole-layer read keeps both axes, so the mask picks out a submatrix.

        The read is unaligned -- it spans both axes -- so the mask is taken to
        address the axis being joined on, here ``var``, and the observations
        come back whole.
        """
        plan = Select(column=(col(layer_name="normalized"),))
        out = AnnDataEngine(mock_adata, axis="var").select_data(
            plan, mask=np.array([True, False, True])
        )
        np.testing.assert_array_equal(out, [[100, 102], [103, 105], [106, 108], [109, 111]])
        #
        plan = Select(column=(col(),), where=where(field="group", value=["A"], operator="in"))
        out = AnnDataEngine(mock_adata, axis="obs").select_data(
            plan, mask=np.array([False, True])
        )
        np.testing.assert_array_equal(out, [[6, 7, 8]])

    def test_a_grouped_select_is_refused_even_with_nothing_projected(self, mock_adata):
        """Selecting nothing falls back to the primary matrix, grouped or not.

        That fallback returns before compilation, so the refusal has to be
        stated on the execution path as well as the compile-time one.
        """
        plan = Select(groupby=(col("group"),))

        with pytest.raises(NotImplementedError, match="groupby"):
            AnnDataEngine(mock_adata).select_data(plan)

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
            column=(col("group"), col("score", instance_key="cell_id")), where=predicate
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

    def test_alias_names_the_projected_frame_column(self, mock_adata):
        """An aliased column projects under its alias, not the literal 'alias'."""
        plan = select(column=[col("group").alias("phenotype"), col("score")])
        out = AnnDataEngine(mock_adata).execute(plan)
        assert list(out.columns) == ["phenotype", "score"]

    def test_an_aliased_condition_projects_under_its_label_and_filters(self, mock_adata):
        """select(column=alias(where(...))) filters the rows and labels the output."""
        out = Query(column=alias(where("score", value=2, operator="ge"), "s")).execute(
            mock_adata
        )
        assert list(out) == [2, 3, 4]
        assert out.name == "s"

    def test_two_aliased_scalar_aggs_sit_side_by_side(self, mock_adata):
        """Scalar reductions project as one labeled row instead of crashing."""
        plan = select(
            column=[
                agg("score", "mean").alias("mean_score"),
                agg("score", "any").alias("any_score"),
            ]
        )
        out = AnnDataEngine(mock_adata).execute(plan)
        assert list(out.columns) == ["mean_score", "any_score"]
        assert len(out) == 1
        assert out["mean_score"].iloc[0] == 2.5

    def test_a_mask_spanning_both_axes_cannot_filter_a_flat_column(self, mock_adata):
        """A whole-layer predicate has no per-row shape to filter a flat column with."""
        plan = select(column="score", where={"layer_name": "X", "operator": "gt", "value": 5})
        with pytest.raises(CompileError, match="spans both table axes"):
            AnnDataEngine(mock_adata).compile(plan)

    def test_a_mask_spanning_both_axes_applies_as_a_masked_array(self, mock_adata):
        """A whole-layer predicate filtering a whole-layer projection masks it shape-preserving."""
        plan = select(
            column={"layer_name": "normalized"},
            where={"layer_name": "X", "operator": "gt", "value": 5},
        )
        out = AnnDataEngine(mock_adata).execute(plan)
        assert np.ma.isMaskedArray(out)
        assert out.shape == (4, 3)
        assert np.asarray(out.mask).tolist() == (~(np.asarray(mock_adata.X) > 5)).tolist()
        assert out.compressed().tolist() == [106, 107, 108, 109, 110, 111]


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
        assert (compiled.return_type, compiled.axis) == ("scalar", None)

    def test_a_reduction_does_not_leak_the_operands_instance_key(self, mock_adata):
        """A reduction is never instance-key labeled, even when its operand is.

        Regression: ``compile_agg`` carried the operand's ``instance_key``
        into the reduced result, so projecting a lone instance-keyed
        aggregation crashed trying to label a one-value scalar with the
        full-length join-key index.
        """
        plan = select(column=agg("score", "mean", instance_key="cell_id"))
        out = AnnDataEngine(mock_adata).execute(plan)
        assert out == 2.5

    def test_a_scalar_comparison_and_its_join_carry_the_scalar_return_type(self, mock_adata):
        """Comparing two scalar reductions returns a scalar, not a mask."""
        predicate = where(agg("score", "mean"), value=2, operator="gt")
        assert AnnDataEngine(mock_adata).compile(predicate).return_type == "scalar"
        joined = and_(predicate, predicate)
        assert AnnDataEngine(mock_adata).compile(joined).return_type == "scalar"

    def test_a_scalar_predicate_is_refused_as_a_mask(self, mock_adata):
        """A scalar comparison cannot filter a projection or be returned as a mask."""
        predicate = where(agg("score", "mean"), value=2, operator="gt")
        with pytest.raises(CompileError, match="not a boolean mask"):
            AnnDataEngine(mock_adata).compile(select(column="score", where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            Query(where=predicate).masks_from_query(mock_adata)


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
        assert (compiled.axis, compiled.is_ragged, compiled.column_key) == (
            "obs",
            True,
            "awk:a",
        )
        #
        out = engine.compile(where(field="awk:a", value=5, operator="eq"))
        assert ak.to_list(out(mock_adata_awkward)) == [
            [None],
            [None, None],
            [False, True, None],
            [],
        ]

    def test_an_aliased_ragged_read_stays_unlabeled(self, mock_adata_awkward):
        """A ragged read has no labeled container, alias name notwithstanding.

        ``_SelectEvaluator._project_single_column`` branches on
        ``expr.is_ragged`` at compile time, so an aliased ragged column
        still comes back as a bare ``ak.Array`` rather than a named
        ``pd.Series`` -- the alias name is inert for a field this raw.
        """
        out = AnnDataEngine(mock_adata_awkward).execute(select(column=col("awk:a").alias("a")))
        assert isinstance(out, ak.Array)

    @pytest.mark.parametrize(
        ("field", "operator", "value", "expected"),
        [
            pytest.param(
                "awk:y",
                "in",
                ["i", "g"],
                [[True], [None, True], [False, None, None], []],
                id="strings-go-through-the-arrow-kernel",
            ),
            pytest.param(
                "awk:c",
                "in",
                [8, 9],
                [[None], [None, False], [True, None, True], []],
                id="numbers-or-together-element-wise-equality",
            ),
            pytest.param(
                "awk:c",
                "not_in",
                [8, 9],
                [[None], [None, True], [False, None, False], []],
                id="not-in-inverts-the-membership-mask",
            ),
        ],
    )
    def test_membership_over_a_ragged_field_keeps_the_layout(
        self, mock_adata_awkward, field, operator, value, expected
    ):
        """Membership filters are element-wise, and missing elements read False.

        The filter values' type picks the strategy: strings go through
        ``ak.str.is_in`` and numbers through element-wise equality, since the
        fixture's rows have differing lengths.
        """
        out = AnnDataEngine(mock_adata_awkward).execute(
            where(field=field, value=value, operator=operator)
        )
        assert ak.to_list(out) == expected

    def test_membership_over_equal_length_rows_is_one_numpy_call(self, mock_adata_awkward):
        """Rows of one length are rectangular, so numpy filters them directly.

        The fixture's own rows are ``[1, 2, 3, 0]`` long, which cannot take
        this route.
        """
        mock_adata_awkward.obsm["even"] = ak.Array(
            [
                [{"a": 1}, {"a": 2}],
                [{"a": 5}, {"a": 6}],
                [{"a": 4}, {"a": 0}],
                [{"a": 3}, {"a": 9}],
            ]
        )
        out = AnnDataEngine(mock_adata_awkward).execute(
            where(field="even:a", value=[4, 5], operator="in")
        )
        assert ak.to_list(out) == [
            [False, False],
            [True, False],
            [True, False],
            [False, False],
        ]

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_a_no_op_predicate_over_a_ragged_field_matches_the_row_lengths(
        self, mock_adata_awkward, value
    ):
        """An unconstrained filter is all-True, one entry per ragged element."""
        mock_adata_awkward.obsm["even"] = ak.Array(
            [
                [{"a": 1}],
                [{"a": 2}, {"a": 3}],
                [{"a": 4}, {"a": 5}, {"a": 6}],
                [],
            ]
        )
        out = AnnDataEngine(mock_adata_awkward).execute(where(field="even:a", value=value))
        assert ak.to_list(out) == [[True], [True, True], [True, True, True], []]

    @pytest.mark.parametrize(
        ("value_a", "value_c", "expected"),
        [
            pytest.param(
                5,
                9,
                [[None], [None, None], [False, None, None], []],
                id="different-elements-satisfy-each-side",
            ),
            pytest.param(
                4,
                8,
                [[None], [None, None], [True, None, None], []],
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
                [[None], [None, None], [False, True, None], []],
                id="row-2-is-group-A-so-the-element-is-kept",
            ),
            pytest.param(
                "awk:b",
                2,
                "awk:b",
                [[None], [False, None], [None, None, False], []],
                id="row-1-has-b-2-but-is-group-B-so-it-is-masked-out",
            ),
        ],
    )
    def test_flat_predicate_broadcasts_into_a_ragged_one(
        self, mock_adata_awkward, field, value, expected_key, expected
    ):
        """A flat obs mask is broadcast across each ragged row, not reduced.

        The combined artifact reports the *ragged* operand's source, which is
        what tells ``select_masks`` there is element-level detail to return
        alongside the reduced mask.
        """
        plan = and_(
            where(field=field, value=value, operator="eq"),
            where(field="group", value=["A"]),
        )
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)

        assert (compiled.is_ragged, compiled.column_key, compiled.axis) == (
            True,
            expected_key,
            "obs",
        )
        assert ak.to_list(compiled(mock_adata_awkward)) == expected

    def test_a_scalar_reduction_broadcasts_across_a_ragged_field(self, mock_adata_awkward):
        """A 0-d right side compares against every ragged element; missing stays missing."""
        compiled = AnnDataEngine(mock_adata_awkward).compile(
            where("awk:a", value=agg("score", "mean"), operator="gt")
        )

        assert (compiled.is_ragged, compiled.column_key, compiled.axis) == (
            True,
            "awk:a",
            "obs",
        )
        assert ak.to_list(compiled(mock_adata_awkward)) == [
            [None],
            [None, None],
            [True, True, None],
            [],
        ]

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
        """Two obsm names sharing a layout combine element-wise."""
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
        assert ak.to_list(out) == ak.to_list(source["a"] == 5)

    @pytest.mark.parametrize(
        ("fields", "expected_key"),
        [
            pytest.param(("awk:a", "awk:c"), "awk:a", id="a-then-c"),
            pytest.param(("awk:c", "awk:a"), "awk:c", id="c-then-a"),
        ],
    )
    def test_a_join_reports_its_first_ragged_operands_key(
        self, mock_adata_awkward, fields, expected_key
    ):
        """The key a join reports follows operand order, not set iteration.

        Chosen out of a set it varies between processes, which leaves the
        ragged error messages unreproducible.
        """
        plan = and_(
            where(field=fields[0], value=5, operator="eq"),
            where(field=fields[1], value=9, operator="eq"),
        )
        assert AnnDataEngine(mock_adata_awkward).compile(plan).column_key == expected_key

    def test_every_ragged_operand_is_offered_to_the_layout_check(
        self, mock_adata_awkward, monkeypatch
    ):
        """Operands are told apart by their data, not by the name they carry."""
        seen = []
        monkeypatch.setattr(
            backend,
            "_check_awkward_compatibility",
            lambda arrays: seen.append(len(arrays)) or True,
        )
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="awk:a", value=4, operator="eq"),
        )
        AnnDataEngine(mock_adata_awkward).execute(plan)

        assert seen == [2]

    @pytest.mark.parametrize(
        ("field", "values"),
        [
            pytest.param("awk:y", ["j"], id="string-not-in"),
            pytest.param("awk:a", [1.0], id="numeric-not-in"),
        ],
    )
    def test_not_in_treats_missing_the_same_on_both_paths(
        self, mock_adata_awkward, field, values
    ):
        """A missing element is never selected by not_in, string or numeric alike."""
        out = AnnDataEngine(mock_adata_awkward).execute(
            where(field=field, value=values, operator="not_in")
        )
        positions = ak.is_none(mock_adata_awkward.obsm["awk"][field.split(":")[1]], axis=1)
        assert ak.to_list(out[positions]) == ak.to_list(
            ak.zeros_like(out[positions], dtype=bool)
        )

    def test_all_over_an_empty_ragged_row_is_false(self, mock_adata_awkward):
        """Row 4 of the fixture is empty; a reduced all-filter must not select it."""
        out = AnnDataEngine(mock_adata_awkward).execute(
            agg(where("awk:a", value=0, operator="ge"), "all")
        )
        assert not np.asarray(out)[3]

    def test_all_skips_missing_elements_in_a_row(self, mock_adata_awkward):
        """A row of [value, None] reduces over the present values only."""
        out = AnnDataEngine(mock_adata_awkward).execute(
            agg(where("awk:b", value=0, operator="ge"), "all")
        )
        np.testing.assert_array_equal(np.asarray(out), [False, True, True, False])

    def test_a_direct_ragged_mask_keeps_missing_elements(self, mock_adata_awkward):
        """An unaggregated ragged mask carries None where the data is missing."""
        out = AnnDataEngine(mock_adata_awkward).execute(where("awk:a", value=0, operator="ge"))
        data_positions = ak.is_none(mock_adata_awkward.obsm["awk"]["a"], axis=1)
        assert ak.to_list(ak.is_none(out, axis=1)) == ak.to_list(data_positions)


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    @pytest.mark.parametrize(
        ("operator", "reducer", "expected"),
        [
            pytest.param(AggregateOperator.ANY, ak.any, [False, False, True, False], id="any"),
            pytest.param(
                AggregateOperator.ALL, ak.all, [False, False, False, False], id="all"
            ),
        ],
    )
    def test_reduction_flattens_the_ragged_dimension_and_keeps_the_axis(
        self, mock_adata_awkward, operator, reducer, expected
    ):
        """Reducing at the end agrees with reducing eagerly, given one predicate.

        The trailing empty row is the reason both operators are asserted: it
        should reduce to ``False`` under both. Missing values are not ``True``.
        """
        engine = AnnDataEngine(mock_adata_awkward)
        predicate = where(field="awk:a", value=5, operator="eq")
        ragged = engine.execute(predicate)

        compiled = engine.compile(Agg(column=predicate, operator=operator))
        raw = compiled(mock_adata_awkward)

        assert (compiled.is_ragged, compiled.axis, compiled.return_type) == (
            False,
            "obs",
            "values",
        )
        assert isinstance(raw, np.ndarray)
        assert raw.dtype == bool
        np.testing.assert_array_equal(
            raw,
            np.asarray(ak.fill_none(reducer(ragged, axis=1, mask_identity=True), value=False)),
        )
        np.testing.assert_array_equal(raw, expected)

    def test_raggedness_comes_from_the_operands_not_from_a_chosen_key(
        self, mock_adata_awkward
    ):
        """A join is ragged when an operand still is, whatever key it carries."""
        engine = AnnDataEngine(mock_adata_awkward)
        ragged = where(field="awk:a", value=5, operator="eq")

        reduced = select(
            where=and_(
                Agg(column=ragged, operator=AggregateOperator.ANY),
                where(field="group", value="A"),
            )
        )
        assert engine.compile(reduced).is_ragged is False
        mask = engine.select_masks(reduced)
        np.testing.assert_array_equal(mask, [False, False, True, False])

        both_ragged = and_(ragged, where(field="awk:c", value=9, operator="eq"))
        assert engine.compile(both_ragged).is_ragged is True

    def test_a_reduced_ragged_mask_broadcasts_against_a_still_ragged_one(
        self, mock_adata_awkward
    ):
        """Joining a reduced ragged mask with a still-ragged one broadcasts, not crashes."""
        engine = AnnDataEngine(mock_adata_awkward)
        reduced = Agg(
            column=where(field="awk:a", value=5, operator="eq"), operator=AggregateOperator.ANY
        )
        still_ragged = where(field="awk:c", value=9, operator="eq")

        compiled = engine.compile(and_(reduced, still_ragged))
        out = compiled(mock_adata_awkward)

        assert compiled.is_ragged is True
        assert ak.to_list(out) == [[None], [None, False], [False, None, True], []]

    def test_reduced_ragged_predicate_can_filter_a_flat_column(self, mock_adata_awkward):
        """Once reduced, a ragged predicate is a normal obs mask."""
        predicate = where(field="awk:a", value=5, operator="eq")
        plan = Select(
            column=(col("group"),),
            where=Agg(column=predicate, operator=AggregateOperator.ANY),
        )
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)
        out = compiled(mock_adata_awkward)
        np.testing.assert_array_equal(np.asarray(out), ["A"])

    def test_rejects_filtering_a_flat_column_with_a_ragged_predicate(self, mock_adata_awkward):
        """The compiler refuses to reduce implicitly, and says how to fix it."""
        plan = Select(
            column=(col("group"),),
            where=where(field="awk:a", value=5, operator="eq"),
        )
        with pytest.raises(CompileError, match="Wrap the array input"):
            AnnDataEngine(mock_adata_awkward).compile(plan)
