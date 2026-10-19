"""Behavior tests for the AnnData query backend: what compiles and what it computes."""

import anndata as ad
import awkward as ak
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, issparse

from sidus.logging.exceptions import CompileError
from sidus.tools.query._expr import Agg, Column, Join, Select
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
    def test_the_column_resolves_to_none_when_it_does_not_apply(
        self, adata, table_name, dtype, element_id
    ):
        """A failed gate means the column addresses elsewhere, not an error."""
        column = col("score", table_name=table_name, dtype=dtype)
        assert backend.get_query_keys(column, adata, element_id=element_id) is None


def _as_masked_array(base: np.ndarray) -> np.ma.MaskedArray:
    """A copy of ``base`` masked at position ``(1, 1)``."""
    mask = np.zeros(base.shape, dtype=bool)
    mask[1, 1] = True
    return np.ma.masked_array(base.copy(), mask=mask)


def _as_dask_array(base: np.ndarray) -> da.Array:
    """A copy of ``base`` chunked as a dask array."""
    return da.from_array(base.copy(), chunks=(2, 3))


def _as_stored_zero_csr(base: np.ndarray) -> csr_matrix:
    """A CSR copy of ``base`` storing every entry explicitly, zeros included."""
    rows, cols = base.shape
    return csr_matrix(
        (
            base.astype(float).ravel(),
            np.tile(np.arange(cols), rows),
            np.arange(0, base.size + 1, cols),
        ),
        shape=base.shape,
    )


class TestLayerStorageTypes:
    """A read has the same shape and content whatever container the layer is stored in."""

    @pytest.fixture(
        params=[
            pytest.param(np.copy, id="ndarray"),
            pytest.param(_as_masked_array, id="masked-array"),
            pytest.param(csr_matrix, id="csr-matrix"),
            pytest.param(csc_matrix, id="csc-matrix"),
            pytest.param(csr_array, id="csr-array"),
            pytest.param(csc_array, id="csc-array"),
            pytest.param(_as_dask_array, id="dask"),
            pytest.param(_as_stored_zero_csr, id="csr-stored-zero"),
        ],
    )
    def stored(self, request: pytest.FixtureRequest, adata: ad.AnnData) -> ad.AnnData:
        """``adata`` carrying ``X``'s values in one alternative container."""
        adata.layers["store"] = request.param(np.asarray(adata.X, dtype=float))
        return adata

    def test_the_read_keeps_both_axes_and_the_store_when_a_whole_layer_is_read(self, stored):
        """A layer read is dense with both axes intact and leaves the store unmutated."""
        source = stored.layers["store"]
        before_nnz = source.nnz if issparse(source) else None
        out = AnnDataEngine(stored).execute(col(layer_name="store"))
        assert np.shape(out) == (4, 3)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(stored.X, dtype=float))
        assert not issparse(out), f"{type(out).__name__} came back sparse"
        # stored zeros are read, not restructured away
        if before_nnz is not None:
            assert source.nnz == before_nnz
        # a masked entry stays masked through the read
        if np.ma.isMaskedArray(source):
            assert np.ma.isMaskedArray(out)
            assert np.ma.is_masked(out[1, 1])

    def test_the_read_keeps_both_axes_when_the_table_is_degenerate(self, degenerate_adata):
        """A whole-layer read keeps both axes even when one is length one."""
        ad_expr = _AnnDataExpr.from_table(degenerate_adata, col(), query_axis="obs")
        args = (ad_expr.column_key, ad_expr.axis, ad_expr.index)
        out = _AnnDataSelector.data_from_table(
            degenerate_adata, *args, is_ragged=ad_expr.is_ragged
        )
        assert np.shape(out) == degenerate_adata.X.shape
        _x = degenerate_adata.X
        _x = np.asarray(_x.toarray()) if issparse(_x) else _x
        np.testing.assert_array_equal(np.asarray(out), np.asarray(_x))
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    @pytest.mark.parametrize("sparse", [False, True], ids=["h5py-dataset", "csr-dataset"])
    def test_the_read_is_flat_when_one_feature_is_selected_from_a_backed_store(
        self, adata, tmp_path, sparse
    ):
        """A backed read is flat too -- ``CSRDataset`` materializes to CSR."""
        if sparse:
            adata.X = csr_matrix(np.asarray(adata.X, dtype=float))
        path = tmp_path / "backed.h5ad"
        adata.write_h5ad(path)
        backed = ad.read_h5ad(path, backed="r")
        assert not isinstance(backed.X, np.ndarray), "the table is not actually backed"
        out = AnnDataEngine(backed).execute(col("var2"))
        assert np.ndim(out) == 1
        np.testing.assert_array_equal(np.asarray(out), [1, 4, 7, 10])
        assert not issparse(out), f"{type(out).__name__} came back sparse"


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them, or fail naming why not."""

    def test_the_whole_layer_is_read_when_a_column_is_named_only_by_its_layer(self, adata):
        """A column named only by its layer reads that layer, not one feature."""
        out = AnnDataEngine(adata).execute(col(layer_name="normalized"))
        expected = [[100, 101, 102], [103, 104, 105], [106, 107, 108], [109, 110, 111]]
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("field", "field_kwargs", "axis", "expected", "kind"),
        [
            ("ENSG1", {"var_column": "gene_id"}, "obs", [100, 103, 106, 109], "int"),
            ("Y", {"id_column": "shared", "table_key": "obs"}, "var", [103, 104, 105], "int"),
            ("group", {}, "obs", ["A", "B", "A", "C"], "categorical"),
            ("feature_type", {}, "var", ["rna", "protein", "rna"], "categorical"),
            ("score", {}, "obs", [1, 2, 3, 4], "numeric"),
            (None, {"obs_column": "group"}, "obs", ["A", "B", "A", "C"], "categorical"),
            (None, {"var_column": "gene_id"}, "var", ["ENSG1", "AB1", "ENSG2"], "categorical"),
            ("feature_type", {"value": "rna"}, "obs", "not be found", "error"),
            ("BOGUS", {"var_column": "gene_id"}, "obs", "not be found", "error"),
            ("A", {"obs_column": "group"}, "var", "duplicate", "error"),
            (None, {"obs_column": "group"}, "var", "not be found", "error"),
            (None, {"var_column": "gene_id"}, "obs", "not be found", "error"),
            ("var2", {}, "var", "is an index for the", "error"),
        ],
        ids=[
            "var-identified-on-obs",
            "obs-identified-on-var",
            "own-axis-obs",
            "own-axis-var",
            "own-axis-numeric",
            "obs-named-only-by-fields",
            "var-named-only-by-fields",
            "cross-axis-metadata-named-as-such",
            "genuinely-missing-field",
            "non-unique-id-column",
            "field-inputs-var-column-off-axis",
            "field-inputs-obs-column-off-axis",
            "axis-name-not-a-column-on-its-own-axis",
        ],
    )
    def test_the_column_reads_or_names_its_cause_when_the_axis_and_home_pair_up(
        self, adata, field, field_kwargs, axis, expected, kind
    ):
        """Each (query axis, identifier home) pair reads its values or fails naming its cause."""
        engine = AnnDataEngine(adata, axis=axis)
        expr = (
            where(field, **field_kwargs)
            if "value" in field_kwargs
            else col(field, layer_name="normalized", **field_kwargs)
        )
        if kind == "error":
            with pytest.raises(ValueError, match=expected):
                engine.execute(expr)
            return
        out = engine.execute(expr)
        np.testing.assert_array_equal(np.asarray(out), expected)
        # No alias, no instance key: the raw read container passes through untouched
        assert not isinstance(out, pd.Series)
        if kind == "int":
            assert np.shares_memory(out, adata.layers["normalized"])
        if kind in ("categorical", "duplicate"):
            assert isinstance(out, pd.Categorical)
        if kind == "numeric":
            assert np.shares_memory(np.asarray(out), adata.obs["score"].to_numpy())

    def test_the_output_is_labeled_and_its_values_unchanged_when_aliased(self, adata):
        """An alias sets the output name wherever a label applies; values are unaffected."""
        engine = AnnDataEngine(adata)
        column = col("group").alias("g")
        # compiled name
        assert engine.compile(column).label == "g"
        # reads correct values
        out = engine.execute(column)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])
        # lone labeled series
        out = engine.execute(select(column=column))
        assert isinstance(out, pd.Series)
        assert out.name == "g"
        np.testing.assert_array_equal(out.to_numpy(), ["A", "B", "A", "C"])
        # frame column name
        plan = select(column=[col("group").alias("phenotype"), col("score")])
        out = engine.execute(plan)
        assert list(out.columns) == ["phenotype", "score"]

    @pytest.mark.parametrize(
        ("axis", "name", "expected"),
        [
            pytest.param("obs", "obs_id", ["obs1", "obs2", "obs3", "obs4"], id="obs-index"),
            pytest.param("var", "var_id", ["var1", "var2", "var3"], id="var-index"),
        ],
    )
    def test_the_index_is_read_as_a_named_series_when_the_field_names_it(
        self, adata, axis, name, expected
    ):
        """A field equal to a named axis index reads that index as a Series named by it."""
        getattr(adata, axis).index.name = name
        engine = AnnDataEngine(adata, axis=axis)
        out = engine.execute(col(name))
        assert isinstance(out, pd.Series)
        assert out.name == name
        np.testing.assert_array_equal(out.to_numpy(), expected)
        # the index filters like any other field
        plan = select(column=name, where=where(name, value=expected[1:3], operator="in"))
        np.testing.assert_array_equal(engine.execute(plan).to_numpy(), expected[1:3])

    def test_the_column_wins_when_the_index_shares_its_name(self, adata):
        """A name that is both a column and the index name reads the column."""
        adata.obs.index.name = "group"
        out = AnnDataEngine(adata).execute(col("group"))
        assert isinstance(out, pd.Categorical)
        np.testing.assert_array_equal(np.asarray(out), ["A", "B", "A", "C"])

    def test_the_column_is_rejected_when_it_addresses_another_datatype(self, adata):
        """A column addressed at another datatype names nothing here."""
        with pytest.raises(ValueError, match="dtype was not valid for"):
            AnnDataEngine(adata).compile(col("group", dtype="protein"))

    def test_the_location_is_refused_when_it_is_a_pairwise_matrix(self, adata):
        """A pairwise matrix spans one axis twice, which no read is shaped for."""
        with pytest.raises(NotImplementedError, match="not supported for selection"):
            AnnDataEngine(adata).compile(col("obsp_matrix", table_key="obsp"))
        with pytest.raises(NotImplementedError, match="not supported for selection"):
            AnnDataEngine(adata).compile(col("varp_matrix", table_key="varp"))


class TestWhereEvaluation:
    """Comparisons lower to masks over the addressed column."""

    @pytest.fixture(autouse=True)
    def setup(self, adata, adata_awkward):
        """Setup the test environment."""
        # pylint: disable=attribute-defined-outside-init
        self.engine = AnnDataEngine(adata)
        self.awk_engine = AnnDataEngine(adata_awkward)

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
            pytest.param(
                "group", None, ["A"], [True, False, True, False], id="isin-a-categorical"
            ),
            pytest.param("group", None, None, [True] * 4, id="noop-none"),
            pytest.param("group", None, "*", [True] * 4, id="noop-wildcard"),
            pytest.param("score", "in", 0, [False] * 4, id="falsy-value-is-a-constraint"),
        ],
    )
    def test_the_operator_lowers_to_its_mask_when_the_comparison_is_evaluated(
        self, field, operator, value, expected
    ):
        """Each supported operator lowers to the mask it names."""
        out = self.engine.execute(where(field=field, value=value, operator=operator))
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_the_obs_filter_lands_on_the_query_axis_when_identified_across_axes(self, adata):
        """A feature identified from the other axis filters along the query axis."""
        column_data = col("ENSG1", var_column="gene_id", table_key="var")
        build = where(column_data, 4, ">")
        out = AnnDataEngine(adata, axis="obs").execute(build)
        np.testing.assert_array_equal(np.asarray(out), [False, False, True, True])

    def test_the_var_filter_lands_on_the_query_axis_when_identified_across_axes(self, adata):
        """A feature identified from the other axis filters along the query axis."""
        column_data = col("Y", obs_column="shared", table_key="obs", layer_name="normalized")
        build = where(column_data, 103, ">")
        out = AnnDataEngine(adata, axis="var").execute(build)
        np.testing.assert_array_equal(np.asarray(out), [False, True, True])

    @pytest.mark.parametrize(
        ("field", "field_kwargs", "expected"),
        [
            ("score", {}, [True, False, True, False]),
            ("var2", {}, [True, False, True, False]),
            ("ENSG1", {"var_column": "gene_id"}, [False, True, False, True]),
        ],
        ids=["int-obs-column", "int-feature-read", "int-layer-read"],
    )
    def test_bitwise_and_selects_odd_values_when_the_low_bit_is_tested(
        self, field, field_kwargs, expected
    ):
        """The low bit selects odd values whatever container the read used."""
        out = self.engine.execute(where(field=field, value=1, operator="&", **field_kwargs))
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), expected)
        # ``x | 1`` is nonzero everywhere
        out = self.engine.execute(where(field=field, value=1, operator="|", **field_kwargs))
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), [True, True, True, True])

    def test_bitwise_raises_when_the_data_is_float(self):
        """Floats have no bits to test; numpy's own TypeError surfaces."""
        with pytest.raises(TypeError, match="not supported"):
            self.engine.execute(where(field="frac", value=1, operator="&"))

    @pytest.mark.parametrize(
        ("left", "left_kind", "right", "right_kind", "operator", "expected"),
        [
            (["score"], "col", ["score2"], "col", "gt", [True, False, True, False]),
            (["score"], "col", ["ENSG1", "gene_id"], "col", "ge", [True, False, False, False]),
            (["flag"], "col", ["group", "A"], "where", "eq", [True, True, True, True]),
            (["score"], "col", ["score", "mean"], "agg", "gt", [False, False, True, True]),
            (["score", "mean"], "agg", ["score"], "col", "lt", [False, False, True, True]),
        ],
        ids=[
            "two-obs-columns",
            "var-identified-right-side",
            "boolean-where-right-side",
            "scalar-reduction-on-the-right",
            "scalar-on-the-left-is-not-reversed",
        ],
    )
    def test_the_right_side_compares_elementwise_when_it_is_flat(
        self, left, left_kind, right, right_kind, operator, expected
    ):
        """A compiled right side compares element-wise against the left column's read."""
        left_expr = col(*left) if left_kind == "col" else agg(*left)
        if right_kind == "col":
            right_expr = col(right[0], var_column=right[1] if len(right) > 1 else None)
        else:
            right_expr = agg(*right) if right_kind == "agg" else where(*right)
        #
        out = self.engine.execute(where(left_expr, value=right_expr, operator=operator))
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("left", "right", "operator", "expected"),
        [
            ("awk:a", "score", "ge", [True, True]),
            ("awk:a", "awk:c", "gt", [False, None]),
            ("awk:a", "awk:c", "lt", [True, None]),
        ],
        ids=["flat-broadcasts-into-ragged", "ragged-gt-ragged", "ragged-lt-ragged"],
    )
    def test_the_operands_compare_elementwise_when_either_side_is_ragged(
        self, left, right, operator, expected
    ):
        """Ragged and flat-vs-ragged comparisons combine element-wise; missing stays missing."""
        expected = [[None], [None, None], [*expected, None], []]
        out = self.awk_engine.execute(where(left, value=col(right), operator=operator))
        assert ak.to_list(out) == expected

    def test_the_comparison_raises_when_the_operand_shapes_are_incompatible(self):
        """Shape and layout mismatches between operands raise at evaluation."""
        # incompatible dense
        right = col(layer_name="normalized", table_key="layers")
        with pytest.raises(CompileError, match="incompatible outputs"):
            self.engine.execute(where("score", value=right, operator="eq"))
        # awkward args
        where_data = where("awk:a", value=col("regular:a"), operator="eq")
        with pytest.raises(CompileError, match="incompatible outputs"):
            self.awk_engine.execute(where_data)
        # wrong length
        ragged = self.awk_engine.execute(col("awk:a"))
        with pytest.raises(CompileError, match="incompatible outputs"):
            _OperatorEvaluator.evaluate_pairwise(ragged, Operator.GE, np.arange(3))

    def test_raggedness_is_reported_when_a_flat_left_meets_a_ragged_right(self):
        """A flat-left/ragged-right pair still reports raggedness, so the mask guard fires."""
        plan = select(column="score", where=where("score2", value=col("awk:a"), operator="eq"))
        with pytest.raises(CompileError, match="Cannot filter the flat column"):
            self.awk_engine.execute(plan)
        where_data = where("score2", value=agg("awk:a", "any"), operator="eq")
        reduced = select(column="score", where=where_data)
        out = self.awk_engine.execute(reduced)
        assert not out


class TestRaggedSemantics:
    """Ragged obsm fields are obs-aligned but ragged within each row."""

    def test_the_layout_is_kept_and_the_source_reported_when_the_field_is_ragged(
        self, adata_awkward
    ):
        """Raggedness is orthogonal to the axis; a comparison keeps the ragged layout."""
        engine = AnnDataEngine(adata_awkward)
        compiled = engine.compile(col("awk:a"))
        expected = ("obs", True, "awk:a")
        assert (compiled.axis, compiled.is_ragged, compiled.column_key) == expected
        out = engine.compile(where(field="awk:a", value=5, operator="eq"))
        expected = [[None], [None, None], [False, True, None], []]
        assert ak.to_list(out(adata_awkward)) == expected

    def test_the_read_stays_unlabeled_when_a_ragged_field_is_aliased(self, adata_awkward):
        """A ragged read has no labeled container, alias name notwithstanding."""
        out = AnnDataEngine(adata_awkward).execute(select(column=col("awk:a").alias("a")))
        assert isinstance(out, ak.Array)

    @pytest.mark.parametrize(
        ("where_clause", "expected"),
        [
            (
                ("awk:y", ["i", "g"], "in"),
                [[True], [None, True], [False, None, None], []],
            ),
            (
                ("awk:c", [8, 9], "in"),
                [[None], [None, False], [True, None, True], []],
            ),
            (
                ("awk:c", [8, 9], "not_in"),
                [[None], [None, True], [False, None, False], []],
            ),
            (
                ("regular:a", [4, 5], "in"),
                [[False, False], [True, False], [True, False], [False, False]],
            ),
            (
                ("full:a", None, None),
                [[True], [True, True], [True, True, True], []],
            ),
            (
                ("full:a", "*", None),
                [[True], [True, True], [True, True, True], []],
            ),
        ],
        ids=[
            "strings-go-through-the-arrow-kernel",
            "numbers-or-together-element-wise-equality",
            "not-in-inverts-the-membership-mask",
            "equal-length-rows-take-the-numpy-fast-path",
            "no-op-none",
            "no-op-wildcard",
        ],
    )
    def test_the_filter_is_elementwise_when_membership_or_a_noop_meets_a_ragged_field(
        self, adata_awkward, where_clause, expected
    ):
        """Membership and no-op filters are element-wise; missing elements read False."""
        out = AnnDataEngine(adata_awkward).execute(where(*where_clause))
        assert ak.to_list(out) == expected

    @pytest.mark.parametrize(
        ("value_a", "value_c", "expected"),
        [
            (5, 9, [[None], [None, None], [False, None, None], []]),
            (4, 8, [[None], [None, None], [True, None, None], []]),
        ],
        ids=["different-elements-satisfy-each-side", "one-element-satisfies-both"],
    )
    def test_the_same_element_must_satisfy_both_sides_when_ragged_predicates_combine(
        self, adata_awkward, value_a, value_c, expected
    ):
        """Element-wise AND needs the same element to satisfy both sides."""
        plan = and_(
            where(field="awk:a", value=value_a, operator="eq"),
            where(field="awk:c", value=value_c, operator="eq"),
        )
        compiled = AnnDataEngine(adata_awkward).compile(plan)
        assert ak.to_list(compiled(adata_awkward)) == expected

    @pytest.mark.parametrize(
        ("field", "value", "expected_key", "expected"),
        [
            ("awk:a", 5, "awk:a", [[None], [None, None], [False, True, None], []]),
            ("awk:b", 2, "awk:b", [[None], [False, None], [None, None, False], []]),
        ],
        ids=[
            "row-2-is-group-A-so-the-element-is-kept",
            "row-1-has-b-2-but-is-group-B-so-it-is-masked-out",
        ],
    )
    def test_the_flat_mask_broadcasts_across_rows_when_combined_with_a_ragged_one(
        self, adata_awkward, field, value, expected_key, expected
    ):
        """A flat obs mask broadcasts across each ragged row rather than being reduced."""
        left = where(field=field, value=value, operator="eq")
        right = where(field="group", value=["A"])
        compiled = AnnDataEngine(adata_awkward).compile(and_(left, right))
        expected_data = (True, expected_key, "obs")
        assert (compiled.is_ragged, compiled.column_key, compiled.axis) == expected_data
        assert ak.to_list(compiled(adata_awkward)) == expected

    def test_the_scalar_broadcasts_across_every_element_when_the_field_is_ragged(
        self, adata_awkward
    ):
        """A 0-d right side compares against every ragged element; missing stays missing."""
        compiled = AnnDataEngine(adata_awkward).compile(
            where("awk:a", value=agg("score", "mean"), operator="gt")
        )
        expected = (True, "awk:a", "obs")
        assert (compiled.is_ragged, compiled.column_key, compiled.axis) == expected
        expected = [[None], [None, None], [True, True, None], []]
        assert ak.to_list(compiled(adata_awkward)) == expected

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
        assert ak.to_list(out) == ak.to_list(source["a"] == 5)
        #
        data = [[{"a": 1}], [{"a": 5}], [{"a": 5}], [{"a": 3}]]
        adata_awkward.obsm["other"] = ak.Array(data)
        with pytest.raises(CompileError, match="different sources"):
            AnnDataEngine(adata_awkward).execute(and_(left, right))

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            pytest.param(("awk:a", "awk:c"), "awk:a", id="a-then-c"),
            pytest.param(("awk:c", "awk:a"), "awk:c", id="c-then-a"),
        ],
    )
    def test_the_logical_reports_the_first_ragged_key_when_operands_are_ordered(
        self, adata_awkward, fields, expected
    ):
        """The key a logical node reports follows operand order, not set iteration."""
        left = where(field=fields[0], value=5, operator="eq")
        right = where(field=fields[1], value=9, operator="eq")
        plan = and_(left, right)
        assert AnnDataEngine(adata_awkward).compile(plan).column_key == expected

    def test_the_operands_stay_distinct_when_they_read_the_same_key(self, adata_awkward):
        """Two predicates over one key combine by their data, not the name they share."""
        plan = and_(
            where(field="awk:a", value=5, operator="eq"),
            where(field="awk:a", value=4, operator="eq"),
        )
        out = AnnDataEngine(adata_awkward).execute(plan)
        assert ak.to_list(out) == [[None], [None, None], [False, False, None], []]

    @pytest.mark.parametrize(
        ("field", "value", "operator"),
        [
            ("awk:a", 0, "ge"),
            ("awk:y", ["j"], "not_in"),
            ("awk:a", [1.0], "not_in"),
        ],
        ids=["direct-comparison-mask", "string-not-in", "numeric-not-in"],
    )
    def test_the_mask_keeps_missing_elements_when_the_field_is_ragged(
        self, adata_awkward, field, value, operator
    ):
        """Missing elements stay missing through comparison and membership masks alike."""
        out = AnnDataEngine(adata_awkward).execute(where(field, value, operator))
        source = adata_awkward.obsm["awk"][field.split(":")[1]]
        assert ak.to_list(ak.is_none(out, axis=1)) == ak.to_list(ak.is_none(source, axis=1))

    def test_no_rows_are_dropped_when_a_ragged_selection_meets_an_empty_field(self, adata):
        """Element selection happens first, and rows are never dropped."""
        expected = [[9.0], [], [9.0, 9.0], [9.0]]
        rows = [[1.0, 9.0], [], [9.0, 3.0, 9.0], [9.0]]
        adata.obsm["awk"] = ak.Array([[{"a": value} for value in row] for row in rows])
        plan = select(column="awk:a", where={"field": "awk:a", "operator": "eq", "value": 9.0})
        output = AnnDataEngine(adata).execute(plan)
        assert isinstance(output, ak.Array)
        assert ak.to_list(output) == expected


class TestLogicalEvaluation:
    """Boolean combination of flat predicates."""

    @pytest.mark.parametrize(
        ("case", "left", "right", "expected"),
        [
            ("and", ("group", ["A"]), ("score", 2, "gt"), [False, False, True, False]),
            ("or", ("group", ["C"]), ("score", 1, "eq"), [True, False, False, True]),
            ("not", ("group", ["A"]), None, [False, True, False, True]),
        ],
        ids=["and", "or", "not"],
    )
    def test_the_masks_combine_when_a_logical_operator_is_applied(
        self, adata, case, left, right, expected
    ):
        """AND, OR and NOT combine masks as expected."""
        _in = (where(*left), where(*right) if right else None)
        expr = and_(*_in) if case == "and" else or_(*_in) if case == "or" else not_(_in[0])
        out = AnnDataEngine(adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_the_logical_raises_when_its_predicates_land_on_different_axes(self, adata):
        """A logical node refuses predicates that land on, or cross into, different axes."""
        left = where(field="score", value=1, operator="gt")
        right = where(field="loadings", table_key="varm", value=1, operator="gt")
        with pytest.raises(CompileError, match="different axes"):
            AnnDataEngine(adata).compile(and_(left, right))


class TestAggEvaluation:
    """Reductions over flat columns; the ragged-to-flat boundary is ``TestRaggedReduction``."""

    @pytest.mark.parametrize(
        ("operator", "expected"), [("mean", 2.5), ("any", True), ("all", True)]
    )
    def test_the_column_collapses_to_a_scalar_when_a_reduction_is_applied(
        self, adata, operator, expected
    ):
        """A reduction over a flat column collapses it entirely, so the artifact has no axis."""
        compiled = AnnDataEngine(adata).compile(agg("score", operator))
        assert compiled(adata) == expected
        assert (compiled.return_type, compiled.axis) == ("scalar", None)

    @pytest.mark.parametrize(
        ("axis", "operator", "expected"),
        [
            ("obs", "any", [False, False, True, True]),
            ("var", "all", [False, False, False]),
        ],
        ids=["any-over-features-per-obs", "all-over-observations-per-var"],
    )
    def test_the_mask_collapses_onto_the_query_axis_when_a_whole_layer_reduces(
        self, adata, axis, operator, expected
    ):
        """A whole-layer predicate reduces along the other axis onto the query axis."""
        plan = agg(where(col(layer_name="X"), 5, ">"), operator)
        out = AnnDataEngine(adata, axis=axis).execute(plan)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_the_return_type_stays_scalar_when_two_reductions_are_compared(self, adata):
        """Comparing two scalar reductions returns a scalar, not a mask."""
        predicate = where(agg("score", "mean"), value=2, operator="gt")
        assert AnnDataEngine(adata).compile(predicate).return_type == "scalar"
        joined = and_(predicate, predicate)
        assert AnnDataEngine(adata).compile(joined).return_type == "scalar"

    def test_the_predicate_is_refused_as_a_mask_when_it_is_scalar(self, adata):
        """A scalar comparison cannot filter a projection or be returned as a mask."""
        predicate = where(agg("score", "mean"), value=2, operator="gt")
        with pytest.raises(CompileError, match="not a boolean mask"):
            AnnDataEngine(adata).compile(select(column="score", where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            AnnDataEngine(adata).select_masks(select(where=predicate))


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param(AggregateOperator.ANY, [False, False, True, False], id="any"),
            pytest.param(AggregateOperator.ALL, [False, False, False, False], id="all"),
        ],
    )
    def test_the_ragged_dimension_flattens_and_the_axis_stays_when_reduced(
        self, adata_awkward, operator, expected
    ):
        """The trailing empty row reduces to False under both operators; missing is not True."""
        engine = AnnDataEngine(adata_awkward)
        predicate = where(field="awk:a", value=5, operator="eq")
        compiled = engine.compile(Agg(column=predicate, operator=operator))
        raw = compiled(adata_awkward)
        expected_data = (False, "obs", "values")
        assert (compiled.is_ragged, compiled.axis, compiled.return_type) == expected_data
        assert isinstance(raw, np.ndarray)
        assert raw.dtype == bool
        np.testing.assert_array_equal(raw, expected)

    def test_all_is_false_when_the_ragged_row_is_empty(self, adata_awkward):
        """Row 4 of the fixture is empty; a reduced all-filter must not select it."""
        agg_data = agg(where("awk:a", value=0, operator="ge"), "all")
        out = AnnDataEngine(adata_awkward).execute(agg_data)
        assert not np.asarray(out)[3]

    def test_all_reduces_over_present_values_when_a_row_has_missing_elements(
        self, adata_awkward
    ):
        """A row of [value, None] reduces over the present values only."""
        agg_data = agg(where("awk:b", value=0, operator="ge"), "all")
        out = AnnDataEngine(adata_awkward).execute(agg_data)
        np.testing.assert_array_equal(np.asarray(out), [False, True, True, False])

    def test_the_logical_stays_ragged_when_an_operand_is_ragged(self, adata_awkward):
        """A logical node is ragged when an operand still is, whatever key it carries."""
        engine = AnnDataEngine(adata_awkward)
        ragged = where(field="awk:a", value=5, operator="eq")
        right = where(field="group", value="A")
        where_field = and_(Agg(column=ragged, operator=AggregateOperator.ANY), right)
        reduced = select(where=where_field)
        assert engine.compile(reduced).is_ragged is False
        mask = engine.select_masks(reduced)
        np.testing.assert_array_equal(mask, [False, False, True, False])
        both_ragged = and_(ragged, where(field="awk:c", value=9, operator="eq"))
        assert engine.compile(both_ragged).is_ragged is True

    def test_the_reduced_mask_broadcasts_when_combined_with_a_still_ragged_one(
        self, adata_awkward
    ):
        """Combining a reduced ragged mask with a still-ragged one broadcasts, not crashes."""
        engine = AnnDataEngine(adata_awkward)
        where_data = where(field="awk:a", value=5, operator="eq")
        reduced = Agg(column=where_data, operator=AggregateOperator.ANY)
        still_ragged = where(field="awk:c", value=9, operator="eq")
        compiled = engine.compile(and_(reduced, still_ragged))
        out = compiled(adata_awkward)
        assert compiled.is_ragged is True
        assert ak.to_list(out) == [[None], [None, False], [False, None, True], []]

    def test_the_predicate_filters_a_flat_column_when_it_has_been_reduced(self, adata_awkward):
        """Once reduced, a ragged predicate is a normal obs mask."""
        predicate = where(field="awk:a", value=5, operator="eq")
        where_data = Agg(column=predicate, operator=AggregateOperator.ANY)
        plan = Select(column=(col("group"),), where=where_data)
        compiled = AnnDataEngine(adata_awkward).compile(plan)
        out = compiled(adata_awkward)
        np.testing.assert_array_equal(np.asarray(out), ["A"])

    def test_the_filter_is_refused_when_a_ragged_predicate_meets_a_flat_column(
        self, adata_awkward
    ):
        """The compiler refuses to reduce implicitly, and says how to fix it."""
        predicate = where(field="awk:a", value=5, operator="eq")
        plan = Select(column=(col("group"),), where=predicate)
        with pytest.raises(CompileError, match="Wrap the array input"):
            AnnDataEngine(adata_awkward).compile(plan)


class TestInstanceKeyTracking:
    """``CompiledExpr.instance_key`` tracks an asserted grain; it labels nothing."""

    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            pytest.param(col("score"), None, id="unasserted-stays-none"),
            pytest.param(col("score", instance_key="cell_id"), "cell_id", id="scalar-copied"),
            pytest.param(
                col("score", instance_key=("regions", "cell_id")),
                ("regions", "cell_id"),
                id="compound-copied",
            ),
            pytest.param(
                agg("score", "mean", instance_key="cell_id"), None, id="flat-cleared"
            ),
            pytest.param(
                agg(col(layer_name="normalized", instance_key="cell_id"), "any"),
                None,
                id="two-dimensional-cleared",
            ),
        ],
    )
    def test_the_artifact_tracks_the_asserted_grain_when_compiled(self, adata, expr, expected):
        """The Column's assertion is copied, never declared keys; a flat reduction clears it."""
        assert AnnDataEngine(adata).compile(expr).instance_key == expected

    def test_the_grain_is_kept_when_a_ragged_field_reduces(self, adata_awkward):
        """A ragged reduction stays row-aligned, so the asserted grain survives it."""
        predicate = where(col("awk:a", instance_key="cell_id"), 5, "eq")
        compiled = AnnDataEngine(adata_awkward).compile(agg(predicate, "any"))
        assert compiled.instance_key == "cell_id"

    def test_the_projection_is_unlabeled_when_a_grain_is_asserted(self, adata):
        """An asserted grain labels neither the bare read nor the frame of several columns."""
        engine = AnnDataEngine(adata)
        out = engine.execute(Select(column=(col("score", instance_key="cell_id"),)))
        assert isinstance(out, pd.api.extensions.ExtensionArray)
        np.testing.assert_array_equal(np.asarray(out), [1, 2, 3, 4])
        plan = select(column=[col("group"), col("score", instance_key=("regions", "cell_id"))])
        frame = engine.execute(plan)
        assert list(frame.columns) == ["group", "score"]
        np.testing.assert_array_equal(frame.index, [0, 1, 2, 3])


class TestSelectEvaluation:
    """Projection with an optional filter."""

    @pytest.mark.parametrize(
        ("field", "value", "expected"),
        [
            pytest.param("group", ["A", "B"], ["A", "B", "A"], id="filter-narrows-the-column"),
            pytest.param("score", None, [1, 2, 3, 4], id="no-filter-at-all"),
        ],
    )
    def test_the_projection_is_masked_and_the_source_untouched_when_filtered(
        self, adata, field, value, expected
    ):
        """The projected column is masked by the predicate; the source is not mutated."""
        before = adata.obs[field].copy()
        expr = AnnDataEngine(adata).compile(select(field=field, value=value))
        np.testing.assert_array_equal(np.asarray(expr(adata)), expected)
        np.testing.assert_array_equal(np.asarray(adata.obs[field]), np.asarray(before))

    def test_the_matrix_is_returned_when_the_column_or_select_is_empty(self, adata):
        """An empty column or select returns the matrix by default."""
        np.testing.assert_array_equal(
            np.asarray(adata.X),
            AnnDataEngine(adata).execute(Select(column=col())),
        )
        # axis change
        np.testing.assert_array_equal(
            np.asarray(adata.X),
            AnnDataEngine(adata, axis="var").execute(Select(column=col())),
        )
        # empty plan
        np.testing.assert_array_equal(
            np.asarray(adata.X), AnnDataEngine(adata).execute(Select())
        )

    def test_the_filter_is_rejected_when_it_produces_values_not_a_mask(self, adata):
        """``mean`` reduces to a value, and a value selects nothing."""
        plan = Select(
            column=(col("score"),),
            where=Agg(column=col("score"), operator=AggregateOperator.MEAN),
        )
        with pytest.raises(CompileError, match="not a boolean mask"):
            AnnDataEngine(adata).compile(plan)

    def test_the_select_is_refused_when_it_groups_even_with_nothing_projected(self, adata):
        """A ``groupby`` is refused even when nothing is projected."""
        plan = Select(groupby=(col("group"),))
        with pytest.raises(NotImplementedError, match="groupby"):
            AnnDataEngine(adata).select_data(plan)

    @pytest.mark.parametrize(
        ("value", "rows"),
        [
            pytest.param(None, [0, 1, 2, 3], id="unfiltered"),
            pytest.param(["A"], [0, 2], id="filtered"),
        ],
    )
    def test_one_frame_is_returned_when_several_columns_are_projected(
        self, adata, value, rows
    ):
        """A multi-column projection yields one frame of named columns, rows keyed by position."""
        predicate = None if value is None else where(field="group", value=value, operator="in")
        plan = Select(column=(col("group"), col("score")), where=predicate)
        out = AnnDataEngine(adata).compile(plan)(adata)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["group", "score"]
        np.testing.assert_array_equal(
            np.asarray(out["group"]), np.asarray(["A", "B", "A", "C"])[rows]
        )
        np.testing.assert_array_equal(np.asarray(out["score"]), np.array([1, 2, 3, 4])[rows])
        np.testing.assert_array_equal(out.index, rows)
        assert out["score"].dtype.kind in "iuf"
        assert isinstance(out["group"].dtype, pd.CategoricalDtype)

    def test_the_rows_are_filtered_and_labeled_when_the_condition_is_aliased(self, adata):
        """select(column=alias(where(...))) filters the rows and labels the output."""
        column_data = alias(where("score", value=2, operator="ge"), "s")
        out = AnnDataEngine(adata).execute(select(column=column_data))
        assert list(out) == [2, 3, 4]
        assert out.name == "s"

    def test_two_frame_columns_are_produced_when_the_same_field_is_projected_twice(
        self, adata
    ):
        """Projecting one field twice yields two frame columns, not a collapsed one."""
        out = AnnDataEngine(adata).execute(select(column=["score", "score"]))
        assert out.shape == (4, 2)
        np.testing.assert_array_equal(np.asarray(out), [[1, 1], [2, 2], [3, 3], [4, 4]])

    def test_the_reductions_project_as_one_labeled_row_when_both_are_scalar(self, adata):
        """Scalar reductions project as one labeled row instead of crashing."""
        left = agg("score", "mean").alias("mean_score")
        right = agg("score", "any").alias("any_score")
        plan = select(column=[left, right])
        out = AnnDataEngine(adata).execute(plan)
        assert list(out.columns) == ["mean_score", "any_score"]
        assert len(out) == 1
        assert out["mean_score"].iloc[0] == 2.5

    def test_the_flat_column_cannot_be_filtered_when_the_mask_spans_both_axes(self, adata):
        """A whole-layer predicate has no per-row shape to filter a flat column with."""
        plan = select(column="score", where={"layer_name": "X", "operator": "gt", "value": 5})
        with pytest.raises(CompileError, match="spans both table axes"):
            AnnDataEngine(adata).compile(plan)

    def test_the_result_is_a_masked_array_when_the_mask_spans_both_axes(self, adata):
        """A whole-layer predicate filtering a whole-layer projection masks it shape-preserving."""
        plan = select(
            column={"layer_name": "normalized"},
            where={"layer_name": "X", "operator": "gt", "value": 5},
        )
        out = AnnDataEngine(adata).execute(plan)
        assert np.ma.isMaskedArray(out)
        assert out.shape == (4, 3)
        assert np.asarray(out.mask).tolist() == (~(np.asarray(adata.X) > 5)).tolist()
        assert out.compressed().tolist() == [106, 107, 108, 109, 110, 111]


class TestCompileOnceExecuteMany:
    """The artifact is reusable, which is the point of compiling."""

    def test_the_artifact_runs_on_any_table_when_the_schema_is_shared(
        self, adata, adata_awkward
    ):
        """A plan compiled against a schema executes on any table sharing it."""
        expr = where(field="group", value=["A"])
        compiled = AnnDataEngine(adata).compile(expr)
        out = np.asarray(compiled(adata))
        np.testing.assert_array_equal(out, [True, False, True, False])
        awk = np.asarray(compiled(adata_awkward))
        np.testing.assert_array_equal(awk, [True, False, True, False])

    @pytest.mark.parametrize(
        ("field", "value", "expected_axis"),
        [
            pytest.param("group", ["A"], "obs", id="obs-column"),
            pytest.param("gene_id", ["ENSG1"], "var", id="var-column"),
        ],
    )
    def test_the_artifact_carries_the_axis_and_return_type_when_compiled(
        self, adata, field, value, expected_axis
    ):
        """The artifact carries the axis, raggedness and return_type callers need."""
        col_expr = where(field=field, value=value)
        compiled = AnnDataEngine(adata, axis=expected_axis).compile(col_expr)
        expected = (expected_axis, False, "values")
        assert (compiled.axis, compiled.is_ragged, compiled.return_type) == expected


class TestRegionRestriction:
    """``on_region`` restricts a plan to the element's rows of a table annotating several."""

    @pytest.fixture
    def regions(self, adata) -> ad.AnnData:
        """The ``adata`` table over two regions: rows 1-2 ``test_shapes``, 3-4 ``other_shapes``."""
        adata.obs["regions"] = pd.Categorical(["test_shapes"] * 2 + ["other_shapes"] * 2)
        adata.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
        return adata

    def test_the_plan_is_restricted_to_the_region_when_the_table_declares_it(self, regions):
        """The region filter is anded onto the plan's own, so both narrow the rows."""
        engine = AnnDataEngine(regions)
        plan = engine.on_region(
            select(column="score", where=where("score", 1, ">")), "test_shapes"
        )
        assert engine.select_data(plan).tolist() == [2]

    @pytest.mark.parametrize(
        ("declared", "region", "plan_where"),
        [
            pytest.param(False, "test_shapes", None, id="no-region-key"),
            pytest.param(True, "absent_shapes", None, id="region-not-declared"),
            pytest.param(
                True, "test_shapes", where("regions", "other_shapes"), id="region-filtered"
            ),
        ],
    )
    def test_the_plan_is_returned_unchanged_when_the_restriction_stands_down(
        self, regions, declared, region, plan_where
    ):
        """No region key, an undeclared region, or a user's region filter leaves the plan be."""
        if not declared:
            del regions.uns["spatialdata_attrs"]
        plan = select(column="score", where=plan_where)
        assert AnnDataEngine(regions).on_region(plan, region) == plan


class TestEngineRefusesJoinedPlans:
    """A plan carrying a relational join is refused at every engine entry point."""

    @pytest.mark.parametrize(
        ("name", "bound"),
        [
            pytest.param("execute", "unbound", id="execute-unbound"),
            pytest.param("execute", "bound", id="execute-bound"),
            pytest.param("select_data", "unbound", id="select_data-unbound"),
            pytest.param("select_data", "bound", id="select_data-bound"),
            pytest.param("select_masks", "unbound", id="select_masks-unbound"),
            pytest.param("select_masks", "bound", id="select_masks-bound"),
            pytest.param("on_sampleid", "unbound", id="on_sampleid-unbound"),
            pytest.param("on_sampleid", "bound", id="on_sampleid-bound"),
            pytest.param("on_region", "unbound", id="on_region-unbound"),
            pytest.param("on_region", "bound", id="on_region-bound"),
            pytest.param("compile", "unbound", id="compile-unbound"),
            pytest.param("compile", "bound", id="compile-bound"),
        ],
    )
    def test_every_entry_point_refuses_the_plan_when_it_carries_a_join(
        self, adata, name, bound
    ):
        """Every engine entry point refuses a plan carrying a relational join."""
        joins = {
            "unbound": Join(),
            "bound": Join(
                left=Column(field="cell_id"), right=Column(field="cell_id", table_name="t")
            ),
        }
        plan = Select(join=joins[bound])
        with pytest.raises(NotImplementedError, match="relational join"):
            getattr(AnnDataEngine(adata), name)(plan)
