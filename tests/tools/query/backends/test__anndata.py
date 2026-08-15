"""Behavior tests for the AnnData query backend: what compiles and what it computes."""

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
        """A failed gate means the column addresses elsewhere, not an error."""
        column = col("score", table_name=table_name, dtype=dtype)
        assert backend.get_query_keys(column, mock_adata, element_id=element_id) is None


class TestCrossAxisErrorContract:
    """A column that cannot resolve fails with the message naming its actual cause."""

    @pytest.mark.parametrize(
        ("column", "kwargs", "axis", "match"),
        [
            ("feature_type", {"value": "rna"}, "obs", "not be found"),
            ("BOGUS", {"var_column": "gene_id"}, "obs", "not be found"),
            ("A", {"obs_column": "group"}, "var", "duplicate values"),
            (None, {"var_column": "gene_id", "table_key": "var"}, "obs", "not be found"),
            (None, {"obs_column": "group", "table_key": "obs"}, "var", "not be found"),
            ("var2", {}, "var", "is an index for the"),
        ],
        ids=[
            "cross-axis-metadata-named-as-such",
            "genuinely-missing-field",
            "non-unique-id-column",
            "field-inputs-var-column-off-axis",
            "field-inputs-obs-column-off-axis",
            "axis-name-not-a-column-on-its-own-axis",
        ],
    )
    def test_a_column_that_cannot_resolve_raises_the_matching_error(
        self, mock_adata, column, kwargs, axis, match
    ):
        """Each unresolved or mismatched column raises the message naming its cause."""
        expr = where(column, **kwargs) if "value" in kwargs else col(column, **kwargs)
        with pytest.raises(CompileError, match=match):
            AnnDataEngine(mock_adata, axis=axis).compile(expr)

    def test_a_join_across_axes_raises(self, mock_adata):
        """A join cannot combine predicates that land on, or cross into, different axes."""
        left = where(field="score", value=1, operator="gt")
        right = where(field="loadings", table_key="varm", value=1, operator="gt")
        with pytest.raises(CompileError, match="different axes"):
            AnnDataEngine(mock_adata).compile(and_(left, right))


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them."""

    def test_a_layer_column_reads_the_whole_layer(self, mock_adata):
        """A column named only by its layer reads that layer, not one feature."""
        out = AnnDataEngine(mock_adata).execute(col(layer_name="normalized"))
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
        ],
        ids=[
            "var-identified-on-obs",
            "obs-identified-on-var",
            "own-axis-obs",
            "own-axis-var",
            "own-axis-numeric",
            "obs-named-only-be-fields",
            "var-named-only-by-fields",
        ],
    )
    def test_input_column_shapes(self, mock_adata, field, field_kwargs, axis, expected):
        """Reads work for every (query_axis, identifier home) combination."""
        column = col(field, layer_name="normalized", **field_kwargs)
        out = AnnDataEngine(mock_adata, axis=axis).execute(column)
        np.testing.assert_array_equal(np.asarray(out), expected)
        # No alias, no instance key: the raw read container passes through untouched
        assert not isinstance(out, pd.Series)
        #
        if field == "int":
            assert np.shares_memory(out, mock_adata.layers["normalized"])
        if field == "categorical":
            assert isinstance(out, pd.Categorical)
        if field == "numeric":
            assert np.shares_memory(np.asarray(out), mock_adata.obs["score"].to_numpy())

    def test_an_alias_labels_the_output_without_changing_its_values(self, mock_adata):
        """An alias sets the output name wherever a label applies; values are unaffected."""
        engine = AnnDataEngine(mock_adata)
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
        # instance key retention
        out = engine.execute(Select(column=(col("score", instance_key="cell_id").alias("s"),)))
        assert isinstance(out, pd.Series)
        assert out.name == "s"
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])

    def test_a_column_that_does_not_apply_to_the_table_is_rejected(self, mock_adata):
        """A column addressed at another datatype names nothing here."""
        with pytest.raises(ValueError, match="dtype was not valid for"):
            AnnDataEngine(mock_adata).compile(col("group", dtype="protein"))

    def test_a_pairwise_matrix_is_not_a_selectable_location(self, mock_adata):
        """A pairwise matrix spans one axis twice, which no read is shaped for."""
        with pytest.raises(NotImplementedError, match="not supported for selection"):
            AnnDataEngine(mock_adata).compile(col("obsp_matrix", table_key="obsp"))
        with pytest.raises(NotImplementedError, match="not supported for selection"):
            AnnDataEngine(mock_adata).compile(col("varp_matrix", table_key="varp"))


class TestReadsAreNotCopied:
    """Reads hand back the stored buffer; only the boundary materializes."""

    def test_reads_share_the_stored_buffer(self, mock_adata):
        """Reads hand back the stored buffer, unmutated; only the boundary materializes."""
        # evaluation-does-not-mutate-the-source
        before = mock_adata.obs["group"].copy()
        out = AnnDataEngine(mock_adata).execute(where(field="group", value=["A"]))
        np.testing.assert_array_equal(np.asarray(out), [True, False, True, False])
        np.testing.assert_array_equal(np.asarray(mock_adata.obs["group"]), np.asarray(before))

    def test_sparse_layer_storage_is_untouched(self, mock_adata):
        """Ensure that the sparse layer's storage is not modified during a query.

        Built from the CSR triple so ``data[0]`` is a stored zero; assigning
        one after the fact would restructure the matrix instead.
        """
        mock_adata.layers["sparse"] = csr_matrix(
            (
                np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
                np.array([0, 2, 0, 1, 2]),
                np.array([0, 2, 3, 3, 5]),
            ),
            shape=(4, 3),
        )
        before_nnz = mock_adata.layers["sparse"].nnz
        out = AnnDataEngine(mock_adata).execute(col(layer_name="sparse"))
        assert mock_adata.layers["sparse"].nnz == before_nnz
        assert isinstance(out, np.ndarray)


def _as_masked_array(base: np.ndarray) -> np.ma.MaskedArray:
    """A copy of ``base`` wrapped as an all-unmasked masked array."""
    return np.ma.masked_array(base.copy(), mask=np.zeros(base.shape, dtype=bool))


def _as_dask_array(base: np.ndarray) -> da.Array:
    """A copy of ``base`` chunked as a dask array."""
    return da.from_array(base.copy(), chunks=(2, 3))


class TestLayerStorageTypes:
    """A read has the same shape whatever container the layer is stored in."""

    @pytest.fixture(
        params=[
            pytest.param(np.copy, id="ndarray"),
            pytest.param(_as_masked_array, id="masked-array"),
            pytest.param(csr_matrix, id="csr-matrix"),
            pytest.param(csc_matrix, id="csc-matrix"),
            pytest.param(csr_array, id="csr-array"),
            pytest.param(csc_array, id="csc-array"),
            pytest.param(_as_dask_array, id="dask"),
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
        column_data = col(col_name, layer_name="store")
        ad_expr = _AnnDataExpr.from_table(stored, column_data, query_axis=query_axis)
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
        """A whole-layer read keeps both axes even when one is length one."""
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
        """A masked entry stays masked through the read."""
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
        backed = ad.read_h5ad(path, backed="r")
        assert not isinstance(backed.X, np.ndarray), "the table is not actually backed"
        out = AnnDataEngine(backed).execute(col("var2"))
        assert np.ndim(out) == 1
        np.testing.assert_array_equal(np.asarray(out), [1, 4, 7, 10])
        assert not issparse(out), f"{type(out).__name__} came back sparse"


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
        """Each supported operator lowers to the mask it names."""
        expr = where(field=field, value=value, operator=operator)
        out = AnnDataEngine(mock_adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_obs_cross_axis_identified_filters(self, mock_adata):
        """A feature identified from the other axis filters along the query axis."""
        column_data = col("ENSG1", var_column="gene_id", table_key="var")
        build = where(column_data, 4, ">")
        out = AnnDataEngine(mock_adata, axis="obs").execute(build)
        np.testing.assert_array_equal(np.asarray(out), [False, False, True, True])

    def test_var_cross_axis_identified_filters(self, mock_adata):
        """A feature identified from the other axis filters along the query axis."""
        column_data = col("Y", obs_column="shared", table_key="obs", layer_name="normalized")
        build = where(column_data, 103, ">")
        out = AnnDataEngine(mock_adata, axis="var").execute(build)
        np.testing.assert_array_equal(np.asarray(out), [False, True, True])


class TestBitwiseOperators:
    """Bitwise ops read flags out of integer data and produce boolean masks."""

    @pytest.fixture(autouse=True)
    def setup(self, mock_adata, mock_adata_awkward):
        """Setup the test environment."""
        # pylint: disable=attribute-defined-outside-init
        self.engine = AnnDataEngine(mock_adata)
        self.awk_engine = AnnDataEngine(mock_adata_awkward)

    @pytest.mark.parametrize(
        ("field", "field_kwargs", "expected"),
        [
            ("score", {}, [True, False, True, False]),
            ("var2", {}, [True, False, True, False]),
            ("ENSG1", {"var_column": "gene_id"}, [False, True, False, True]),
        ],
        ids=["int-obs-column", "int-feature-read", "int-layer-read"],
    )
    def test_bitwise_and_reads_the_flag_bit(self, field, field_kwargs, expected):
        """The low bit selects odd values whatever container the read used."""
        out = self.engine.execute(where(field=field, value=1, operator="&", **field_kwargs))
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), expected)
        # ``x | 1`` is nonzero everywhere
        out = self.engine.execute(where(field=field, value=1, operator="|", **field_kwargs))
        assert np.asarray(out).dtype == bool
        np.testing.assert_array_equal(np.asarray(out), [True, True, True, True])

    def test_bitwise_on_float_data_raises(self):
        """Floats have no bits to test; numpy's own TypeError surfaces."""
        with pytest.raises(TypeError, match="not supported"):
            self.engine.execute(where(field="frac", value=1, operator="&"))


class TestExpressionOperands:
    """A compiled right side compares element-wise against the left read."""

    @pytest.fixture(autouse=True)
    def setup(self, mock_adata, mock_adata_awkward):
        """Setup the test environment."""
        # pylint: disable=attribute-defined-outside-init
        self.engine = AnnDataEngine(mock_adata)
        self.awk_engine = AnnDataEngine(mock_adata_awkward)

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
    def test_flat_right_sides_compare_elementwise_against_the_left_read(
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
    def test_ragged_operands_compare_elementwise(self, left, right, operator, expected):
        """Ragged and flat-vs-ragged comparisons combine element-wise; missing stays missing."""
        expected = [[None], [None, None], [*expected, None], []]
        out = self.awk_engine.execute(where(left, value=col(right), operator=operator))
        assert ak.to_list(out) == expected

    def test_incompatible_operand_shapes_raise(self):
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

    def test_a_flat_left_ragged_right_pair_reports_raggedness_for_the_mask_guard(self):
        """A flat-left/ragged-right pair still reports raggedness, so the mask guard fires."""
        plan = select(column="score", where=where("score2", value=col("awk:a"), operator="eq"))
        with pytest.raises(CompileError, match="Cannot filter the flat column"):
            self.awk_engine.execute(plan)
        where_data = where("score2", value=agg("awk:a", "any"), operator="eq")
        reduced = select(column="score", where=where_data)
        out = self.awk_engine.execute(reduced)
        assert len(out) == 0


class TestJoinEvaluation:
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
    def test_logical_operators(self, mock_adata, case, left, right, expected):
        """AND, OR and NOT combine masks as expected."""
        _in = (where(*left), where(*right) if right else None)
        expr = and_(*_in) if case == "and" else or_(*_in) if case == "or" else not_(_in[0])
        out = AnnDataEngine(mock_adata).execute(expr)
        np.testing.assert_array_equal(np.asarray(out), expected)


class TestInstanceKeyIndex:
    """A column's ``instance_key`` labels the projection it belongs to."""

    def test_a_scalar_key_labels_a_single_projection(self, mock_adata):
        """The result carries the join key, not the table's own labels."""
        expr = Select(column=(col("score", instance_key="cell_id"),))
        out = AnnDataEngine(mock_adata).execute(expr)
        assert isinstance(out, pd.Series)
        np.testing.assert_array_equal(out.index, mock_adata.obs["cell_id"])

    def test_a_pair_key_identifies_rows_that_a_single_key_cannot(self, mock_adata):
        """Instance ids repeat across regions, so the pair is what identifies rows."""
        plan = Select(column=(col("score", instance_key=("regions", "cell_id")),))
        expr = AnnDataEngine(mock_adata).compile(plan)
        out = expr(mock_adata)
        assert isinstance(out.index, pd.MultiIndex)
        assert list(out.index.names) == ["regions", "cell_id"]

    def test_an_aggregations_instance_key_does_not_leak_into_the_frame(self, mock_adata):
        """A reduction's ``instance_key`` is cleared, so it never labels a projection."""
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
        ("field", "value", "expected"),
        [
            pytest.param("group", ["A", "B"], ["A", "B", "A"], id="filter-narrows-the-column"),
            pytest.param("score", None, [1, 2, 3, 4], id="no-filter-at-all"),
        ],
    )
    def test_the_projection_is_masked_by_the_predicate(
        self, mock_adata, field, value, expected
    ):
        """The projected column is masked by the predicate, if there is one."""
        expr = AnnDataEngine(mock_adata).compile(select(field=field, value=value))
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
        """``mean`` reduces to a value, and a value selects nothing."""
        plan = Select(
            column=(col("score"),),
            where=Agg(column=col("score"), operator=AggregateOperator.MEAN),
        )
        with pytest.raises(CompileError, match="not a boolean mask"):
            AnnDataEngine(mock_adata).compile(plan)

    def test_a_mask_narrows_a_whole_layer_read_along_the_join_axis(self, mock_adata):
        """An unaligned whole-layer read is narrowed along the join axis by the mask."""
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
        """A ``groupby`` is refused even when nothing is projected."""
        plan = Select(groupby=(col("group"),))
        with pytest.raises(NotImplementedError, match="groupby"):
            AnnDataEngine(mock_adata).select_data(plan)

    @pytest.mark.parametrize(
        ("value", "rows"),
        [
            pytest.param(None, [0, 1, 2, 3], id="unfiltered"),
            pytest.param(["A"], [0, 2], id="filtered"),
        ],
    )
    def test_multiple_projections_return_one_labeled_frame(self, mock_adata, value, rows):
        """A multi-column projection yields one labeled frame, one column per field."""
        predicate = None if value is None else where(field="group", value=value, operator="in")
        column_data = (col("group"), col("score", instance_key="cell_id"))
        plan = Select(column=column_data, where=predicate)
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

    def test_an_aliased_condition_projects_under_its_label_and_filters(self, mock_adata):
        """select(column=alias(where(...))) filters the rows and labels the output."""
        column_data = alias(where("score", value=2, operator="ge"), "s")
        out = Query(column=column_data).execute(mock_adata)
        assert list(out) == [2, 3, 4]
        assert out.name == "s"

    def test_two_aliased_scalar_aggs_sit_side_by_side(self, mock_adata):
        """Scalar reductions project as one labeled row instead of crashing."""
        left = agg("score", "mean").alias("mean_score")
        right = agg("score", "any").alias("any_score")
        plan = select(column=[left, right])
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
    """Reductions over flat columns; the ragged-to-flat boundary is ``TestRaggedReduction``."""

    @pytest.mark.parametrize(
        ("operator", "expected"), [("mean", 2.5), ("any", True), ("all", True)]
    )
    def test_reduces_a_flat_column_to_a_scalar(self, mock_adata, operator, expected):
        """A reduction over a flat column collapses it entirely, so the artifact has no axis."""
        compiled = AnnDataEngine(mock_adata).compile(agg("score", operator))
        assert compiled(mock_adata) == expected
        assert (compiled.return_type, compiled.axis) == ("scalar", None)

    def test_a_reduction_does_not_leak_the_operands_instance_key(self, mock_adata):
        """A reduction is never instance-key labeled, even when its operand is."""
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
    """Ragged obsm fields are obs-aligned but ragged within each row."""

    def test_a_ragged_field_keeps_its_layout_and_reports_its_source(self, mock_adata_awkward):
        """Raggedness is orthogonal to the axis; a comparison keeps the ragged layout."""
        engine = AnnDataEngine(mock_adata_awkward)
        compiled = engine.compile(col("awk:a"))
        expected = ("obs", True, "awk:a")
        assert (compiled.axis, compiled.is_ragged, compiled.column_key) == expected
        out = engine.compile(where(field="awk:a", value=5, operator="eq"))
        expected = [[None], [None, None], [False, True, None], []]
        assert ak.to_list(out(mock_adata_awkward)) == expected

    def test_an_aliased_ragged_read_stays_unlabeled(self, mock_adata_awkward):
        """A ragged read has no labeled container, alias name notwithstanding."""
        out = AnnDataEngine(mock_adata_awkward).execute(select(column=col("awk:a").alias("a")))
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
    def test_membership_and_no_op_filters_over_a_ragged_field(
        self, mock_adata_awkward, where_clause, expected
    ):
        """Membership and no-op filters are element-wise; missing elements read False."""
        out = AnnDataEngine(mock_adata_awkward).execute(where(*where_clause))
        assert ak.to_list(out) == expected

    @pytest.mark.parametrize(
        ("value_a", "value_c", "expected"),
        [
            (5, 9, [[None], [None, None], [False, None, None], []]),
            (4, 8, [[None], [None, None], [True, None, None], []]),
        ],
        ids=["different-elements-satisfy-each-side", "one-element-satisfies-both"],
    )
    def test_the_same_element_must_satisfy_both_ragged_predicates(
        self, mock_adata_awkward, value_a, value_c, expected
    ):
        """Element-wise AND needs the same element to satisfy both sides."""
        plan = and_(
            where(field="awk:a", value=value_a, operator="eq"),
            where(field="awk:c", value=value_c, operator="eq"),
        )
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)
        assert ak.to_list(compiled(mock_adata_awkward)) == expected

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
    def test_flat_predicate_broadcasts_into_a_ragged_one(
        self, mock_adata_awkward, field, value, expected_key, expected
    ):
        """A flat obs mask broadcasts across each ragged row rather than being reduced."""
        left = where(field=field, value=value, operator="eq")
        right = where(field="group", value=["A"])
        compiled = AnnDataEngine(mock_adata_awkward).compile(and_(left, right))
        expected_data = (True, expected_key, "obs")
        assert (compiled.is_ragged, compiled.column_key, compiled.axis) == expected_data
        assert ak.to_list(compiled(mock_adata_awkward)) == expected

    def test_a_scalar_reduction_broadcasts_across_a_ragged_field(self, mock_adata_awkward):
        """A 0-d right side compares against every ragged element; missing stays missing."""
        compiled = AnnDataEngine(mock_adata_awkward).compile(
            where("awk:a", value=agg("score", "mean"), operator="gt")
        )
        expected = (True, "awk:a", "obs")
        assert (compiled.is_ragged, compiled.column_key, compiled.axis) == expected
        expected = [[None], [None, None], [True, True, None], []]
        assert ak.to_list(compiled(mock_adata_awkward)) == expected

    def test_combines_ragged_predicates_across_matching_layouts(self, mock_adata_awkward):
        """Two obsm names sharing a layout combine element-wise."""
        source = mock_adata_awkward.obsm["awk"]
        mock_adata_awkward.obsm["other"] = ak.Array(
            [[{"a": 5} for _ in row] for row in ak.to_list(source["a"])]
        )
        left = where(field="awk:a", value=5, operator="eq")
        right = where(field="other:a", value=5, operator="eq")
        compiled = AnnDataEngine(mock_adata_awkward).compile(and_(left, right))
        out = compiled(mock_adata_awkward)
        assert ak.to_list(out) == ak.to_list(source["a"] == 5)
        #
        data = [[{"a": 1}], [{"a": 5}], [{"a": 5}], [{"a": 3}]]
        mock_adata_awkward.obsm["other"] = ak.Array(data)
        with pytest.raises(CompileError, match="different sources"):
            AnnDataEngine(mock_adata_awkward).execute(and_(left, right))

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            pytest.param(("awk:a", "awk:c"), "awk:a", id="a-then-c"),
            pytest.param(("awk:c", "awk:a"), "awk:c", id="c-then-a"),
        ],
    )
    def test_a_join_reports_its_first_ragged_operands_key(
        self, mock_adata_awkward, fields, expected
    ):
        """The key a join reports follows operand order, not set iteration."""
        left = where(field=fields[0], value=5, operator="eq")
        right = where(field=fields[1], value=9, operator="eq")
        plan = and_(left, right)
        assert AnnDataEngine(mock_adata_awkward).compile(plan).column_key == expected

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
        plan = where(field=field, value=values, operator="not_in")
        out = AnnDataEngine(mock_adata_awkward).execute(plan)
        source = mock_adata_awkward.obsm["awk"][field.split(":")[1]]
        assert ak.to_list(ak.is_none(out, axis=1)) == ak.to_list(ak.is_none(source, axis=1))

    def test_a_direct_ragged_mask_keeps_missing_elements(self, mock_adata_awkward):
        """An unaggregated ragged mask carries None where the data is missing."""
        out = AnnDataEngine(mock_adata_awkward).execute(where("awk:a", value=0, operator="ge"))
        data_positions = ak.is_none(mock_adata_awkward.obsm["awk"]["a"], axis=1)
        assert ak.to_list(ak.is_none(out, axis=1)) == ak.to_list(data_positions)


class TestRaggedReduction:
    """``any``/``all`` are the explicit ragged-to-flat boundary."""

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param(AggregateOperator.ANY, [False, False, True, False], id="any"),
            pytest.param(AggregateOperator.ALL, [False, False, False, False], id="all"),
        ],
    )
    def test_reduction_flattens_the_ragged_dimension_and_keeps_the_axis(
        self, mock_adata_awkward, operator, expected
    ):
        """The trailing empty row reduces to False under both operators; missing is not True."""
        engine = AnnDataEngine(mock_adata_awkward)
        predicate = where(field="awk:a", value=5, operator="eq")
        compiled = engine.compile(Agg(column=predicate, operator=operator))
        raw = compiled(mock_adata_awkward)
        expected_data = (False, "obs", "values")
        assert (compiled.is_ragged, compiled.axis, compiled.return_type) == expected_data
        assert isinstance(raw, np.ndarray)
        assert raw.dtype == bool
        np.testing.assert_array_equal(raw, expected)

    def test_all_over_an_empty_ragged_row_is_false(self, mock_adata_awkward):
        """Row 4 of the fixture is empty; a reduced all-filter must not select it."""
        agg_data = agg(where("awk:a", value=0, operator="ge"), "all")
        out = AnnDataEngine(mock_adata_awkward).execute(agg_data)
        assert not np.asarray(out)[3]

    def test_all_skips_missing_elements_in_a_row(self, mock_adata_awkward):
        """A row of [value, None] reduces over the present values only."""
        agg_data = agg(where("awk:b", value=0, operator="ge"), "all")
        out = AnnDataEngine(mock_adata_awkward).execute(agg_data)
        np.testing.assert_array_equal(np.asarray(out), [False, True, True, False])

    def test_raggedness_comes_from_the_operands_not_from_a_chosen_key(
        self, mock_adata_awkward
    ):
        """A join is ragged when an operand still is, whatever key it carries."""
        engine = AnnDataEngine(mock_adata_awkward)
        ragged = where(field="awk:a", value=5, operator="eq")
        right = where(field="group", value="A")
        where_field = and_(Agg(column=ragged, operator=AggregateOperator.ANY), right)
        reduced = select(where=where_field)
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
        where_data = where(field="awk:a", value=5, operator="eq")
        reduced = Agg(column=where_data, operator=AggregateOperator.ANY)
        still_ragged = where(field="awk:c", value=9, operator="eq")
        compiled = engine.compile(and_(reduced, still_ragged))
        out = compiled(mock_adata_awkward)
        assert compiled.is_ragged is True
        assert ak.to_list(out) == [[None], [None, False], [False, None, True], []]

    def test_reduced_ragged_predicate_can_filter_a_flat_column(self, mock_adata_awkward):
        """Once reduced, a ragged predicate is a normal obs mask."""
        predicate = where(field="awk:a", value=5, operator="eq")
        where_data = Agg(column=predicate, operator=AggregateOperator.ANY)
        plan = Select(column=(col("group"),), where=where_data)
        compiled = AnnDataEngine(mock_adata_awkward).compile(plan)
        out = compiled(mock_adata_awkward)
        np.testing.assert_array_equal(np.asarray(out), ["A"])

    def test_rejects_filtering_a_flat_column_with_a_ragged_predicate(self, mock_adata_awkward):
        """The compiler refuses to reduce implicitly, and says how to fix it."""
        predicate = where(field="awk:a", value=5, operator="eq")
        plan = Select(column=(col("group"),), where=predicate)
        with pytest.raises(CompileError, match="Wrap the array input"):
            AnnDataEngine(mock_adata_awkward).compile(plan)


class TestCompileOnceExecuteMany:
    """The artifact is reusable, which is the point of compiling."""

    def test_one_artifact_runs_against_two_tables(self, mock_adata, mock_adata_awkward):
        """A plan compiled against a schema executes on any table sharing it."""
        expr = where(field="group", value=["A"])
        compiled = AnnDataEngine(mock_adata).compile(expr)
        out = np.asarray(compiled(mock_adata))
        np.testing.assert_array_equal(out, [True, False, True, False])
        awk = np.asarray(compiled(mock_adata_awkward))
        np.testing.assert_array_equal(awk, [True, False, True, False])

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
        """The artifact carries the axis, raggedness and return_type callers need."""
        col_expr = where(field=field, value=value)
        compiled = AnnDataEngine(mock_adata, axis=expected_axis).compile(col_expr)
        expected = (expected_axis, False, "values")
        assert (compiled.axis, compiled.is_ragged, compiled.return_type) == expected
