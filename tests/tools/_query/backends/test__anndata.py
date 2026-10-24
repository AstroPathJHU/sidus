"""Behavior tests for the AnnData query backend: what compiles and what it computes."""

import anndata as ad
import awkward as ak
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, issparse

from sidus.logging.exceptions import CompileError, CompileLookUpError, QueryMaskShapeError
from sidus.testing import refuse_compute
from sidus.tools._query import agg, alias, and_, col, not_, or_, select, where
from sidus.tools._query._expr import Agg, Column, Join, Select
from sidus.tools._query._types import AggregateOperator
from sidus.tools._query.backends import _anndata as backend
from sidus.tools._query.backends._anndata import AnnDataEngine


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


class TestLayerStorageTypes:
    """A read has the same shape and content whatever container the layer is stored in."""

    @pytest.fixture(
        params=[
            pytest.param(np.ndarray, id="ndarray"),
            pytest.param(np.ma.MaskedArray, id="masked-array"),
            pytest.param(csr_matrix, id="csr-matrix"),
            pytest.param(csc_matrix, id="csc-matrix"),
            pytest.param(csr_array, id="csr-array"),
            pytest.param(csc_array, id="csc-array"),
            pytest.param(da.Array, id="dask"),
        ],
    )
    def stored(self, request: pytest.FixtureRequest, adata: ad.AnnData) -> ad.AnnData:
        """``adata`` carrying ``X``'s values in the container type ``request.param`` names.

        The masked array masks position ``(1, 1)``; the CSR matrix stores every entry
        explicitly, zeros included; the dask array is chunked ``(2, 3)``.
        """
        if issubclass(request.param, np.ma.MaskedArray):
            mask = np.zeros(adata.X.shape, dtype=bool)
            mask[1, 1] = True
            adata.layers["store"] = np.ma.masked_array(adata.X.copy(), mask=mask)
        elif issubclass(request.param, np.ndarray):
            adata.layers["store"] = adata.X.copy()
        elif issubclass(request.param, da.Array):
            adata.layers["store"] = da.from_array(adata.X.copy(), chunks=(2, 3))
        elif issubclass(request.param, csr_matrix):
            rows, cols = adata.X.shape
            matrix = (
                adata.X.ravel(),
                np.tile(np.arange(cols), rows),
                np.arange(0, adata.X.size + 1, cols),
            )
            adata.layers["store"] = csr_matrix(matrix, shape=adata.X.shape)
        else:
            adata.layers["store"] = request.param(adata.X.copy())
        return adata

    def test_the_read_keeps_both_axes_and_the_store_when_a_whole_layer_is_read(self, stored):
        """A layer read is dense with both axes intact and leaves the store unmutated."""
        before_nnz = stored.layers["store"].nnz if issparse(stored.layers["store"]) else None
        out = AnnDataEngine(stored).execute(col(layer_name="store"))
        assert np.shape(out) == (4, 3)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(stored.X, dtype=float))
        assert not issparse(out), f"{type(out).__name__} came back sparse"
        # stored zeros are read, not restructured away
        if before_nnz is not None:
            assert stored.layers["store"].nnz == before_nnz
        # a masked entry stays masked through the read
        if isinstance(stored.layers["store"], np.ma.MaskedArray):
            assert isinstance(out, np.ma.MaskedArray)
            assert np.ma.is_masked(out[1, 1])

    def test_the_read_keeps_both_axes_when_the_table_is_degenerate(self, degenerate_adata):
        """A whole-layer read keeps both axes even when one is length one."""
        out = AnnDataEngine(degenerate_adata).execute(col())
        dense = (
            np.asarray(degenerate_adata.X.toarray())
            if issparse(degenerate_adata.X)
            else np.asarray(degenerate_adata.X)
        )
        assert np.shape(out) == degenerate_adata.X.shape
        np.testing.assert_array_equal(np.asarray(out), dense)
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    @pytest.mark.parametrize("sparse", [False, True], ids=["h5py-dataset", "csr-dataset"])
    def test_the_read_is_flat_for_a_feature_and_holds_the_kept_rows_when_backed(
        self, adata, tmp_path, sparse
    ):
        """A backed read is flat and dense, and a flat filter reads only the rows it keeps."""
        if sparse:
            adata.X = csr_matrix(np.asarray(adata.X, dtype=float))
        path = tmp_path / "backed.h5ad"
        adata.write_h5ad(path)
        backed = ad.read_h5ad(path, backed="r")
        assert not isinstance(backed.X, np.ndarray), "the table is not actually backed"
        engine = AnnDataEngine(backed)
        out = engine.execute(col("var2"))
        assert np.ndim(out) == 1
        np.testing.assert_array_equal(np.asarray(out), [1, 4, 7, 10])
        assert not issparse(out), f"{type(out).__name__} came back sparse"
        # group "A" keeps rows 0 and 2
        matrix = engine.select_data(select(where={"group": "A"}))
        np.testing.assert_array_equal(np.asarray(matrix), [[0, 1, 2], [6, 7, 8]])
        assert not issparse(matrix), f"{type(matrix).__name__} came back sparse"
        feature = engine.select_data(select(column="var2", where={"group": "A"}))
        np.testing.assert_array_equal(np.asarray(feature), [1, 7])
        # a filter nothing matches reads a flat, empty feature
        empty = engine.select_data(select(column="var2", where={"group": "Z"}))
        assert np.shape(empty) == (0,)

    def test_the_layer_stays_lazy_and_holds_the_kept_rows_when_dask_is_filtered(self, adata):
        """A dask layer projected under a flat filter is a lazy array of the kept rows."""
        adata.layers["store"] = da.from_array(adata.X.copy(), chunks=(2, 3))
        plan = select(column={"layer_name": "store"}, where={"group": "A"})
        with dask.config.set(scheduler=refuse_compute):
            out = AnnDataEngine(adata).select_data(plan)
        assert isinstance(out, da.Array)
        np.testing.assert_array_equal(out.compute(), [[0, 1, 2], [6, 7, 8]])


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them, or fail naming why not."""

    @pytest.mark.parametrize(
        ("field", "field_kwargs", "axis", "expected"),
        [
            ("ENSG1", {"var_column": "gene_id"}, "obs", [100, 103, 106, 109]),
            ("Y", {"id_column": "shared", "table_key": "obs"}, "var", [103, 104, 105]),
            ("group", {}, "obs", ["A", "B", "A", "C"]),
            ("feature_type", {}, "var", ["rna", "protein", "rna"]),
            ("score", {}, "obs", [1, 2, 3, 4]),
            (None, {"obs_column": "group"}, "obs", ["A", "B", "A", "C"]),
            (None, {"var_column": "gene_id"}, "var", ["ENSG1", "AB1", "ENSG2"]),
        ],
        ids=[
            "var-identified-on-obs",
            "obs-identified-on-var",
            "own-axis-obs",
            "own-axis-var",
            "own-axis-numeric",
            "obs-named-only-by-fields",
            "var-named-only-by-fields",
        ],
    )
    def test_the_column_reads_its_values_when_the_axis_and_identifier_home_pair_up(
        self, adata, field, field_kwargs, axis, expected
    ):
        """Each (query axis, identifier home) pair reads its values in the raw container."""
        engine = AnnDataEngine(adata, axis=axis)
        out = engine.execute(col(field, layer_name="normalized", **field_kwargs))
        np.testing.assert_array_equal(np.asarray(out), expected)
        assert not isinstance(out, pd.Series)

    def test_the_read_shares_the_tables_buffer_and_keeps_its_container_when_unlabeled(
        self, adata
    ):
        """A layer or metadata read is the table's own buffer; a categorical comes back as one."""
        engine = AnnDataEngine(adata)
        feature = engine.execute(col("ENSG1", var_column="gene_id", layer_name="normalized"))
        assert np.shares_memory(feature, adata.layers["normalized"])
        score = engine.execute(col("score"))
        assert np.shares_memory(np.asarray(score), adata.obs["score"].to_numpy())
        assert isinstance(engine.execute(col("group")), pd.Categorical)

    @pytest.mark.parametrize(
        ("field", "field_kwargs", "axis", "match"),
        [
            ("feature_type", {}, "obs", "not be found"),
            ("BOGUS", {"var_column": "gene_id"}, "obs", "not be found"),
            ("A", {"obs_column": "group"}, "var", "duplicate"),
            (None, {"obs_column": "group"}, "var", "not be found"),
            (None, {"var_column": "gene_id"}, "obs", "not be found"),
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
    def test_the_column_is_refused_naming_its_cause_when_the_axis_and_home_mismatch(
        self, adata, field, field_kwargs, axis, match
    ):
        """A cross-axis name, a missing or non-unique identifier, or an own-axis index raises."""
        with pytest.raises(CompileLookUpError, match=match):
            AnnDataEngine(adata, axis=axis).compile(col(field, **field_kwargs))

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
        """Engines over the flat and the ragged table."""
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

    def test_var_identified_on_obs_when_the_feature_is_identified_across_axes(self, adata):
        """A feature identified from the other axis filters along the query axis."""
        predicate = where(col("ENSG1", var_column="gene_id", table_key="var"), 4, ">")
        out = AnnDataEngine(adata, axis="obs").execute(predicate)
        np.testing.assert_array_equal(np.asarray(out), [False, False, True, True])

    def test_obs_idenified_on_var_when_the_feature_is_identified_across_axes(self, adata):
        """A feature identified from the other axis filters along the query axis."""
        column = col("Y", obs_column="shared", table_key="obs", layer_name="normalized")
        predicate = where(column, 103, ">")
        out = AnnDataEngine(adata, axis="var").execute(predicate)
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
        ("left", "right", "operator", "expected"),
        [
            ("score", "score2", "gt", [True, False, True, False]),
            ("score", "ensg1", "ge", [True, False, False, False]),
            ("flag", "group-is-a", "eq", [True, True, True, True]),
            ("score", "mean-score", "gt", [False, False, True, True]),
            ("mean-score", "score", "lt", [False, False, True, True]),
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
        self, left, right, operator, expected
    ):
        """A compiled right side compares element-wise against the left column's read."""
        operands = {
            "score": col("score"),
            "score2": col("score2"),
            "flag": col("flag"),
            "ensg1": col("ENSG1", var_column="gene_id"),
            "group-is-a": where("group", "A"),
            "mean-score": agg("score", "mean"),
        }
        out = self.engine.execute(
            where(operands[left], value=operands[right], operator=operator)
        )
        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("left", "right", "operator", "expected"),
        [
            ("awk:a", "score", "ge", [[None], [None, None], [True, True, None], []]),
            ("awk:a", "awk:c", "gt", [[None], [None, None], [False, None, None], []]),
            ("awk:a", "awk:c", "lt", [[None], [None, None], [True, None, None], []]),
        ],
        ids=["flat-broadcasts-into-ragged", "ragged-gt-ragged", "ragged-lt-ragged"],
    )
    def test_the_operands_compare_elementwise_when_either_side_is_ragged(
        self, left, right, operator, expected
    ):
        """Ragged and flat-vs-ragged comparisons combine element-wise; missing stays missing."""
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
        # ragged against a two-dimensional read
        where_data = where("awk:a", value=col(layer_name="normalized"), operator="eq")
        with pytest.raises(CompileError, match="incompatible outputs"):
            self.awk_engine.execute(where_data)

    def test_raggedness_is_reported_when_a_flat_left_meets_a_ragged_right(self):
        """A flat-left/ragged-right pair still reports raggedness, so the mask guard fires."""
        plan = select(column="score", where=where("score2", value=col("awk:a"), operator="eq"))
        with pytest.raises(CompileError, match="Cannot filter 'score' with a"):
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
        """Raggedness is orthogonal to the axis; a comparison keeps the layout; no label applies."""
        engine = AnnDataEngine(adata_awkward)
        compiled = engine.compile(col("awk:a"))
        expected = ("obs", True, "awk:a")
        assert (compiled.axis, compiled.is_ragged, compiled.column_key) == expected
        out = engine.execute(where(field="awk:a", value=5, operator="eq"))
        assert ak.to_list(out) == [[None], [None, None], [False, True, None], []]
        assert isinstance(engine.execute(select(column=col("awk:a").alias("a"))), ak.Array)

    @pytest.mark.parametrize(
        ("clause", "expected"),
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
        self, adata_awkward, clause, expected
    ):
        """Membership and no-op filters are element-wise; missing elements read False."""
        assert ak.to_list(AnnDataEngine(adata_awkward).execute(where(*clause))) == expected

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
        left = where(field="awk:a", value=value_a, operator="eq")
        right = where(field="awk:c", value=value_c, operator="eq")
        compiled = AnnDataEngine(adata_awkward).compile(and_(left, right))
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

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            pytest.param(
                "awk:a", [False, False, True, False], id="all-missing-rows-are-false"
            ),
            pytest.param("awk:b", [False, True, True, False], id="present-values-only"),
        ],
    )
    def test_all_reduces_over_present_values_and_an_empty_row_to_false_when_ragged(
        self, adata_awkward, field, expected
    ):
        """A row of [value, None] reduces over its present values; an empty row is never kept."""
        clause = agg(where(field, value=0, operator="ge"), "all")
        out = AnnDataEngine(adata_awkward).execute(clause)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_the_logical_stays_ragged_only_while_an_operand_is_when_a_reduced_mask_combines(
        self, adata_awkward
    ):
        """A reduced mask with a flat one is flat; with a still-ragged one it broadcasts."""
        engine = AnnDataEngine(adata_awkward)
        ragged = where(field="awk:a", value=5, operator="eq")
        reduced = Agg(column=ragged, operator=AggregateOperator.ANY)
        flat = select(where=and_(reduced, where(field="group", value="A")))
        assert engine.compile(flat).is_ragged is False
        np.testing.assert_array_equal(engine.select_masks(flat), [False, False, True, False])
        still_ragged = where(field="awk:c", value=9, operator="eq")
        assert engine.compile(and_(ragged, still_ragged)).is_ragged is True
        compiled = engine.compile(and_(reduced, still_ragged))
        assert compiled.is_ragged is True
        expected = [[None], [None, False], [False, None, True], []]
        assert ak.to_list(compiled(adata_awkward)) == expected

    def test_the_flat_column_is_filtered_once_the_ragged_predicate_is_reduced_and_refused_before(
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
    """``CompiledExpr.instance_key`` tracks an asserted grain; it labels nothing."""

    @pytest.mark.parametrize(
        "instance_key",
        [
            pytest.param(None, id="unasserted-stays-none"),
            pytest.param("cell_id", id="scalar-copied"),
            pytest.param(("regions", "cell_id"), id="compound-copied"),
        ],
    )
    def test_the_artifact_copies_the_asserted_grain_when_a_column_compiles(
        self, adata, instance_key
    ):
        """The Column's assertion is copied, never the table's declared keys."""
        compiled = AnnDataEngine(adata).compile(col("score", instance_key=instance_key))
        assert compiled.instance_key == instance_key

    def test_the_grain_is_cleared_by_a_flat_or_two_dimensional_reduction_and_kept_by_a_ragged_one(
        self, adata, adata_awkward
    ):
        """A flat or 2-D reduction clears the grain; a ragged one stays row-aligned and keeps it."""
        engine = AnnDataEngine(adata)
        compiled = engine.compile(agg("score", "mean", instance_key="cell_id"))
        assert compiled.instance_key is None
        layer = col(layer_name="normalized", instance_key="cell_id")
        assert engine.compile(agg(layer, "any")).instance_key is None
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
        array = np.asarray(adata.X)
        plan = Select(column=col())
        np.testing.assert_array_equal(array, AnnDataEngine(adata).execute(plan))
        # axis change
        np.testing.assert_array_equal(array, AnnDataEngine(adata, axis="var").execute(plan))
        # empty plan
        np.testing.assert_array_equal(array, AnnDataEngine(adata).execute(Select()))

    @pytest.mark.parametrize(
        ("axis", "predicate", "expected"),
        [
            pytest.param("obs", {"group": "A"}, [[0, 1, 2], [6, 7, 8]], id="obs"),
            pytest.param(
                "var", {"feature_type": "rna"}, [[0, 2], [3, 5], [6, 8], [9, 11]], id="var"
            ),
        ],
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

    def test_the_matrix_is_masked_by_a_spanning_filter_and_refused_by_a_ragged_one(
        self, adata_awkward
    ):
        """With nothing projected a spanning filter masks the matrix; a ragged one is refused."""
        engine = AnnDataEngine(adata_awkward)
        out = engine.select_data(
            select(where={"layer_name": "X", "operator": "gt", "value": 5})
        )
        assert np.ma.isMaskedArray(out)
        assert np.asarray(out.mask).tolist() == [
            [True] * 3,
            [True] * 3,
            [False] * 3,
            [False] * 3,
        ]
        assert out.compressed().tolist() == [6, 7, 8, 9, 10, 11]
        with pytest.raises(CompileError, match="Cannot filter 'X' with a ragged"):
            engine.select_data(select(where={"field": "awk:a", "value": 5, "operator": "eq"}))

    def test_the_filter_is_rejected_when_it_produces_values_not_a_mask(self, adata):
        """``mean`` reduces to a value, and a value selects nothing."""
        agg_clause = Agg(column=col("score"), operator=AggregateOperator.MEAN)
        with pytest.raises(CompileError, match="not a boolean mask"):
            AnnDataEngine(adata).compile(Select(column=(col("score"),), where=agg_clause))

    def test_the_select_is_refused_when_it_groups_even_with_nothing_projected(self, adata):
        """A ``groupby`` is refused even when nothing is projected."""
        with pytest.raises(NotImplementedError, match="groupby"):
            AnnDataEngine(adata).select_data(Select(groupby=(col("group"),)))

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
        """A multi-column projection yields one frame of named columns keyed by source row."""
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

    def test_the_axis_index_holds_the_kept_names_when_projected_beside_a_column(self, adata):
        """An axis index read by name sits in the frame at the kept rows, keyed by source row."""
        adata.obs.index.name = "obs_id"
        plan = select(column=["obs_id", "score"], where=where("score", 3, ">="))
        out = AnnDataEngine(adata).select_data(plan)
        assert out["obs_id"].tolist() == ["obs3", "obs4"]
        assert out["score"].tolist() == [3, 4]
        np.testing.assert_array_equal(out.index, [2, 3])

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
        out = AnnDataEngine(adata).execute(select(column=[left, right]))
        assert list(out.columns) == ["mean_score", "any_score"]
        assert len(out) == 1
        assert out["mean_score"].iloc[0] == 2.5

    def test_a_spanning_mask_masks_a_layer_projection_and_refuses_a_flat_one(self, adata):
        """A whole-layer predicate masks a layer in shape; a flat column has no row shape for it."""
        spanning = {"layer_name": "X", "operator": "gt", "value": 5}
        plan = select(column={"layer_name": "normalized"}, where=spanning)
        out = AnnDataEngine(adata).execute(plan)
        assert np.ma.isMaskedArray(out)
        assert out.shape == (4, 3)
        mask = [[True] * 3, [True] * 3, [False] * 3, [False] * 3]
        assert np.asarray(out.mask).tolist() == mask
        assert out.compressed().tolist() == [106, 107, 108, 109, 110, 111]
        with pytest.raises(CompileError, match="'score' with a mask that spans"):
            AnnDataEngine(adata).compile(select(column="score", where=spanning))

    @pytest.mark.parametrize(
        ("predicate", "expected"),
        [
            pytest.param(
                {"field": "awk:a", "value": 5, "operator": "eq"},
                [[None], [None, None], [False, True, None], []],
                id="ragged",
            ),
            pytest.param(
                {"layer_name": "X", "operator": "gt", "value": 5},
                [[False] * 3, [False] * 3, [True] * 3, [True] * 3],
                id="spanning",
            ),
        ],
    )
    def test_the_mask_form_keeps_the_filters_shape_when_a_flat_column_is_projected(
        self, adata_awkward, predicate, expected
    ):
        """``select_masks`` returns a ragged or 2-D mask beside a projection it never applies."""
        mask = AnnDataEngine(adata_awkward).select_masks(
            select(column="score", where=predicate)
        )
        assert ak.to_list(mask) == expected


NARROWED = ["score", "cell_id", "regions", "sampleid"]
"""The obs columns left by projecting ``score``: it and the region, instance, and sample keys."""


class TestTableSelection:
    """``select_table`` copies the table subset by the filter and narrowed by projection."""

    @pytest.mark.parametrize(
        ("axis", "predicate", "obs_names", "var_names"),
        [
            pytest.param(
                "obs", {"group": "A"}, ["obs1", "obs3"], ["var1", "var2", "var3"], id="obs"
            ),
            pytest.param(
                "var",
                {"feature_type": "protein"},
                ["obs1", "obs2", "obs3", "obs4"],
                ["var2"],
                id="var",
            ),
        ],
    )
    def test_the_rows_the_filter_keeps_are_kept_on_the_engine_axis_only(
        self, adata, axis, predicate, obs_names, var_names
    ):
        """The filter subsets its axis; the other axis and every obs column are kept."""
        out = AnnDataEngine(adata, axis=axis).select_table(select(where=predicate))
        assert list(out.obs_names) == obs_names
        assert list(out.var_names) == var_names
        assert list(out.obs.columns) == list(adata.obs.columns)

    @pytest.mark.parametrize(
        ("column", "var_names", "obs_columns"),
        [
            pytest.param(["var3", "var1"], ["var1", "var3"], None, id="var-features"),
            pytest.param(["score"], ["var1", "var2", "var3"], NARROWED, id="obs-columns"),
            pytest.param(["var2", "score"], ["var2"], NARROWED, id="both"),
            pytest.param([agg("var2", "mean")], ["var2"], None, id="aggregated-var"),
            pytest.param(
                [agg("score", "mean")], ["var1", "var2", "var3"], NARROWED, id="aggregated-obs"
            ),
            pytest.param(
                [col("score").alias("s")], ["var1", "var2", "var3"], NARROWED, id="aliased"
            ),
            pytest.param(["obs_id"], ["var1", "var2", "var3"], None, id="index-by-name"),
        ],
    )
    def test_each_axis_narrows_to_its_projected_fields_and_keeps_the_keys_and_uns(
        self, adata, column, var_names, obs_columns
    ):
        """Projected var features narrow ``var``; projected obs columns narrow ``obs``.

        A projection narrows by the field it reads through an aggregation or an alias, and
        a read of the axis index by name narrows nothing. An axis with nothing projected on
        it is kept whole, the region, instance, and sampleid key columns and ``uns`` are
        always kept, and the projection never reorders what it keeps.
        """
        adata.obs.index.name = "obs_id"
        out = AnnDataEngine(adata).select_table(select(column=column))
        expected_obs = list(adata.obs.columns) if obs_columns is None else obs_columns
        assert list(out.obs_names) == ["obs1", "obs2", "obs3", "obs4"]
        assert list(out.var_names) == var_names
        assert list(out.obs.columns) == expected_obs
        assert out.uns["spatialdata_attrs"] == adata.uns["spatialdata_attrs"]
        assert out.uns["sidus_attrs"] == adata.uns["sidus_attrs"]

    def test_the_whole_table_is_copied_when_nothing_is_filtered_or_projected(self, adata):
        """No filter and no projection return an independent copy of the whole table."""
        out = AnnDataEngine(adata).select_table(Select())
        out.obs["score"] = 0
        assert out.shape == adata.shape
        assert not out.is_view
        np.testing.assert_array_equal(out.X, adata.X)
        assert adata.obs["score"].tolist() == [1, 2, 3, 4]

    def test_every_row_is_kept_and_the_matrices_masked_when_the_filter_spans_both_axes(
        self, adata
    ):
        """The copy's matrix and every layer carry the mask, which survives ``.copy()``.

        ``X > 5`` hides the first two rows; a sparse layer is masked dense; a projected
        ``var2`` narrows the mask with the variables.
        """
        adata.layers["normalized"] = csr_matrix(adata.layers["normalized"])
        predicate = {"layer_name": "X", "operator": "gt", "value": 5}
        engine = AnnDataEngine(adata)
        out = engine.select_table(select(where=predicate)).copy()
        hidden = [[True] * 3, [True] * 3, [False] * 3, [False] * 3]
        assert out.shape == adata.shape
        assert np.ma.isMaskedArray(out.X)
        assert np.asarray(out.X.mask).tolist() == hidden
        assert out.X.compressed().tolist() == [6, 7, 8, 9, 10, 11]
        assert np.asarray(out.layers["normalized"].mask).tolist() == hidden
        assert out.layers["normalized"].compressed().tolist() == list(range(106, 112))
        assert not np.ma.isMaskedArray(adata.X)
        # narrowed with the variables
        out = engine.select_table(select(column="var2", where=predicate))
        assert np.asarray(out.X.mask).tolist() == [[True], [True], [False], [False]]

    @pytest.mark.parametrize(
        "predicate",
        [
            pytest.param(where("awk:a", 5, "eq"), id="ragged"),
            pytest.param(
                and_(where("score", 2, "gt"), where("awk:a", 5, "eq")), id="flat-and-ragged"
            ),
        ],
    )
    def test_every_row_is_kept_and_only_kept_elements_stay_when_the_filter_is_ragged(
        self, adata_awkward, predicate
    ):
        """The ragged store keeps the elements the filter keeps; missing ones are dropped.

        Only row 2's second element holds ``a == 5``; every other element compares
        ``False`` or is missing. A flat operand ahead of the ragged one filters the same
        store.
        """
        before = ak.to_list(adata_awkward.obsm["awk"])
        out = AnnDataEngine(adata_awkward).select_table(select(where=predicate))
        assert list(out.obs_names) == list(adata_awkward.obs_names)
        assert ak.to_list(out.obsm["awk"]) == [[], [], [before[2][1]], []]
        assert ak.to_list(out.obsm["full"]) == ak.to_list(adata_awkward.obsm["full"])
        np.testing.assert_array_equal(out.X, adata_awkward.X)
        assert ak.to_list(adata_awkward.obsm["awk"]) == before


WIDE_HIDDEN = [[True, True], [True, False], [False, False], [False, False]]
"""The elements of ``X_pca = arange(8).reshape(4, 2)`` that ``X_pca > 2`` fails."""


class TestWideFilter:
    """A mask read from a dense multi-column ``obsm`` store selects within that store."""

    @pytest.fixture
    def wide(self, adata: ad.AnnData) -> ad.AnnData:
        """``adata`` with dense ``obsm`` stores ``X_pca`` (``arange(8)``) and ``X_umap``.

        Both are ``(4, 2)``; ``X_umap`` holds ``arange(100, 108)``.
        """
        adata.obsm["X_pca"] = np.arange(8).reshape(4, 2)
        adata.obsm["X_umap"] = np.arange(100, 108).reshape(4, 2)
        return adata

    def test_the_store_is_masked_in_shape_when_the_plan_projects_it(self, wide):
        """The data form masks the failing elements; the mask form returns the 2-D mask."""
        plan = select(column="X_pca", where=where("X_pca", 2, ">"))
        engine = AnnDataEngine(wide)
        out = engine.select_data(plan)
        assert np.ma.isMaskedArray(out)
        assert np.asarray(out.mask).tolist() == WIDE_HIDDEN
        assert out.compressed().tolist() == [3, 4, 5, 6, 7]
        assert (~engine.select_masks(plan)).tolist() == WIDE_HIDDEN
        assert not np.ma.isMaskedArray(wide.obsm["X_pca"])

    @pytest.mark.parametrize(
        ("column", "name"),
        [
            pytest.param(None, "'X'", id="nothing-projected"),
            pytest.param("score", "'score'", id="flat-column"),
            pytest.param("X_umap", "'X_umap'", id="another-store"),
        ],
    )
    def test_the_data_form_refuses_any_target_but_the_store_and_the_mask_form_returns_it(
        self, wide, column, name
    ):
        """Only a projection of ``X_pca`` has a shape for its mask; the mask stands alone."""
        plan = select(column=column, where=where("X_pca", 2, ">"))
        engine = AnnDataEngine(wide)
        with pytest.raises(
            CompileError,
            match=rf"Cannot filter {name} with a mask read from the multi-column store "
            r"A\.obsm\['X_pca'\]",
        ):
            engine.select_data(plan)
        assert (~engine.select_masks(plan)).tolist() == WIDE_HIDDEN

    def test_every_row_is_kept_and_the_store_masked_when_the_table_form_projects_it(
        self, wide
    ):
        """The copy's ``X_pca`` carries the mask through ``.copy()``; nothing else changes."""
        plan = select(column="X_pca", where=where("X_pca", 2, ">"))
        out = AnnDataEngine(wide).select_table(plan).copy()
        assert list(out.obs_names) == list(wide.obs_names)
        assert np.ma.isMaskedArray(out.obsm["X_pca"])
        assert np.asarray(out.obsm["X_pca"].mask).tolist() == WIDE_HIDDEN
        assert out.obsm["X_pca"].compressed().tolist() == [3, 4, 5, 6, 7]
        assert not np.ma.isMaskedArray(out.obsm["X_umap"])
        assert not np.ma.isMaskedArray(out.X)
        assert not np.ma.isMaskedArray(wide.obsm["X_pca"])

    @pytest.mark.parametrize(
        "column",
        [
            pytest.param(None, id="nothing-projected"),
            pytest.param("score", id="flat-column"),
            pytest.param("X_umap", id="another-store"),
        ],
    )
    def test_the_table_form_is_refused_when_the_plan_does_not_project_the_store(
        self, wide, column
    ):
        """Without ``X_pca`` projected, neither the rows nor a matrix fit its mask."""
        plan = select(column=column, where=where("X_pca", 2, ">"))
        with pytest.raises(
            QueryMaskShapeError,
            match=r"read from the multi-column store A\.obsm\['X_pca'\], which holds "
            r"several booleans per row",
        ):
            AnnDataEngine(wide).select_table(plan)


class TestCompileOnceExecuteMany:
    """The artifact is reusable, which is the point of compiling."""

    def test_the_artifact_runs_on_any_table_when_the_schema_is_shared(
        self, adata, adata_awkward
    ):
        """A plan compiled against a schema executes on any table sharing it."""
        compiled = AnnDataEngine(adata).compile(where(field="group", value=["A"]))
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


class TestSampleRestriction:
    """``on_sampleid`` restricts a plan to the sample when the table carries it."""

    @pytest.mark.parametrize("axis", ["obs", "var"])
    def test_the_plan_is_restricted_to_the_sample_when_the_table_carries_it(self, adata, axis):
        """The sample filter is anded onto the plan's own, or is the whole filter, on each axis."""
        engine = AnnDataEngine(adata, axis=axis)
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

    @pytest.fixture
    def regions(self, adata) -> ad.AnnData:
        """The ``adata`` table over two regions: rows 1-2 ``test_shapes``, 3-4 ``other_shapes``."""
        adata.obs["regions"] = pd.Categorical(["test_shapes"] * 2 + ["other_shapes"] * 2)
        adata.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
        return adata

    def test_the_plan_is_restricted_to_the_region_when_the_table_declares_it(self, regions):
        """The region filter is anded onto the plan's own, so both narrow the rows."""
        engine = AnnDataEngine(regions)
        select_clause = select(column="score", where=where("score", 1, ">"))
        plan = engine.on_region(select_clause, "test_shapes")
        assert engine.select_data(plan).tolist() == [2]

    @pytest.mark.parametrize(
        ("drop", "region", "plan_where"),
        [
            pytest.param(["spatialdata_attrs"], "test_shapes", None, id="no-region-key"),
            pytest.param([], "absent_shapes", None, id="region-not-declared"),
            pytest.param([], "test_shapes", {"regions": "other_shapes"}, id="region-filtered"),
        ],
    )
    def test_the_plan_is_returned_unchanged_when_the_restriction_stands_down(
        self, regions, drop, region, plan_where
    ):
        """No region key, an undeclared region, or a user's region filter leaves the plan be."""
        for key in drop:
            del regions.uns[key]
        plan = select(column="score", where=plan_where)
        assert AnnDataEngine(regions).on_region(plan, region) == plan


class TestRelationRestriction:
    """A conjunct on the opposite axis's metadata restricts the relation every form reads."""

    @pytest.fixture
    def two_samples(self, adata) -> ad.AnnData:
        """The ``adata`` table with rows 1-2 sample ``test`` on ``test_shapes``, 3-4 ``other``."""
        adata.obs["sampleid"] = pd.Categorical(["test"] * 2 + ["other"] * 2)
        adata.obs["regions"] = pd.Categorical(["test_shapes"] * 2 + ["other_shapes"] * 2)
        adata.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
        return adata

    @pytest.mark.parametrize(
        ("restriction", "value", "matrix", "samples"),
        [
            ("on_sampleid", "test", [[0, 2], [3, 5]], ["test"]),
            ("on_sampleid", "absent", [[0, 2], [3, 5], [6, 8], [9, 11]], ["other", "test"]),
            ("on_region", "test_shapes", [[0, 2], [3, 5]], ["test"]),
            ("on_region", "absent", [[0, 2], [3, 5], [6, 8], [9, 11]], ["other", "test"]),
        ],
        ids=["sample", "sample-not-carried", "region", "region-not-declared"],
    )
    def test_every_form_reads_the_kept_rows_when_a_var_axis_plan_is_restricted(
        self, two_samples, restriction, value, matrix, samples
    ):
        """The matrix and copy hold the kept rows and the mask stays ``var``-length."""
        engine = AnnDataEngine(two_samples, axis="var")
        plan = getattr(engine, restriction)(select(where=where("feature_type", "rna")), value)
        table = engine.select_table(plan)

        np.testing.assert_array_equal(engine.select_data(plan), matrix)
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, True])
        np.testing.assert_array_equal(table.X, matrix)
        assert list(table.obs["sampleid"].cat.categories) == samples

    def test_a_var_metadata_conjunct_cuts_the_matrix_columns_when_the_plan_is_on_obs(
        self, adata
    ):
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
        "name",
        [
            "execute",
            "select_data",
            "select_masks",
            "select_table",
            "on_sampleid",
            "on_region",
            "compile",
        ],
    )
    def test_every_entry_point_refuses_the_plan_when_it_carries_a_join(self, adata, name):
        """Joins are resolved above the engines; whether the join is bound is immaterial."""
        right = Column(field="cell_id", table_name="t")
        plan = Select(join=Join(left=Column(field="cell_id"), right=right))
        with pytest.raises(NotImplementedError, match="relational join"):
            getattr(AnnDataEngine(adata), name)(plan)
