"""Behavior tests for the AnnData store: where a column resolves and what a read returns."""

import anndata as ad
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, issparse

from sidus.logging.exceptions import CompileLookUpError
from sidus.testing import refuse_compute
from sidus.tools._query import col, select, where
from sidus.tools._query._types import ReadShape
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._anndata_store import get_query_keys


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
        assert get_query_keys(column, adata, element_id=element_id) is None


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

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            pytest.param("score", ReadShape.FLAT, id="frame-column"),
            pytest.param("var2", ReadShape.FLAT, id="pinned-feature"),
            pytest.param(None, ReadShape.SPANNING, id="primary-matrix"),
            pytest.param("X_pca", ReadShape.WIDE, id="wide-store"),
            pytest.param("awk:a", ReadShape.RAGGED, id="ragged-field"),
        ],
    )
    def test_the_artifact_carries_the_shape_of_the_store_it_reads_when_compiled(
        self, wide, field, expected
    ):
        """A frame column or pinned feature is flat; a matrix spans; a store is wide or ragged."""
        assert AnnDataEngine(wide).compile(col(field)).shape is expected
