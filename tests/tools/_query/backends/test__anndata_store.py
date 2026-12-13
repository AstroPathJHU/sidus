"""Behavior tests for the AnnData store: where a column resolves and what a read returns."""

import anndata as ad
import awkward as ak
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, issparse

from sidus.logging.exceptions import CompileLookUpError, InvalidDtypeError, QueryMaskShapeError
from sidus.testing import computed_values, refuse_compute
from sidus.tools._query import col, select, where
from sidus.tools._query._expr import Select
from sidus.tools._query._types import ReadShape
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._anndata_store import get_query_keys


class TestGetQueryKeys:
    """Resolving a column to the AnnData location holding its field."""

    def test_column_resolves_to_none_when_it_addresses_another_table(self, adata):
        """A failed gate means the column addresses elsewhere, not an error."""
        column = col("score", table_name="other")
        assert get_query_keys(column, adata, element_id="this") is None


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them, or fail naming why not."""

    def test_read_shares_buffer_and_keeps_container_when_unlabeled(self, adata):
        """A layer or metadata read is the table's own buffer; a categorical stays one."""
        engine = AnnDataEngine(adata)
        feature = engine.execute(col("ENSG1", var_column="gene_id", layer_name="normalized"))
        score = engine.execute(col("score"))
        group = engine.execute(col("group"))
        #
        np.testing.assert_array_equal(feature, [100, 103, 106, 109])
        assert np.shares_memory(feature, adata.layers["normalized"])
        assert np.shares_memory(np.asarray(score), adata.obs["score"].to_numpy())
        assert isinstance(group, pd.Categorical)
        np.testing.assert_array_equal(np.asarray(group), ["A", "B", "A", "C"])

    @pytest.mark.parametrize(
        ("field", "fields", "axis", "error", "match"),
        [
            ("feature_type", {}, "obs", CompileLookUpError, "not be found"),
            ("BOGUS", {"var_column": "gene_id"}, "obs", CompileLookUpError, "not be found"),
            ("A", {"obs_column": "group"}, "var", CompileLookUpError, "duplicate values"),
            ("var2", {}, "var", CompileLookUpError, "is an index for"),
            ("group", {"dtype": "protein"}, "obs", InvalidDtypeError, "dtype was not valid"),
            ("obsp_matrix", {"table_key": "obsp"}, "obs", NotImplementedError, "supported"),
            ("varp_matrix", {"table_key": "varp"}, "obs", NotImplementedError, "supported"),
        ],
        ids=[
            "cross-axis-metadata-named-as-such",
            "genuinely-missing-field",
            "non-unique-id-column",
            "axis-name-not-a-column-on-its-own-axis",
            "another-datatype",
            "obs-pairwise-matrix",
            "var-pairwise-matrix",
        ],
    )
    def test_column_is_refused_when_unresolved(self, adata, field, fields, axis, error, match):
        """A cross-axis, missing, or repeated name, another dtype, or pairwise store raises."""
        with pytest.raises(error, match=match):
            AnnDataEngine(adata, axis=axis).compile(col(field, **fields))

    def test_index_is_read_as_named_series_when_no_column_shares_its_name(self, adata):
        """A field naming an axis index reads it as a Series; a column of that name wins."""
        adata.obs.index.name, adata.var.index.name = "obs_id", "var_id"
        obs_index = AnnDataEngine(adata).execute(col("obs_id"))
        var_index = AnnDataEngine(adata, axis="var").execute(col("var_id"))
        adata.obs.index.name = "group"
        column = AnnDataEngine(adata).execute(col("group"))
        #
        assert isinstance(obs_index, pd.Series)
        assert (obs_index.name, obs_index.tolist()) == ("obs_id", list(adata.obs_names))
        assert isinstance(var_index, pd.Series)
        assert (var_index.name, var_index.tolist()) == ("var_id", list(adata.var_names))
        assert isinstance(column, pd.Categorical)
        np.testing.assert_array_equal(np.asarray(column), ["A", "B", "A", "C"])

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            ("var2", ReadShape.FLAT),
            (None, ReadShape.SPANNING),
            ("X_pca", ReadShape.WIDE),
            ("awk:a", ReadShape.RAGGED),
        ],
        ids=["pinned-feature", "primary-matrix", "wide-store", "ragged-field"],
    )
    def test_artifact_carries_store_shape_when_compiled(self, wide, field, expected):
        """A pinned feature is flat; a matrix spans; a store is wide or ragged."""
        assert AnnDataEngine(wide).compile(col(field)).shape is expected

    @pytest.mark.parametrize("instance_key", [None, "cell_id"], ids=["unasserted", "copied"])
    def test_artifact_copies_asserted_grain_when_compiled(self, adata, instance_key):
        """The column's own assertion is copied, never the grain the table declares."""
        compiled = AnnDataEngine(adata).compile(col("score", instance_key=instance_key))
        assert compiled.instance_key == instance_key


class TestLayerStorageTypes:
    """A read has the same shape and content whatever container the layer is stored in."""

    def test_sparse_layer_reads_dense_and_store_untouched_when_read_whole(self, adata):
        """A sparse layer reads dense and leaves its stored zeros in place."""
        rows, cols = adata.X.shape
        indices, indptr = np.tile(np.arange(cols), rows), np.arange(0, rows * cols + 1, cols)
        adata.layers["store"] = csr_matrix((adata.X.ravel(), indices, indptr), (rows, cols))
        out = AnnDataEngine(adata).execute(col(layer_name="store"))
        #
        assert not issparse(out), f"{type(out).__name__} came back sparse"
        np.testing.assert_array_equal(out, np.arange(12).reshape(4, 3))
        assert adata.layers["store"].nnz == 12

    def test_masked_entry_stays_masked_when_masked_layer_is_read(self, adata):
        """A masked layer reads as a masked array keeping its mask and its values."""
        mask = np.zeros((4, 3), dtype=bool)
        mask[1, 1] = True
        adata.layers["store"] = np.ma.masked_array(adata.X.copy(), mask=mask)
        out = AnnDataEngine(adata).execute(col(layer_name="store"))
        #
        assert np.ma.isMaskedArray(out)
        np.testing.assert_array_equal(np.ma.getmaskarray(out), mask)
        np.testing.assert_array_equal(np.ma.getdata(out), np.arange(12).reshape(4, 3))

    def test_read_keeps_both_axes_when_table_is_degenerate(self, degenerate_adata):
        """A whole-layer read keeps both axes even when one is length one."""
        out = AnnDataEngine(degenerate_adata).execute(col())
        assert np.shape(out) == degenerate_adata.X.shape
        np.testing.assert_array_equal(np.asarray(out), degenerate_adata.to_df().to_numpy())
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    @pytest.mark.parametrize("container", [np.asarray, csr_matrix], ids=["h5py", "csr"])
    def test_read_is_flat_and_holds_kept_rows_when_backed(self, adata, tmp_path, container):
        """A backed read is flat and dense, and a flat filter reads only the rows it keeps."""
        adata.X = container(np.asarray(adata.X, dtype=float))
        adata.write_h5ad(tmp_path / "backed.h5ad")
        backed = ad.read_h5ad(tmp_path / "backed.h5ad", backed="r")
        assert not isinstance(backed.X, np.ndarray), "the table is not actually backed"
        engine = AnnDataEngine(backed)
        out = engine.execute(col("var2"))
        matrix = engine.select_data(select(where={"group": "A"}))
        feature = engine.select_data(select(column="var2", where={"group": "A"}))
        empty = engine.select_data(select(column="var2", where={"group": "Z"}))
        #
        assert np.ndim(out) == 1
        np.testing.assert_array_equal(np.asarray(out), [1, 4, 7, 10])
        assert not issparse(out), f"{type(out).__name__} came back sparse"
        np.testing.assert_array_equal(np.asarray(matrix), [[0, 1, 2], [6, 7, 8]])
        assert not issparse(matrix), f"{type(matrix).__name__} came back sparse"
        np.testing.assert_array_equal(np.asarray(feature), [1, 7])
        assert np.shape(empty) == (0,)

    def test_layer_stays_lazy_and_holds_kept_rows_when_dask_is_filtered(self, adata):
        """A dask layer projected under a flat filter is a lazy array of the kept rows."""
        adata.layers["store"] = da.from_array(adata.X.copy(), chunks=(2, 3))
        plan = select(column={"layer_name": "store"}, where={"group": "A"})
        with dask.config.set(scheduler=refuse_compute):
            out = AnnDataEngine(adata).select_data(plan)
        assert isinstance(out, da.Array)
        np.testing.assert_array_equal(computed_values(out), [[0, 1, 2], [6, 7, 8]])


class TestTableSelection:
    """``select_table`` copies the table subset by the filter and narrowed by projection."""

    def test_flat_filter_keeps_rows_on_obs_axis_only_when_obs_engine(self, adata):
        """An obs filter subsets obs; var and every obs column are kept."""
        out = AnnDataEngine(adata).select_table(select(where={"group": "A"}))
        assert list(out.obs_names) == ["obs1", "obs3"]
        assert list(out.var_names) == list(adata.var_names)
        assert list(out.obs.columns) == list(adata.obs.columns)

    def test_other_axis_store_stays_whole_when_var_filter_cuts_matrix(self, both_axes):
        """A var filter cuts the matrix; obs and a projected ``obsm`` store stay whole."""
        plan = select(column="X_pca", where=where("gene_id", "ENSG1"))
        out = AnnDataEngine(both_axes, axis="var").select_table(plan)
        assert list(out.var_names) == ["var1"]
        assert list(out.obs_names) == list(both_axes.obs_names)
        assert list(out.obs.columns) == list(both_axes.obs.columns)
        np.testing.assert_array_equal(out.X, [[0], [3], [6], [9]])
        np.testing.assert_array_equal(out.obsm["X_pca"], np.arange(8).reshape(4, 2))

    def test_var_narrows_to_projected_features_when_obs_is_unprojected(self, adata):
        """Features narrow var in order, reduced or not; an obs index read narrows nothing."""
        adata.obs.index.name = "obs_id"
        plan = select(column=["var3", {"field": "var1", "agg": "mean"}, "obs_id"])
        out = AnnDataEngine(adata).select_table(plan)
        assert list(out.var_names) == ["var1", "var3"]
        assert list(out.obs_names) == list(adata.obs_names)
        assert list(out.obs.columns) == list(adata.obs.columns)
        assert out.uns["spatialdata_attrs"] == adata.uns["spatialdata_attrs"]
        assert out.uns["sidus_attrs"] == adata.uns["sidus_attrs"]

    def test_obs_narrows_to_projected_columns_and_keys_when_var_is_unprojected(self, adata):
        """Obs columns narrow obs in order, aliased or not, keeping the key columns and uns."""
        plan = select(column=[col("frac").alias("f"), "score"])
        out = AnnDataEngine(adata).select_table(plan)
        assert list(out.var_names) == list(adata.var_names)
        assert list(out.obs.columns) == ["score", "frac", "cell_id", "regions", "sampleid"]
        assert out.uns["spatialdata_attrs"] == adata.uns["spatialdata_attrs"]
        assert out.uns["sidus_attrs"] == adata.uns["sidus_attrs"]

    def test_whole_table_is_copied_when_nothing_is_filtered_or_projected(self, adata):
        """No filter and no projection return an independent copy of the whole table."""
        out = AnnDataEngine(adata).select_table(Select())
        out.obs["score"] = 0
        assert out.shape == adata.shape
        assert not out.is_view
        np.testing.assert_array_equal(out.X, adata.X)
        assert adata.obs["score"].tolist() == [1, 2, 3, 4]

    def test_matrices_are_masked_when_filter_spans_both_axes(self, adata):
        """``X`` and every layer, sparse ones densified, carry the mask through ``.copy()``."""
        adata.layers["normalized"] = csr_matrix(adata.layers["normalized"])
        predicate = {"layer_name": "X", "operator": "gt", "value": 5}
        engine = AnnDataEngine(adata)
        out = engine.select_table(select(where=predicate)).copy()
        narrowed = engine.select_table(select(column="var2", where=predicate))
        hidden = [[True] * 3, [True] * 3, [False] * 3, [False] * 3]
        #
        assert out.shape == adata.shape
        assert np.ma.isMaskedArray(out.X)
        assert np.asarray(out.X.mask).tolist() == hidden
        assert out.X.compressed().tolist() == [6, 7, 8, 9, 10, 11]
        assert np.asarray(out.layers["normalized"].mask).tolist() == hidden
        assert out.layers["normalized"].compressed().tolist() == list(range(106, 112))
        assert not np.ma.isMaskedArray(adata.X)
        assert np.asarray(narrowed.X.mask).tolist() == [[True], [True], [False], [False]]

    def test_only_kept_elements_stay_when_filter_is_ragged(self, adata_awkward):
        """Every row stays; the ragged store keeps only the one element holding ``a == 5``."""
        before = ak.to_list(adata_awkward.obsm["awk"])
        plan = select(where=where("awk:a", 5, "eq"))
        out = AnnDataEngine(adata_awkward).select_table(plan)
        kept = {"a": 5, "b": None, "c": None, "x": None, "y": None, "z": None}
        assert list(out.obs_names) == ["obs1", "obs2", "obs3", "obs4"]
        assert ak.to_list(out.obsm["awk"]) == [[], [], [kept], []]
        assert ak.to_list(out.obsm["full"]) == ak.to_list(adata_awkward.obsm["full"])
        np.testing.assert_array_equal(out.X, adata_awkward.X)
        assert ak.to_list(adata_awkward.obsm["awk"]) == before

    def test_store_is_masked_when_wide_filter_projects_it(self, wide):
        """The copy's ``X_pca`` carries the mask through ``.copy()``; nothing else changes."""
        plan = select(column="X_pca", where=where("X_pca", 2, ">"))
        out = AnnDataEngine(wide).select_table(plan).copy()
        hidden = [[True, True], [True, False], [False, False], [False, False]]
        assert list(out.obs_names) == list(wide.obs_names)
        assert np.ma.isMaskedArray(out.obsm["X_pca"])
        assert np.asarray(out.obsm["X_pca"].mask).tolist() == hidden
        assert out.obsm["X_pca"].compressed().tolist() == [3, 4, 5, 6, 7]
        assert not np.ma.isMaskedArray(out.obsm["X_umap"])
        assert not np.ma.isMaskedArray(out.X)
        assert not np.ma.isMaskedArray(wide.obsm["X_pca"])

    @pytest.mark.parametrize("column", [None, "X_umap"], ids=["nothing", "another-store"])
    def test_copy_is_refused_when_wide_filter_has_no_projection_of_store(self, wide, column):
        """Without ``X_pca`` projected, neither the rows nor a matrix fit its mask."""
        plan = select(column=column, where=where("X_pca", 2, ">"))
        with pytest.raises(QueryMaskShapeError, match="several booleans per row"):
            AnnDataEngine(wide).select_table(plan)
