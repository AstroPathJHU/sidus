"""Behavior tests for the AnnData store: where a column resolves and what a read returns."""

import anndata as ad
import awkward as ak
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_array, csr_matrix, issparse

from sidus.logging.exceptions import CompileLookUpError, InvalidDtypeError, QueryMaskShapeError
from sidus.testing import refuse_compute
from sidus.tools._query import agg, col, select, where
from sidus.tools._query._expr import Select
from sidus.tools._query._types import ReadShape
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._anndata_store import (
    fill_mask,
    fill_missing,
    get_query_keys,
    is_missing,
)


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


class TestMissingValues:
    """A dense read marks a missing entry with a mask, a ragged read with ``None``."""

    def test_a_stored_nan_is_reported_missing_and_kept_when_missing_entries_are_filled(self):
        """``is_missing`` reports a stored ``NaN``; ``fill_missing`` fills only the others."""
        dense = np.ma.masked_array([1.0, 2.0, np.nan], mask=[False, True, False])
        np.testing.assert_array_equal(is_missing(dense), [False, True, True])
        np.testing.assert_array_equal(fill_missing(dense, 0.0), [1.0, 0.0, np.nan])
        #
        ragged = ak.Array([[1.0, None, np.nan], []])
        assert ak.to_list(is_missing(ragged)) == [[False, True, True], []]
        filled = fill_missing(ragged, 0.0)
        assert ak.to_list(ak.num(filled)) == [3, 0]
        np.testing.assert_array_equal(ak.to_numpy(ak.flatten(filled)), [1.0, 0.0, np.nan])

    def test_each_missing_entry_selects_nothing_when_a_mask_is_filled(self):
        """A masked entry or ``None`` element fills ``False``; a dense mask comes back plain."""
        plain = fill_mask(np.array([True, False]))
        masked = fill_mask(np.ma.masked_array([True, True], mask=[False, True]))
        ragged = fill_mask(ak.Array([[True, None], [None]]))
        assert (type(plain), type(masked)) == (np.ndarray, np.ndarray)
        assert masked.dtype == bool
        np.testing.assert_array_equal(plain, [True, False])
        np.testing.assert_array_equal(masked, [True, False])
        assert ak.to_list(ragged) == [[True, False], [False]]


class TestColumnSelection:
    """Columns resolve to the AnnData location holding them, or fail naming why not."""

    @pytest.mark.parametrize(
        ("field", "field_kwargs", "axis", "expected"),
        [
            ("ENSG1", {"var_column": "gene_id"}, "obs", [100, 103, 106, 109]),
            ("Y", {"id_column": "shared", "table_key": "obs"}, "var", [103, 104, 105]),
            ("group", {}, "obs", ["A", "B", "A", "C"]),
            ("feature_type", {}, "var", ["rna", "protein", "rna"]),
            (None, {"obs_column": "group"}, "obs", ["A", "B", "A", "C"]),
            (None, {"var_column": "gene_id"}, "var", ["ENSG1", "AB1", "ENSG2"]),
        ],
        ids=[
            "var-identified-on-obs",
            "obs-identified-on-var",
            "own-axis-obs",
            "own-axis-var",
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
        with pytest.raises(InvalidDtypeError, match="dtype was not valid for"):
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

    @pytest.mark.parametrize(
        "instance_key",
        [pytest.param(None, id="unasserted-stays-none"), pytest.param("cell_id", id="copied")],
    )
    def test_the_artifact_copies_the_asserted_grain_when_a_column_compiles(
        self, adata, instance_key
    ):
        """The column's own assertion is copied, never the grain the table declares."""
        compiled = AnnDataEngine(adata).compile(col("score", instance_key=instance_key))
        assert compiled.instance_key == instance_key


class TestLayerStorageTypes:
    """A read has the same shape and content whatever container the layer is stored in."""

    @pytest.fixture(
        params=[
            pytest.param(np.ndarray, id="ndarray"),
            pytest.param(csr_matrix, id="csr-matrix"),
            pytest.param(csc_array, id="csc-array"),
            pytest.param(da.Array, id="dask"),
        ],
    )
    def stored(self, request: pytest.FixtureRequest, adata: ad.AnnData) -> ad.AnnData:
        """``adata`` carrying ``X``'s values in the container type ``request.param`` names.

        The CSR matrix stores every entry explicitly, zeros included, and the CSC array
        stands for the sparse-array family; the dask array is chunked ``(2, 3)``.
        """
        if issubclass(request.param, np.ndarray):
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
        before_nnz = getattr(stored.layers["store"], "nnz", None)
        out = AnnDataEngine(stored).execute(col(layer_name="store"))
        assert np.shape(out) == (4, 3)
        np.testing.assert_array_equal(np.asarray(out), np.arange(12).reshape(4, 3))
        assert not issparse(out), f"{type(out).__name__} came back sparse"
        # stored zeros are read, not restructured away
        assert getattr(stored.layers["store"], "nnz", None) == before_nnz

    def test_a_masked_entry_stays_masked_when_a_masked_layer_is_read(self, adata):
        """A masked layer reads as a masked array keeping its mask and its values."""
        mask = np.zeros((4, 3), dtype=bool)
        mask[1, 1] = True
        adata.layers["store"] = np.ma.masked_array(adata.X.copy(), mask=mask)
        out = AnnDataEngine(adata).execute(col(layer_name="store"))
        assert np.ma.isMaskedArray(out)
        assert np.ma.getmaskarray(out).tolist() == [
            [False] * 3,
            [False, True, False],
            [False] * 3,
            [False] * 3,
        ]
        np.testing.assert_array_equal(np.ma.getdata(out), np.arange(12).reshape(4, 3))

    def test_the_read_keeps_both_axes_when_the_table_is_degenerate(self, degenerate_adata):
        """A whole-layer read keeps both axes even when one is length one."""
        out = AnnDataEngine(degenerate_adata).execute(col())
        assert np.shape(out) == degenerate_adata.X.shape
        np.testing.assert_array_equal(np.asarray(out), degenerate_adata.to_df().to_numpy())
        assert not issparse(out), f"{type(out).__name__} came back sparse"

    @pytest.mark.parametrize(
        "container",
        [
            pytest.param(np.asarray, id="h5py-dataset"),
            pytest.param(csr_matrix, id="csr-dataset"),
        ],
    )
    def test_the_read_is_flat_for_a_feature_and_holds_the_kept_rows_when_backed(
        self, adata, tmp_path, container
    ):
        """A backed read is flat and dense, and a flat filter reads only the rows it keeps."""
        adata.X = container(np.asarray(adata.X, dtype=float))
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


OBS_COLUMNS = [
    "group",
    "score",
    "shared",
    "score2",
    "flag",
    "frac",
    "cell_id",
    "regions",
    "sampleid",
]
"""Every ``obs`` column of ``adata``, in order."""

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
        assert list(out.obs.columns) == OBS_COLUMNS

    def test_an_other_axis_store_rides_along_whole_when_the_filter_cuts_the_query_axis(
        self, both_axes
    ):
        """A ``var`` filter cuts the matrix along ``var``; a projected ``obsm`` store is whole."""
        plan = select(column="X_pca", where=where("gene_id", "ENSG1"))
        out = AnnDataEngine(both_axes, axis="var").select_table(plan)
        assert list(out.var_names) == ["var1"]
        np.testing.assert_array_equal(out.X, [[0], [3], [6], [9]])
        np.testing.assert_array_equal(out.obsm["X_pca"], np.arange(8).reshape(4, 2))

    @pytest.mark.parametrize(
        ("column", "var_names", "obs_columns"),
        [
            pytest.param(["var3", "var1"], ["var1", "var3"], OBS_COLUMNS, id="var-features"),
            pytest.param(["score"], ["var1", "var2", "var3"], NARROWED, id="obs-columns"),
            pytest.param(["var2", "score"], ["var2"], NARROWED, id="both"),
            pytest.param([agg("var2", "mean")], ["var2"], OBS_COLUMNS, id="aggregated-var"),
            pytest.param(
                [col("score").alias("s")], ["var1", "var2", "var3"], NARROWED, id="aliased"
            ),
            pytest.param(
                ["obs_id"], ["var1", "var2", "var3"], OBS_COLUMNS, id="index-by-name"
            ),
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
        assert list(out.obs_names) == ["obs1", "obs2", "obs3", "obs4"]
        assert list(out.var_names) == var_names
        assert list(out.obs.columns) == obs_columns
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

    def test_every_row_is_kept_and_only_kept_elements_stay_when_the_filter_is_ragged(
        self, adata_awkward
    ):
        """The ragged store keeps the elements the filter keeps; missing ones are dropped.

        Only row 2's second element holds ``a == 5``; every other element compares
        ``False`` or is missing.
        """
        before = ak.to_list(adata_awkward.obsm["awk"])
        plan = select(where=where("awk:a", 5, "eq"))
        out = AnnDataEngine(adata_awkward).select_table(plan)
        kept = {"a": 5, "b": None, "c": None, "x": None, "y": None, "z": None}
        assert list(out.obs_names) == ["obs1", "obs2", "obs3", "obs4"]
        assert ak.to_list(out.obsm["awk"]) == [[], [], [kept], []]
        assert ak.to_list(out.obsm["full"]) == ak.to_list(adata_awkward.obsm["full"])
        np.testing.assert_array_equal(out.X, adata_awkward.X)
        assert ak.to_list(adata_awkward.obsm["awk"]) == before

    def test_every_row_is_kept_and_the_store_masked_when_a_wide_filter_projects_its_store(
        self, wide
    ):
        """The copy's ``X_pca`` carries the mask through ``.copy()``; nothing else changes."""
        plan = select(column="X_pca", where=where("X_pca", 2, ">"))
        out = AnnDataEngine(wide).select_table(plan).copy()
        assert list(out.obs_names) == list(wide.obs_names)
        assert np.ma.isMaskedArray(out.obsm["X_pca"])
        assert np.asarray(out.obsm["X_pca"].mask).tolist() == [
            [True, True],
            [True, False],
            [False, False],
            [False, False],
        ]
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
    def test_the_copy_is_refused_when_a_wide_filter_has_no_projection_of_its_store(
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
