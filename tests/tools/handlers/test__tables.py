"""tests for spatial data accessor utilities."""

import anndata as ad
import numpy as np
import pytest

from sidus.logging.exceptions import QueryMaskShapeError
from sidus.testing import AnnDataConfig, create_anndata
from sidus.tools.handlers._tables import TablesHandler


class TestTablesHandler:
    """Tests for `TablesHandler`."""

    @pytest.mark.parametrize(
        ("sdata", "dtype", "project_table_name"),
        [
            (False, None, "merged"),
            (True, "rna", "merged_rna"),
        ],
        indirect=["sdata"],
    )
    def test_anndata(self, sdata, dtype, project_table_name):
        """TablesHandler properties are inferred from AnnData."""
        table_name = "test_rna"
        adata = sdata[table_name]
        #
        dview = TablesHandler.from_inputs(adata)
        #
        assert dview.dtype == dtype
        assert dview.table_keys == ["input_0_table"]
        assert dview.project_table_name == project_table_name
        table_names = dview.get_tables_to_iter()
        assert table_names == ["input_0_table"]

    def test_properties_sampleid_sets_default_table(self, sdata):
        """When only one table exists, sampleid resolves that table."""
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        #
        assert dview.sampleid == "test"
        assert dview.table_name == "test_rna"
        table_names = dview.get_tables_to_iter()
        assert table_names == ["test_rna"]

    def test_table_lookup_variants(self, sdata):
        """TablesHandler.table resolves by default/sampleid/table_name."""
        dview = TablesHandler.from_inputs(sdata, sampleid="test")

        assert dview.table() is sdata["test_rna"]
        assert dview.table(sampleid="test") is sdata["test_rna"]
        assert dview.table(table_name="test_rna") is sdata["test_rna"]
        assert dview.table(table_name="test_rna", sampleid="test") is sdata["test_rna"]

    def test_table_invalid_sampleid_raises(self, sdata):
        """Unknown sampleid should raise during lookup."""
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        with pytest.raises(ValueError, match="Could not find any matching"):
            dview.table(sampleid="not_a_sampleid")

    def test_search_tables_multiple_datatypes(self, sdata):
        """When multiple datatypes exist, search_tables returns both."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        assert dview.sampleid == "test"
        assert dview.search_tables() == ["test_rna", "test_mIF"]
        assert dview.table_name is None

    def test_dtype_selects_single_table(self, sdata):
        """Dtype can be used to resolve an unambiguous table_name."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        dview = TablesHandler.from_inputs(sdata, sampleid="test", dtype="rna")
        assert dview.table_name == "test_rna"

    def test_multiple_tables_table_method_raises(self, sdata):
        """table(sampleid=...) raises when multiple tables match."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        with pytest.raises(ValueError, match="Multiple tables found for table_name"):
            dview.table(sampleid="test")

    def test_search_tables_filters(self, sdata):
        """search_tables filters by sampleid or table_name."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        assert dview.search_tables(sampleid="test") == ["test_rna", "test_mIF"]
        assert dview.search_tables(table_name="test_rna") == ["test_rna"]

    @pytest.mark.parametrize("use_merged", [False, True])
    @pytest.mark.parametrize("column", [None, "total_counts"])
    def test_properties(self, sdata, use_merged, column):
        """TablesHandler properties are inferred from SpatialData."""
        table_name = "test_rna"
        assert "total_counts" in sdata[table_name].obs.columns
        #
        if use_merged:
            sdata["merged_rna"] = sdata[table_name].copy()
        dview = TablesHandler.from_inputs(sdata, sampleid="test", column=column)
        #
        assert dview.dtype == "rna"
        assert dview.project_table_name == "merged_rna"
        assert dview.table_name == table_name
        #
        if use_merged:
            assert dview.has_project_table is True
        #
        assert dview.sample_keys == ["test"]
        assert dview.table_keys == [table_name]


class TestTablesHandlerQuery:
    """Tests for `TablesHandler.query`."""

    @pytest.fixture
    def handler(self, sdata) -> TablesHandler:
        """A handler resolved to two tables of the same sample."""
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
        return TablesHandler.from_inputs(sdata, sampleid="test")

    def test_query_returns_one_tables_values_or_each_tables_values_by_id(self, handler):
        """One table returns its projected values; no table returns each table's by name."""
        one = handler.query("test_rna", column="total_counts")
        every = handler.query(column="total_counts")
        absent_sample = handler.query(sampleid="absent", column="total_counts")

        np.testing.assert_array_equal(one, [5, 10, 15, 20])
        assert list(every) == ["test_rna", "test_mIF"]
        np.testing.assert_array_equal(every["test_mIF"], [5, 10, 15, 20])
        assert absent_sample == {}

    def test_query_accepts_a_bare_table(self, sdata):
        """An AnnData in place of the table name is queried directly."""
        handler = TablesHandler.from_inputs(sdata, sampleid="test")

        out = handler.query(sdata["test_rna"], column="total_counts")

        np.testing.assert_array_equal(out, [5, 10, 15, 20])

    def test_query_mask_returns_the_filter_mask(self, sdata):
        """The attached filter's mask, joined with an added predicate, or keyed by table."""
        handler = TablesHandler.from_inputs(
            sdata, sampleid="test", tables="rna", where={"total_counts": [10, 15]}
        )
        unsampled = TablesHandler.from_inputs(
            sdata, where={"total_counts": [10, 15]}, strict=False
        )

        attached = handler.query_mask("test_rna")
        added = handler.query_mask("test_rna", where="cell_id", value="test_cell_2")
        by_sample = unsampled.query_mask()

        np.testing.assert_array_equal(attached, [False, True, True, False])
        np.testing.assert_array_equal(added, [False, True, False, False])
        np.testing.assert_array_equal(
            unsampled.query_mask("test_rna"), [False, True, True, False]
        )
        assert list(by_sample) == ["test_rna", "dummy"]
        np.testing.assert_array_equal(by_sample["test_rna"], [False, True, True, False])

    @pytest.mark.parametrize(
        ("axis", "where", "expected"),
        [
            pytest.param("obs", {"total_counts": [10, 15]}, (2, 3), id="obs"),
            pytest.param("var", {"var_col": 10}, (4, 1), id="var"),
        ],
    )
    def test_query_filter_without_projection_returns_the_filtered_matrix(
        self, sdata, axis, where, expected
    ):
        """A filter-only query restricts the primary matrix on the queried axis."""
        handler = TablesHandler.from_inputs(sdata, sampleid="test", tables="rna", where=where)

        mask = handler.query_mask("test_rna", axis=axis)
        out = handler.query("test_rna", axis=axis)

        axis_index = 0 if axis == "obs" else 1
        assert out.shape == expected
        assert out.shape[axis_index] == mask.sum()
        np.testing.assert_array_equal(
            out, np.compress(mask, sdata["test_rna"].X, axis=axis_index)
        )

    def test_query_raises_for_an_unresolved_table(self, handler):
        """A table name outside the handler's tables is refused."""
        with pytest.raises(ValueError, match="Could not find any matching"):
            handler.query("absent_table")

    def test_query_as_table_folds_an_added_projection_into_the_attached_one(self, sdata):
        """An added field narrows the copy alongside the attached projection."""
        handler = TablesHandler.from_inputs(
            sdata, sampleid="test", tables="rna", column="total_counts"
        )

        out = handler.query("test_rna", column="var2", as_table=True)

        assert list(out.var_names) == ["var2"]
        assert list(out.obs.columns) == ["total_counts", "cell_id", "regions", "sampleid"]

    @pytest.mark.parametrize(
        ("where", "form"),
        [
            pytest.param(
                {"field": "awk:a", "value": 5, "operator": "eq"}, "ragged", id="ragged"
            ),
            pytest.param({"layer_name": "X", "operator": "gt", "value": 5}, "2-D", id="2-D"),
        ],
    )
    def test_query_raises_when_the_filter_holds_no_single_boolean_per_row(self, where, form):
        """A ragged or whole-layer filter cannot select rows of the matrix."""
        table = create_anndata(AnnDataConfig(count=4, include_awkward=True))
        handler = TablesHandler.from_inputs(table, where=where)
        #
        with pytest.raises(
            QueryMaskShapeError,
            match=f"needs one boolean per row, but the filter produced a {form}",
        ):
            handler.query(handler.element_ids()[0])


class TestTablesHandlerSampleRestriction:
    """The requested sample restricts every result form of a merged multi-sample table."""

    @pytest.fixture
    def handler(self, sdata) -> TablesHandler:
        """A handler over a merged table of samples ``test`` and ``other``, four rows each."""
        samples = [
            create_anndata(AnnDataConfig(sampleid=sampleid, instance_prefix=f"{sampleid}_"))
            for sampleid in ("test", "other")
        ]
        merged = ad.concat(samples, index_unique="-")
        merged.uns = samples[0].uns
        sdata["merged_rna"] = merged
        return TablesHandler.from_inputs(sdata, tables="merged_rna")

    @pytest.mark.parametrize(
        ("sampleid", "samples", "mask"),
        [
            pytest.param("test", ["test"], [True] * 4 + [False] * 4, id="carried"),
            pytest.param("absent", ["test", "other"], None, id="not-carried"),
        ],
    )
    def test_query_restricts_the_values_table_and_mask_to_a_carried_sample(
        self, handler, sampleid, samples, mask
    ):
        """A carried sample keeps its rows in every form, in one order; an absent one none."""
        values = handler.query("merged_rna", sampleid, column="cell_id")
        matrix = handler.query("merged_rna", sampleid)
        table = handler.query("merged_rna", sampleid, as_table=True)
        out_mask = handler.query_mask("merged_rna", sampleid)

        n_rows = 4 * len(samples)
        assert matrix.shape == (n_rows, 3)
        assert len(values) == n_rows
        assert list(table.obs["cell_id"]) == list(values)
        assert list(table.obs["sampleid"].unique()) == samples
        if mask is None:
            assert out_mask is None
        else:
            np.testing.assert_array_equal(out_mask, mask)
