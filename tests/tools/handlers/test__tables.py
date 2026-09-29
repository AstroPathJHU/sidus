"""tests for spatial data accessor utilities."""

import pytest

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
