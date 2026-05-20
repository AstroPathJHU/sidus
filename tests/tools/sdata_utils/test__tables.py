"""tests for spatial data accessor utilities"""

import pytest

from sidus.tools.sdata_utils._tables import TablesHandler

from ..._helpers_tests import _dummy_sdata

# pylint: disable=protected-access


class TestTablesHandler:
    """Tests for `TablesHandler`."""

    @pytest.mark.parametrize(
        "with_attrs,dtype,project_table_name",
        [
            (False, "unknown", "merged"),
            (True, "rna", "merged_rna"),
        ],
    )
    def test_anndata(self, image_cyx, with_attrs, dtype, project_table_name):
        """TablesHandler properties are inferred from AnnData."""
        sdata = _dummy_sdata(image_cyx, with_attrs=with_attrs)
        table_name = "test_rna"
        adata = sdata[table_name]
        #
        dview = TablesHandler.from_inputs(adata)
        #
        assert dview.dtype == dtype
        assert dview.table_keys == ["input_0_tables"]
        assert dview.project_table_name == project_table_name
        table_names = dview.get_tables_to_iter()
        assert table_names == ["input_0_tables"]

    def test_properties_sampleid_sets_default_table(self, image_cyx):
        """When only one table exists, sampleid resolves that table."""
        sdata = _dummy_sdata(image_cyx)
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        #
        assert dview.sampleid == "test"
        assert dview.table_name == "test_rna"
        table_names = dview.get_tables_to_iter()
        assert table_names == ["test_rna"]

    def test_table_lookup_variants(self, image_cyx):
        """TablesHandler.table resolves by default/sampleid/table_name."""
        sdata = _dummy_sdata(image_cyx)
        dview = TablesHandler.from_inputs(sdata, sampleid="test")

        assert dview.table() is sdata["test_rna"]
        assert dview.table(sampleid="test") is sdata["test_rna"]
        assert dview.table(table_name="test_rna") is sdata["test_rna"]
        assert (
            dview.table(table_name="test_rna", sampleid="test")
            is sdata["test_rna"]
        )

    def test_table_invalid_sampleid_raises(self, image_cyx):
        """Unknown sampleid should raise during lookup."""
        sdata = _dummy_sdata(image_cyx)
        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        with pytest.raises(ValueError, match=r"Could not find any matching*"):
            dview.table(sampleid="not_a_sampleid")

    def test_search_tables_multiple_datatypes(self, image_cyx):
        """When multiple datatypes exist, search_tables returns both."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        assert dview.sampleid == "test"
        assert dview.table_name is None
        assert dview.search_tables() == ["test_rna", "test_mIF"]

    def test_dtype_selects_single_table(self, image_cyx):
        """dtype can be used to resolve an unambiguous table_name."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler.from_inputs(sdata, sampleid="test", dtype="rna")
        assert dview.table_name == "test_rna"

    def test_multiple_tables_table_method_raises(self, image_cyx):
        """table(sampleid=...) raises when multiple tables match."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        with pytest.raises(
            ValueError, match=r"Multiple tables found for table_name*"
        ):
            dview.table(sampleid="test")

    def test_search_tables_filters(self, image_cyx):
        """search_tables filters by sampleid or table_name."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test_mIF"] = sdata["test_rna"].copy()
        sdata["test_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler.from_inputs(sdata, sampleid="test")
        assert dview.search_tables(sampleid="test") == [
            "test_rna",
            "test_mIF",
        ]
        assert dview.search_tables(table_name="test_rna") == ["test_rna"]

    @pytest.mark.parametrize("use_merged", [False, True])
    @pytest.mark.parametrize("column", [None, "total_counts"])
    def test_properties(self, image_cyx, use_merged, column):
        """TablesHandler properties are inferred from SpatialData."""
        sdata = _dummy_sdata(image_cyx)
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
