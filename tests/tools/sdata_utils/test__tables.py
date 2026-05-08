"""tests for spatial data accessor utilities"""

import pytest

from sidus import io
from sidus.tools.sdata_utils._tables import TablesHandler

from ..._helpers_tests import preprocessed_sample, load_rna_sdata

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
    def test_tableshandler_anndata(
        self, sampleid_pt15, datafiles, with_attrs, dtype, project_table_name
    ):
        """TablesHandler properties are inferred from AnnData."""
        sdata = load_rna_sdata(sampleid_pt15, datafiles, with_attrs=with_attrs)
        table_name = f"{sampleid_pt15}_rna" if with_attrs else "table"
        adata = sdata[table_name]
        #
        dview = TablesHandler(adata)
        #
        assert dview.dtype == dtype
        assert dview.table_keys == ["tables_0"]
        assert dview.project_table_name == project_table_name
        table_names = dview._get_tables_to_iter()
        assert table_names == ["tables_0"]

    def test_tableshandler_sampleid_sets_default_table(
        self, sampleid_pt15, datafiles
    ):
        """When only one table exists, sampleid resolves that table."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)
        #
        assert dview.sampleid == "pt15"
        assert dview.table_name == "pt15_rna"
        table_names = dview._get_tables_to_iter()
        assert table_names == ["pt15_rna"]

    def test_tableshandler_table_lookup_variants(
        self, sampleid_pt15, datafiles
    ):
        """TablesHandler.table resolves by default/sampleid/table_name."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)

        assert dview.table() is spatialproject["pt15_rna"]
        assert dview.table(sampleid=sampleid_pt15) is spatialproject["pt15_rna"]
        assert dview.table(table_name="pt15_rna") is spatialproject["pt15_rna"]
        assert (
            dview.table(table_name="pt15_rna", sampleid=sampleid_pt15)
            is spatialproject["pt15_rna"]
        )

    def test_tableshandler_table_invalid_sampleid_raises(
        self, sampleid_pt15, datafiles
    ):
        """Unknown sampleid should raise during lookup."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)
        with pytest.raises(ValueError, match=r"Could not find any matching*"):
            dview.table(sampleid="not_a_sampleid")

    def test_tableshandler_search_tables_multiple_datatypes(
        self, sampleid_pt15, datafiles
    ):
        """When multiple datatypes exist, search_tables returns both."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        spatialproject["pt15_mIF"] = spatialproject["pt15_rna"].copy()
        spatialproject["pt15_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)
        assert dview.sampleid == "pt15"
        assert dview.table_name is None
        assert dview.search_tables() == ["pt15_rna", "pt15_mIF"]

    def test_tableshandler_dtype_selects_single_table(
        self, sampleid_pt15, datafiles
    ):
        """dtype can be used to resolve an unambiguous table_name."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        spatialproject["pt15_mIF"] = spatialproject["pt15_rna"].copy()
        spatialproject["pt15_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler(
            spatialproject, sampleid=sampleid_pt15, dtype="rna"
        )
        assert dview.table_name == "pt15_rna"

    def test_tableshandler_multiple_tables_table_method_raises(
        self, sampleid_pt15, datafiles
    ):
        """table(sampleid=...) raises when multiple tables match."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        spatialproject["pt15_mIF"] = spatialproject["pt15_rna"].copy()
        spatialproject["pt15_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)
        with pytest.raises(
            ValueError, match=r"Multiple tables found for table_name*"
        ):
            dview.table(sampleid=sampleid_pt15)

    def test_tableshandler_search_tables_filters(
        self, sampleid_pt15, datafiles
    ):
        """search_tables filters by sampleid or table_name."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        spatialproject["pt15_mIF"] = spatialproject["pt15_rna"].copy()
        spatialproject["pt15_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"

        dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)
        assert dview.search_tables(sampleid=sampleid_pt15) == [
            "pt15_rna",
            "pt15_mIF",
        ]
        assert dview.search_tables(table_name="pt15_rna") == ["pt15_rna"]

    @pytest.mark.parametrize("use_merged", [False, True])
    @pytest.mark.parametrize("column", [None, "total_counts"])
    def test_tableshandler(self, sampleid_pt15, datafiles, use_merged, column):
        """TablesHandler properties are inferred from SpatialData."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles)
        table_name = f"{sampleid_pt15}_rna"
        assert "total_counts" in sdata[table_name].obs.columns
        #
        if use_merged:
            sdata["merged_rna"] = sdata[table_name].copy()
        dview = TablesHandler(sdata, column=column)
        if column is not None:
            assert dview.column == column
        #
        assert dview.dtype == "rna"
        assert dview.project_table_name == "merged_rna"
        assert dview.table_name == table_name
        #
        if use_merged:
            assert dview.has_project_table is True
        #
        assert dview.sample_keys == [sampleid_pt15]
        assert dview.table_keys == [table_name]
