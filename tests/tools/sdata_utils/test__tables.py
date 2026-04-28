"""tests for spatial data accessor utilities"""

import pytest

from spatialdata import SpatialData

from sidus import io
from sidus.tools.sdata_utils._tables import TablesHandler

from ..._helpers_tests import preprocessed_sample, load_rna_sdata


@pytest.mark.parametrize("use_merged", [False, True])
@pytest.mark.parametrize("column", [None, "total_counts"])
def test_tableshandler(sampleid_pt15, datafiles, use_merged, column):
    """test that the tableshandler class and it's properties are working"""
    sdata = preprocessed_sample(sampleid_pt15, datafiles)
    table_name = f"{sampleid_pt15}_rna"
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


def test_tableshandler_anndata(sampleid_pt15, datafiles):
    """test that the tableshandler class and it's properties are working"""
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    table_name = f"{sampleid_pt15}_rna"
    adata = sdata[table_name]
    # del adata.uns["spatialdata_attrs"]
    dview = TablesHandler(adata)
    #
    assert dview.dtype == "unknown"
    #
    del adata.uns["sidus_attrs"]
    dview = TablesHandler(adata)
    #
    assert dview.dtype == "unknown"
    assert dview.project_table_name == "merged"
    assert dview.table_keys == ["table_0"]


def test_tableshandler_sampleid_input(sampleid_pt15, datafiles):
    """test that the tableshandler class and it's properties are working"""
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)
    #
    assert dview.sampleid == "pt15"
    assert dview.table_name == "pt15_rna"
    #
    assert dview.table() is spatialproject["pt15_rna"]
    assert dview.table(sampleid=sampleid_pt15) is spatialproject["pt15_rna"]
    assert dview.table(table_name="pt15_rna") is spatialproject["pt15_rna"]
    assert (
        dview.table(table_name="pt15_rna", sampleid=sampleid_pt15)
        is spatialproject["pt15_rna"]
    )
    #
    with pytest.raises(ValueError, match=r"No tables found for table_name*"):
        dview.table(sampleid="not_a_sampleid")
    #
    spatialproject["pt15_mIF"] = spatialproject["pt15_rna"].copy()
    spatialproject["pt15_mIF"].uns["sidus_attrs"]["datatype_key"] = "mIF"
    dview = TablesHandler(spatialproject, sampleid=sampleid_pt15)
    #
    assert dview.sampleid == "pt15"
    assert dview.table_name is None
    assert dview.search_tables() == ["pt15_rna", "pt15_mIF"]
    #
    dview = TablesHandler(spatialproject, sampleid=sampleid_pt15, dtype="rna")
    assert dview.table_name == "pt15_rna"
    #
    with pytest.raises(
        ValueError, match=r"Multiple tables found for table_name*"
    ):
        dview.table(sampleid=sampleid_pt15)
    #
    assert dview.search_tables(sampleid=sampleid_pt15) == [
        "pt15_rna",
        "pt15_mIF",
    ]
    assert dview.search_tables(table_name="pt15_rna") == ["pt15_rna"]


def test_tableshandler_errors_inputs():
    """test that tableshandler raises errors correctly"""
    # if no tables are present
    with pytest.raises(ValueError, match=r"SpatialData object must contain*"):
        TablesHandler(SpatialData())
    # if not spatialdata or anndata object is passed
    with pytest.raises(
        TypeError,
        match=r"sdata must be an instance of spatialdata.SpatialData*",
    ):
        TablesHandler("not a spatialdata object")


@pytest.mark.parametrize("sampleid", [None, "pt15", "nonexistent"])
@pytest.mark.parametrize("table_name", [None, "pt15_rna", "nonexistent"])
@pytest.mark.parametrize("column", [None, "total_counts", "nonexistent"])
def test_tableshandler_errors(
    sampleid_pt15, datafiles, sampleid, table_name, column
):
    """Test that tables handler raises errors correctly"""
    sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
    if sampleid is None and table_name is None:
        with pytest.raises(
            ValueError, match=r"Either 'element label' or 'sampleid' must.*"
        ):
            TablesHandler(
                sdata, sampleid=sampleid, table_name=table_name, column=column
            )
    elif (column == "total_counts" or column is None) and (
        table_name == "pt15_rna" or sampleid == "pt15"
    ):
        assert (
            TablesHandler(
                sdata, sampleid=sampleid, table_name=table_name, column=column
            )
            is not None
        )
    else:
        with pytest.raises(ValueError, match=r"No tables found matching.*"):
            TablesHandler(
                sdata, sampleid=sampleid, table_name=table_name, column=column
            )
