"""tests for sdata_utlils"""

import pytest
from sidus import io
from sidus import tools as tl
from ..._helpers_tests import load_rna_sdata


def test_dataview(sampleid_pt15, datafiles):
    """test that the dataview class and it's properties are working"""
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    dview = tl.sdata_utils.DataTypeView(sdata)
    #
    assert dview.dtype == "rna"
    assert dview.project_table_name == "merged_rna"
    #
    sdata["merged_rna"] = sdata["pt15_rna"].copy()
    dview = tl.sdata_utils.DataTypeView(sdata)
    #
    assert dview.dtype == "rna"
    assert dview.project_table_name == "merged_rna"


def test_dataview_anndata(sampleid_pt15, datafiles):
    """test that the dataview class and it's properties are working"""
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    adata = sdata["pt15_rna"]
    # del adata.uns["spatialdata_attrs"]
    dview = tl.sdata_utils.DataTypeView(adata)
    #
    assert dview.dtype == "unknown"
    #
    del adata.uns["sidus_attrs"]
    dview = tl.sdata_utils.DataTypeView(adata)
    #
    assert dview.dtype == "unknown"
    assert dview.project_table_name == "merged"
    assert dview.table_keys == ["table"]


def test_concat_samples(datafiles):
    """
    Test concat_tables method works.
    """
    #
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    tl.sdata_utils.concat_tables(spatialproject, datatype="rna")
    assert len(spatialproject.tables) == 3


def test_lookup_element(datafiles):
    """
    Test lookup_element method works.
    """
    #
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    elements = tl.sdata_utils.lookup_element(spatialproject.shapes, "spots")
    assert len(elements) == 2
    #
    elements = tl.sdata_utils.lookup_element(
        spatialproject.shapes, "spots", "pt15"
    )
    assert len(elements) == 1
    #
    elements = tl.sdata_utils.lookup_element(spatialproject.shapes, "spot")
    assert len(elements) == 0
    #
    spatialproject["pt14_things"] = spatialproject["pt15_spots"].copy()
    elements = tl.sdata_utils.lookup_element(
        spatialproject.shapes, "spots", "pt14", expected_n=1
    )
    assert len(elements) == 1
    #
    elements = tl.sdata_utils.lookup_element(
        spatialproject.shapes, "spots", "pt14", exclusive_label=True
    )
    assert len(elements) == 0
    #
    with pytest.raises(
        ValueError, match=r"Could not find any matching elements for.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes,
            "spots",
            "pt14",
            exclusive_label=True,
            expected_n=1,
        )
    #
    with pytest.raises(
        ValueError, match=r"Expected 2 elements, but found 1 elements:.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes, "spots", "pt14", expected_n=2
        )
    #
    with pytest.raises(
        ValueError,
        match=r"Either 'element label' or 'sampleid' must be.*",
    ):
        tl.sdata_utils.lookup_element(spatialproject.shapes)
    #
    with pytest.raises(
        TypeError, match=r"lookup element label must be a string.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes, 1, "pt14", expected_n=2
        )
    #
    with pytest.raises(
        TypeError, match=r"lookup sampleid must be a string or int.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes, "spots", {}, expected_n=2
        )
