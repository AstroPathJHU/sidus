"""tests for sdata_utlils"""

from pathlib import Path

import pytest

from sidus import io
from sidus import tools as tl
from ..._helpers_tests import load_rna_sdata

FIXTURE_DIR = Path(__file__).parent.resolve() / "../../data"


@pytest.mark.datafiles(FIXTURE_DIR)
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


@pytest.mark.datafiles(FIXTURE_DIR)
def test_concat_samples(datafiles):
    """
    Test concat_tables method works.
    """
    #
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    spatialproject = tl.sdata_utils.concat_tables(
        spatialproject, datatype="rna"
    )
    assert len(spatialproject.tables) == 3
