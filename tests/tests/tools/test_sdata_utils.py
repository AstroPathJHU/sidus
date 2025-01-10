"""tests for sdata_utlils"""

from pathlib import Path

import pytest

from sidus.tools import DataView
from ..helpers import load_rna_sdata

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_update_sidus_attrs(sampleid_pt15, datafiles):
    """
    Test initialization of spatial sample which uses the function
    update_sidus_attrs
    """
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    #
    assert len(sdata.tables) == 1


@pytest.mark.datafiles(FIXTURE_DIR)
def test_dataview(sampleid_pt15, datafiles):
    """test that the dataview class and it's properties are working"""
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    dview = DataView(sdata)
    #
    assert dview.dtype == "rna"
    assert dview.table_name == "pt15_rna"
    #
    sdata["merged_rna"] = sdata["pt15_rna"].copy()
    dview = DataView(sdata)
    #
    assert dview.dtype == "rna"
    assert dview.table_name == "merged_rna"
