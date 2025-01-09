"""tests for sdata_utlils"""

from pathlib import Path

import pytest
from circuss import io

from sidus.tools import DataView

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_update_sidus_attrs(sampleid_pt15, datafiles):
    """
    Test initialization of spatial sample which uses the function
    update_sidus_attrs
    """
    #
    sample_path = datafiles / sampleid_pt15
    spatialobj = io.load_circuss(sampleid_pt15, sample_path, datatype="multi")
    #
    assert len(spatialobj.tables) == 2


def test_dataview(sdata_pt15):
    """test that the dataview class and it's properties are working"""
    dview = DataView(sdata_pt15)
    #
    assert dview.dtype == "ir"
    assert dview.table_name == "pt15_ir"
