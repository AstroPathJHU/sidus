"""tests for the tools module"""

from pathlib import Path

import pytest

from sidus import io
from sidus import tools as tl

FIXTURE_DIR = Path(__file__).parent.resolve() / "../../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_sc_qc_metrics(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    sp = io.load_project(project_path=datafiles, modality="visium")
    tl.sc_qc_metrics(sp)
    # make sure it does fail if already run
    assert len(sp["pt15_rna"].obs_keys()) == 10
    assert len(sp["pt19_rna"].obs_keys()) == 10


@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_preprocess(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    sp = io.load_project(project_path=datafiles, modality="visium")
    #
    tl.preprocess(sp, on_project=False)
    #
    assert len(sp["pt15_rna"].obs_keys()) == 10
    assert len(sp["pt19_rna"].var_names) == 36473
    #
    assert len(sp["pt15_rna"].obs_keys()) == 10
    assert len(sp["pt19_rna"].var_names) == 36473
