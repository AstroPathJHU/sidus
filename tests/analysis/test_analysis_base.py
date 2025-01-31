"""tests for summarize_ir methods"""

from pathlib import Path

import pytest

from sidus import io
from sidus import analysis as al

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_vars_in_sets(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    sp = io.load_project(
        project_path=datafiles, modality="visium", merge_tables=True
    )
    al.GetMetrics(sp).count_vars(var_sets={"CD3E": ["CD3E"]})
    assert len(sp["merged_rna"].obs_keys()) == 7
    al.GetMetrics(sp).count_vars(var_sets="t_cells")
    assert len(sp["merged_rna"].obs_keys()) == 11
    al.GetMetrics(sp).count_vars(var_sets="b_cells")
    assert len(sp["merged_rna"].obs_keys()) == 16


@pytest.mark.datafiles(FIXTURE_DIR)
def test_score_vars(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    sp = io.load_project(
        project_path=datafiles, modality="visium", merge_tables=True
    )
    al.GetMetrics(sp).score_vars(var_sets="t_cells")
    al.GetMetrics(sp).score_vars(var_sets="b_cells")
    assert len(sp["merged_rna"].obs_keys()) == 16
