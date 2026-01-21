"""tests for summarize_ir methods"""

from sidus import io
from sidus import analysis as al


def test_vars_in_sets(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    sp = io.load_project(
        project_path=datafiles, modality="visium", merge_tables=True
    )
    al.count_vars(sp, var_sets={"CD3E": ["CD3E"]})
    assert len(sp["merged_rna"].obs.columns.tolist()) == 7
    al.count_vars(sp, var_sets="t_cells")
    assert len(sp["merged_rna"].obs.columns.tolist()) == 11
    al.count_vars(sp, var_sets="b_cells")
    assert len(sp["merged_rna"].obs.columns.tolist()) == 16


def test_score_vars(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    sp = io.load_project(
        project_path=datafiles, modality="visium", merge_tables=True
    )
    # al.score_vars(sp, var_sets="t_cells")
    # al.score_vars(sp, var_sets="b_cells")
    assert len(sp["merged_rna"].obs.columns.tolist()) == 6
