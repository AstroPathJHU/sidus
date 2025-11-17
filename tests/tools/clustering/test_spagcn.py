"""
tests for clustering module
"""

from sidus import io
from sidus import externals as ext

# from sidus import tools as tl


def test_basic_spagcn(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    sample = io.load_project(project_path=datafiles, modality="visium")
    ext.preprocess(sample, filter_housekeeping=True)
    ext.basic_scanpy(sample)
    ext.cluster_leiden(sample)
    # tl.spagcn(sample)
    #
    assert len(sample["pt15_rna"].obs.columns.tolist()) == 11
    assert len(sample["pt19_rna"].obs.columns.tolist()) == 11
    #
    # new_keys = ["pred", "refined_pred"]
    #
    # assert set(new_keys).issubset(sample["pt15_rna"].obs.columns.tolist())
    # assert set(new_keys).issubset(sample["pt19_rna"].obs.columns.tolist())
