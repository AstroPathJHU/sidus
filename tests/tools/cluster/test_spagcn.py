"""tests for clustering module."""

import pytest

from sidus import externals as ext
from sidus import io
from sidus import tools as tl


@pytest.mark.slow
def test_basic_spagcn(datafiles):
    """Test initialization of spatial sample, check some of the properties."""
    #
    sample = io.load_project(project_path=datafiles, modality="visium")
    ext.preprocess(sample, filter_housekeeping=True)
    ext.basic_scanpy(sample)
    ext.cluster_leiden(sample)
    #
    new_obsm_keys = {"X_pca", "X_umap"}
    assert new_obsm_keys.issubset(sample["pt15_rna"].obsm.keys())
    assert new_obsm_keys.issubset(sample["pt19_rna"].obsm.keys())
    #
    tl.spagcn(sample)
    #
    assert len(sample["pt15_rna"].obs.columns.tolist()) == 13
    assert len(sample["pt19_rna"].obs.columns.tolist()) == 13
    #
    new_keys = ["pred", "refined_pred"]
    #
    assert set(new_keys).issubset(sample["pt15_rna"].obs.columns.tolist())
    assert set(new_keys).issubset(sample["pt19_rna"].obs.columns.tolist())
