"""tests for the external cluster expressions modules.

This module needs to be phased out and replaced with updated formatting
and submodule specific tests. The current tests are a holdover from the original
implementations.
"""

import pytest

from sidus import externals as ext
from sidus import io


@pytest.mark.slow
def test_basic_sc_qc_metrics(datafiles):
    """Test initialization of spatial sample, check some of the properties."""
    sp = io.load_project(project_path=datafiles, modality="visium")
    ext.sc_qc_metrics(sp)
    # make sure it does fail if already run
    assert len(sp["pt15_rna"].obs.columns.tolist()) == 10
    assert len(sp["pt19_rna"].obs.columns.tolist()) == 10


@pytest.mark.slow
def test_basic_preprocess(datafiles):
    """Test initialization of spatial sample, check some of the properties."""
    sp = io.load_project(project_path=datafiles, modality="visium")
    #
    ext.preprocess(sp, on_project=False)
    #
    assert len(sp["pt15_rna"].obs.columns.tolist()) == 10
    assert len(sp["pt19_rna"].var_names) == 36473
    #
    assert len(sp["pt15_rna"].obs.columns.tolist()) == 10
    assert len(sp["pt19_rna"].var_names) == 36473


@pytest.mark.slow
def test_basic_sc_leiden(datafiles):
    """Test initialization of spatial sample, check some of the properties."""
    sample = io.load_project(project_path=datafiles, modality="visium")
    #
    ext.preprocess(sample)
    ext.basic_scanpy(sample)
    new_uns_keys = {"hvg", "log1p"}
    assert new_uns_keys.issubset(sample["pt15_rna"].uns.keys())
    assert new_uns_keys.issubset(sample["pt19_rna"].uns.keys())
    #
    ext.cluster_leiden(sample)
    new_uns_keys = {"pca", "neighbors", "umap", "leiden"}
    assert new_uns_keys.issubset(sample["pt15_rna"].uns.keys())
    assert new_uns_keys.issubset(sample["pt19_rna"].uns.keys())
    new_obsm_keys = {"X_pca", "X_umap"}
    assert new_obsm_keys.issubset(sample["pt15_rna"].obsm.keys())
    assert new_obsm_keys.issubset(sample["pt19_rna"].obsm.keys())

    ext.rank_groups_and_get_dendrogram(sample)
    new_uns_keys = {"rank_genes_groups", "dendrogram_leiden"}
    assert new_uns_keys.issubset(sample["pt15_rna"].uns.keys())
    assert new_uns_keys.issubset(sample["pt19_rna"].uns.keys())
    #
    assert len(sample["pt15_rna"].obs.columns.tolist()) == 11
    assert len(sample["pt19_rna"].obs.columns.tolist()) == 11
