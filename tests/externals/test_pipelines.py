"""tests for the external cluster expressions modules"""

from pathlib import Path

import pytest

from sidus import io
from sidus import externals as ext

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_sc_qc_metrics(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    sp = io.load_project(project_path=datafiles, modality="visium")
    ext.sc_qc_metrics(sp)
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
    ext.preprocess(sp, on_project=False)
    #
    assert len(sp["pt15_rna"].obs_keys()) == 10
    assert len(sp["pt19_rna"].var_names) == 36473
    #
    assert len(sp["pt15_rna"].obs_keys()) == 10
    assert len(sp["pt19_rna"].var_names) == 36473


@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_sc_leiden(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    sample = io.load_project(project_path=datafiles, modality="visium")
    ext.preprocess(sample)
    ext.basic_scanpy(sample)
    ext.cluster_leiden(sample)
    # ext.spagcn(sample)
    #
    assert len(sample["pt15_rna"].obs_keys()) == 11
    assert len(sample["pt19_rna"].obs_keys()) == 11
    #
    assert "hvg" in sample["pt15_rna"].uns
    assert "pca" in sample["pt15_rna"].uns
    assert "neighbors" in sample["pt15_rna"].uns
    assert "umap" in sample["pt15_rna"].uns
    assert "leiden" in sample["pt15_rna"].uns
    #
    assert "hvg" in sample["pt19_rna"].uns
    assert "pca" in sample["pt19_rna"].uns
    assert "neighbors" in sample["pt19_rna"].uns
    assert "umap" in sample["pt19_rna"].uns
    assert "leiden" in sample["pt19_rna"].uns
