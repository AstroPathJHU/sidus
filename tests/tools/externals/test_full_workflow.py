"""tests for the external cluster expressions modules"""

import os
from pathlib import Path

import pytest

from sidus import io
from sidus import tools as tl

FIXTURE_DIR = Path(__file__).parent.resolve() / "../../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_sc_leiden(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    sample = io.load_project(project_path=datafiles, modality="visium")
    tl.preprocess(sample)
    tl.basic_scanpy(sample)
    tl.cluster_leiden(sample)
    tl.spagcn(sample)
    #
    assert len(sample["pt15_rna"].obs_keys()) == 13
    assert len(sample["pt19_rna"].obs_keys()) == 13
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


@pytest.mark.skipif(os.name != "nt", reason="Test only runs on Windows")
@pytest.mark.datafiles(FIXTURE_DIR)
def test_basic_sctransform(datafiles):
    """
    Test initialization of spatial sample and check some of the properties.
    """
    #
    sample = io.load_project(project_path=datafiles, modality="visium")
    tl.preprocess(sample)
    tl.sctransform(sample)
    tl.cluster_leiden(sample)
    tl.spagcn(sample)
    #
    assert len(sample["pt15_rna"].obs_keys()) == 13
    assert len(sample["pt19_rna"].obs_keys()) == 13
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
