# pylint: disable=protected-access
"""tests for plotting the metrics as scatter plots"""

from pathlib import Path

import pytest

from sidus import plotting as pl

from .._helpers_tests import preprocessed_sample

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_scatter_class_basic_build(sampleid_pt15, datafiles):
    """
    test the basic building of the ScatterPlot class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    spl = pl.viz_metrics.ScatterPlot(sample)
    #
    assert spl.basis == "var"
    assert spl.colorby == "None"
    assert spl.var_column == "None"
    df = spl._get_data_df()
    assert df.shape == (2112, 2)
    assert spl._get_cmap_sp() == "magma"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_scatter_class_init_colorby_discrete_obs_column(
    sampleid_pt15, datafiles
):
    """
    test the basic building of the ScatterPlot class with colorby
    """
    sample = preprocessed_sample(
        sampleid_pt15, datafiles, dummy_categories=True
    )
    spl = pl.viz_metrics.ScatterPlot(sample, colorby="cat_1")
    #
    assert spl.colorby == "cat_1"
    df = spl._get_data_df()
    assert df.shape == (2112, 3)
    assert sorted(spl.colorby_groups) == ["Cat", "Dog", "Hamster", "Rabbit"]
    #
    assert isinstance(spl._get_cmap_sp(df), dict)
    assert len(spl._get_cmap_sp(df)) == 4


@pytest.mark.datafiles(FIXTURE_DIR)
def test_scatter_class_init_colorby_continuous_obs_column(
    sampleid_pt15, datafiles
):
    """
    test the basic building of the ScatterPlot class with colorby
    """
    sample = preprocessed_sample(
        sampleid_pt15, datafiles, dummy_categories=True
    )
    #
    spl = pl.viz_metrics.ScatterPlot(sample, colorby="total_counts")
    assert spl.colorby == "total_counts"
    df = spl._get_data_df()
    assert df.shape == (2112, 3)
    assert spl._get_cmap_sp(df) == "magma"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_scatter_class_init_var_columns(sampleid_pt15, datafiles):
    """
    test the basic building
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    spl = pl.viz_metrics.ScatterPlot(
        sample, colorby="n_cells_by_counts", basis="var_columns"
    )
    assert spl.colorby == "n_cells_by_counts"
    df = spl._get_data_df()
    assert df.shape[1] == 3
    assert spl._get_cmap_sp(df) == "magma"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_scatter_class_init_colorby_var_column(sampleid_pt15, datafiles):
    """
    test the basic building of the ScatterPlot class with colorby and var_column
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    spl = pl.viz_metrics.ScatterPlot(
        sample, colorby="ENSG00000243485", var_column="gene_ids", basis="var"
    )
    #
    assert spl.colorby == "ENSG00000243485"
    df = spl._get_data_df()
    assert df.shape[1] == 3
    assert len(spl.param.colorby_groups.objects) == 0
    assert spl._get_cmap_sp(df) == "magma"
