# pylint: disable=protected-access
"""tests for plotting the metrics"""

from pathlib import Path

import pytest
import holoviews as hv

from sidus import plotting as pl

from .._helpers_tests import preprocessed_sample

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_dynamic_metrics_plot_no_input(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot = pl.metrics_plot(sample)
    assert plot is not None


@pytest.mark.datafiles(FIXTURE_DIR)
def test_dynamic_metrics_plot_sampleid_column_input(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    #
    plot = pl.metrics_plot(sample, f"{sampleid_pt15}_rna", "n_genes_by_counts")
    assert plot is not None
    #
    plot = pl.metrics_plot(sample, f"{sampleid_pt15}_rna", "CD3E", basis="var")
    assert plot is not None


@pytest.mark.datafiles(FIXTURE_DIR)
def test_dynamic_metrics_plot_extra_options(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    #
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    #
    plot = pl.metrics_plot(
        sample,
        f"{sampleid_pt15}_rna",
        "n_genes_by_counts",
        width=400,
        height=400,
    )
    #
    assert plot is not None


@pytest.mark.datafiles(FIXTURE_DIR)
def test_dynamic_metrics_plot_bar_and_init_columns_colorby(
    sampleid_pt15, datafiles
):
    """
    Load visium sample and plot the metrics
    """
    #
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    #
    plot = pl.metrics_plot(
        sample,
        f"{sampleid_pt15}_rna",
        column=["CD3E", "IGHE"],
        basis="var",
        kind="bar",
        colorby="columns",
    )
    #
    assert plot is not None


@pytest.mark.datafiles(FIXTURE_DIR)
def test_violin_layout_metrics_plot(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    #
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    #
    violin = pl.metrics_plot(
        sample,
        "pt15_rna",
        ["log1p_total_counts", "n_genes_by_counts"],
        kind="violin",
        width=300,
        height=200,
    )
    #
    plot = hv.renderer("bokeh").get_plot(violin)
    #
    assert plot is not None


@pytest.mark.datafiles(FIXTURE_DIR)
def test_hist_layout_metrics_plot(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    #
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    #
    histogram = pl.metrics_plot(
        sample,
        "pt15_rna",
        ["log1p_total_counts", "n_genes_by_counts"],
        kind="histogram",
        width=300,
        height=200,
    )
    #
    plot = hv.renderer("bokeh").get_plot(histogram)
    #
    assert plot is not None
