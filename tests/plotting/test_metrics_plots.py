"""tests for plotting the metrics"""

from pathlib import Path

import pytest
import holoviews as hv

from sidus import io
from sidus import plotting as pl, externals as ext

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_dynamic_metrics_plot(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    #
    sample_path = datafiles / sampleid_pt15
    sample = io.load_visium(sampleid_pt15, sample_path, datatype="rna")
    #
    ext.preprocess(sample)
    #
    plot = pl.metrics_plot(
        sample,
        sampleid_pt15,
        "n_genes_by_counts",
        kind="violin",
        width=400,
        height=400,
    )
    #
    assert plot is not None
    assert len(plot) == 2


@pytest.mark.datafiles(FIXTURE_DIR)
def test_layout_metrics_plot(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    #
    sample_path = datafiles / sampleid_pt15
    sample = io.load_visium(sampleid_pt15, sample_path, datatype="rna")
    #
    ext.preprocess(sample)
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
def test_hist_metrics_plot(sampleid_pt15, datafiles):
    """
    Load visium sample and plot the metrics
    """
    #
    sample_path = datafiles / sampleid_pt15
    sample = io.load_visium(sampleid_pt15, sample_path, datatype="rna")
    #
    ext.preprocess(sample)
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
