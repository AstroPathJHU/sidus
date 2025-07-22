# pylint: disable=protected-access
"""tests for plotting the metrics"""

from pathlib import Path

import pytest
import holoviews as hv

from sidus import plotting as pl

from .._helpers_tests import preprocessed_sample

FIXTURE_DIR = Path(__file__).parent.resolve() / "../data"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_basic_build(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(sample)
    #
    assert plot_base.table_name == f"{sampleid_pt15}_rna"
    assert plot_base.kind == "histogram"
    assert plot_base.layer == "X"
    assert plot_base.basis == "obs"
    assert len(plot_base.column.value) == 1
    assert plot_base.column.value[0] is not None


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_obs_basis_input(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(sample)
    #
    assert plot_base.basis == "obs"
    assert all(
        x in plot_base.column.options
        for x in [
            "array_row",
            "array_col",
            "spot_id",
            "log1p_n_genes_by_counts",
            "log1p_total_counts",
            "total_counts",
            "n_genes_by_counts",
        ]
    )


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_var_basis_input(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(sample, basis="var")
    #
    assert plot_base.basis == "var"
    assert plot_base.column.options[:5] == [
        "MIR1302-2HG",
        "FAM138A",
        "OR4F5",
        "AL627309.1",
        "AL627309.3",
    ]


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_var_columns_basis_input(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(sample, basis="var_columns")
    #
    assert plot_base.basis == "var_columns"
    assert all(
        x in plot_base.column.options
        for x in [
            "n_cells_by_counts",
            "mean_counts",
            "log1p_mean_counts",
            "pct_dropout_by_counts",
            "total_counts",
            "log1p_total_counts",
        ]
    )


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_var_column_input(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(
        sample,
        "pt15_rna",
        "ENSG00000198851",  # CD3E gene id
        basis="var",
        var_column="gene_ids",
    )
    assert plot_base.param.var_column.objects == ["None", "gene_ids"]
    assert plot_base._get_data_df().shape == (2112, 3)


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_colorby_columns_revert(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(sample, column="array_row")
    #
    assert plot_base.column.max_items == 1
    #
    plot_base.colorby = "columns"
    assert plot_base.column.max_items == 10
    #
    plot_base.column.value = ["array_row", "array_col"]
    assert plot_base.column_value == ["array_row", "array_col"]
    #
    plot_base.colorby = "None"
    assert plot_base.column.max_items == 1
    plot_base._on_colorby_change()
    assert plot_base.column.value == ["array_row"]


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_basis_change(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(sample, basis="obs")
    #
    assert plot_base.basis == "obs"
    assert "array_row" in plot_base.column.options
    assert len(plot_base.column.options) == 7
    #
    plot_base.basis = "var_columns"
    assert plot_base.basis == "var_columns"
    plot_base._on_basis_change()
    assert "mean_counts" in plot_base.column.options
    assert len(plot_base.column.options) == 6


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_basis_change_multiple_columns(
    sampleid_pt15, datafiles
):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(
        sample, basis="obs", column=["array_row", "total_counts"]
    )
    #
    assert plot_base.basis == "obs"
    assert len(plot_base.column.options) == 7
    #
    plot_base.column.value = ["array_row", "total_counts"]
    assert plot_base.column_value == ["array_row", "total_counts"]
    #
    plot_base.basis = "var_columns"
    plot_base._on_basis_change()
    assert plot_base.column_value == ["total_counts"]


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_basis_change_colorby(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(
        sampleid_pt15, datafiles, dummy_categories=True
    )
    plot_base = pl.viz_metrics.MetricsPlot(
        sample, basis="obs", column="array_row", colorby="cat_1"
    )
    #
    assert plot_base.colorby == "cat_1"
    plot_base.basis = "var_columns"
    plot_base._on_basis_change()
    assert plot_base.colorby == "None"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_basis_change_groupby(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(
        sampleid_pt15, datafiles, dummy_categories=True
    )
    plot_base = pl.viz_metrics.MetricsPlot(
        sample, basis="obs", column="array_row", groupby="cat_1"
    )
    #
    assert plot_base.groupby == "cat_1"
    #
    plot_base.basis = "var_columns"
    plot_base._on_basis_change()
    assert plot_base.groupby == "None"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_var_column_changes(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    plot_base = pl.viz_metrics.MetricsPlot(
        sample, basis="obs", column="array_row"
    )
    #
    plot_base.var_column = "gene_ids"
    plot_base._on_var_column_change()
    assert plot_base.column_value == ["array_row"]
    #
    plot_base.var_column = "None"
    plot_base._on_var_column_change()
    assert plot_base.column_value == ["array_row"]
    #
    plot_base.basis = "var"
    plot_base._on_basis_change()
    # change the var_column
    plot_base.var_column = "gene_ids"
    plot_base._on_var_column_change()
    assert plot_base.column_value == ["ENSG00000243485"]
    #
    plot_base.var_column = "None"
    plot_base._on_var_column_change()
    assert plot_base.column_value == ["MIR1302-2HG"]
    #
    plot_base.basis = "obs"
    plot_base._on_basis_change()
    plot_base.var_column = "gene_ids"
    plot_base._on_var_column_change()
    assert plot_base.column_value != ["ENSG00000243485"]
    #
    plot_base.basis = "var"
    plot_base._on_basis_change()
    assert plot_base.column_value == ["ENSG00000243485"]


@pytest.mark.datafiles(FIXTURE_DIR)
def test_metricsplot_class_table_name_change_colorby(sampleid_pt15, datafiles):
    """
    test the basic building of the HVSDataPlotBase class
    """
    sample = preprocessed_sample(
        sampleid_pt15, datafiles, dummy_categories=True, dummy_copy=True
    )
    plot_base = pl.viz_metrics.MetricsPlot(
        sample, basis="obs", column="array_row", colorby="cat_1"
    )
    #
    assert plot_base.colorby == "cat_1"
    #
    plot_base.table_name = "dummy"
    plot_base._on_table_name_change()
    assert plot_base.colorby == "None"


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
    #
    spl._update_cmap(None, default_categorical=False, uns=spl.adata.uns)
    assert spl.cmap == "magma_r"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_scatter_class_init_colorby(sampleid_pt15, datafiles):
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
    #
    spl._update_cmap(df["color"], default_categorical=False, uns=spl.adata.uns)
    assert isinstance(spl.cmap, dict)
    assert len(spl.cmap) == 4
    # continuous color map
    spl = pl.viz_metrics.ScatterPlot(sample, colorby="total_counts")
    assert spl.colorby == "total_counts"
    df = spl._get_data_df()
    assert df.shape == (2112, 3)
    #
    spl._update_cmap(df["color"], default_categorical=False, uns=spl.adata.uns)
    assert spl.cmap == "magma_r"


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
    #
    spl._update_cmap(df["color"], default_categorical=False, uns=spl.adata.uns)
    assert spl.cmap == "magma_r"


@pytest.mark.datafiles(FIXTURE_DIR)
def test_scatter_class_init_colorby_var_column(sampleid_pt15, datafiles):
    """
    test the basic building of the ScatterPlot class with colorby and var_column
    """
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    spl = pl.viz_metrics.ScatterPlot(
        sample, colorby="ENSG00000243485", var_column="gene_ids"
    )
    #
    assert spl.colorby == "ENSG00000243485"
    df = spl._get_data_df()
    assert df.shape[1] == 3
    #
    spl._update_cmap(df["color"], default_categorical=False, uns=spl.adata.uns)
    assert isinstance(spl.cmap, dict)
