# pylint: disable=protected-access
"""tests for plotting the metrics."""

import holoviews as hv

from sidus import plotting as pl
from tests._helpers_tests import preprocessed_sample


class TestMetricsPlotClass:
    """Tests for `pl.viz_metrics.MetricsPlot`."""

    def test_basic_build(self, sampleid_pt15, datafiles):
        """Basic MetricsPlot initialization sets expected defaults."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.viz_metrics.MetricsPlot(sample)
        #
        assert plot_base.table_name == f"{sampleid_pt15}_rna"
        assert plot_base.kind == "histogram"
        assert plot_base.layer == "X"
        assert plot_base.basis == "obs"
        assert len(plot_base.column.value) == 1
        assert plot_base.column.value[0] is not None

    def test_obs_basis_input(self, sampleid_pt15, datafiles):
        """Obs basis exposes expected obs column options."""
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

    def test_var_basis_input(self, sampleid_pt15, datafiles):
        """Var basis exposes expected var index options."""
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

    def test_var_columns_basis_input(self, sampleid_pt15, datafiles):
        """var_columns basis exposes expected var-columns options."""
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

    def test_var_column_input(self, sampleid_pt15, datafiles):
        """var_column affects var basis lookups and data shape."""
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

    def test_colorby_columns_revert(self, sampleid_pt15, datafiles):
        """colorby='columns' increases max_items and reverts correctly."""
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

    def test_basis_change(self, sampleid_pt15, datafiles):
        """Basis change updates column options."""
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

    def test_basis_change_multiple_columns(self, sampleid_pt15, datafiles):
        """Basis change drops invalid selected columns."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.viz_metrics.MetricsPlot(
            sample,
            basis="obs",
            column=["array_row", "total_counts"],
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

    def test_basis_change_colorby(self, sampleid_pt15, datafiles):
        """Basis change resets invalid colorby."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        plot_base = pl.viz_metrics.MetricsPlot(
            sample,
            basis="obs",
            column="array_row",
            colorby="cat_1",
        )
        #
        assert plot_base.colorby == "cat_1"
        plot_base.basis = "var_columns"
        plot_base._on_basis_change()
        assert plot_base.colorby == "None"

    def test_basis_change_groupby(self, sampleid_pt15, datafiles):
        """Basis change resets invalid groupby."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        plot_base = pl.viz_metrics.MetricsPlot(
            sample,
            basis="obs",
            column="array_row",
            groupby="cat_1",
        )
        #
        assert plot_base.groupby == "cat_1"
        #
        plot_base.basis = "var_columns"
        plot_base._on_basis_change()
        assert plot_base.groupby == "None"

    def test_var_column_changes(self, sampleid_pt15, datafiles):
        """var_column changes update selected var columns."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.viz_metrics.MetricsPlot(
            sample,
            basis="obs",
            column="array_row",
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

    def test_table_name_change_colorby(self, sampleid_pt15, datafiles):
        """Changing table_name updates colorby validity."""
        sample = preprocessed_sample(
            sampleid_pt15,
            datafiles,
            dummy_categories=True,
            dummy_copy=True,
        )
        plot_base = pl.viz_metrics.MetricsPlot(
            sample,
            basis="obs",
            column="array_row",
            colorby="cat_1",
        )
        #
        assert plot_base.colorby == "cat_1"
        #
        plot_base.table_name = "dummy"
        plot_base._on_table_name_change()
        assert plot_base.colorby == "None"


class TestMetricsPlot:
    """Tests for `pl.metrics_plot`."""

    def test_dynamic_metrics_plot_no_input(self, sampleid_pt15, datafiles):
        """Load visium sample and plot the metrics."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot = pl.metrics_plot(sample)
        assert plot is not None

    def test_dynamic_metrics_plot_sampleid_column_input(
        self, sampleid_pt15, datafiles
    ):
        """metrics_plot accepts sampleid/table/column inputs."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        #
        plot = pl.metrics_plot(
            sample,
            f"{sampleid_pt15}_rna",
            "n_genes_by_counts",
        )
        assert plot is not None
        #
        plot = pl.metrics_plot(
            sample,
            f"{sampleid_pt15}_rna",
            "CD3E",
            basis="var",
        )
        assert plot is not None

    def test_dynamic_metrics_plot_extra_options(self, sampleid_pt15, datafiles):
        """metrics_plot accepts display options like width/height."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot = pl.metrics_plot(
            sample,
            f"{sampleid_pt15}_rna",
            "n_genes_by_counts",
            width=400,
            height=400,
        )
        assert plot is not None

    def test_dynamic_metrics_plot_bar_and_init_columns_colorby(
        self, sampleid_pt15, datafiles
    ):
        """metrics_plot supports bar kind and multi-column colorby."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot = pl.metrics_plot(
            sample,
            f"{sampleid_pt15}_rna",
            column=["CD3E", "IGHE"],
            basis="var",
            kind="bar",
            colorby="columns",
        )
        assert plot is not None

    def test_violin_layout_metrics_plot(self, sampleid_pt15, datafiles):
        """Violin metrics plot renders via bokeh."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        violin = pl.metrics_plot(
            sample,
            "pt15_rna",
            ["log1p_total_counts", "n_genes_by_counts"],
            kind="violin",
            width=300,
            height=200,
        )
        plot = hv.renderer("bokeh").get_plot(violin)
        assert plot is not None

    def test_hist_layout_metrics_plot(self, sampleid_pt15, datafiles):
        """Histogram metrics plot renders via bokeh."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        histogram = pl.metrics_plot(
            sample,
            "pt15_rna",
            ["log1p_total_counts", "n_genes_by_counts"],
            kind="histogram",
            width=300,
            height=200,
        )
        plot = hv.renderer("bokeh").get_plot(histogram)
        assert plot is not None


class TestScatterPlot:
    """Tests for `pl.viz_metrics.ScatterPlot`."""

    def test_scatter_class_basic_build(self, sampleid_pt15, datafiles):
        """Basic ScatterPlot defaults and output shape."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        spl = pl.viz_metrics.ScatterPlot(sample)
        #
        assert spl.basis == "var"
        assert spl.colorby == "None"
        assert spl.var_column == "None"
        df = spl._get_data_df()
        assert df.shape == (2112, 2)
        assert spl._get_cmap_sp() == "magma"

    def test_scatter_class_init_colorby_discrete_obs_column(
        self, sampleid_pt15, datafiles
    ):
        """Discrete obs colorby yields a dict colormap."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        spl = pl.viz_metrics.ScatterPlot(sample, colorby="cat_1")
        #
        assert spl.colorby == "cat_1"
        df = spl._get_data_df()
        assert df.shape == (2112, 3)
        assert sorted(spl.colorby_groups) == [
            "Cat",
            "Dog",
            "Hamster",
            "Rabbit",
        ]
        #
        assert isinstance(spl._get_cmap_sp(df), dict)
        assert len(spl._get_cmap_sp(df)) == 4

    def test_scatter_class_init_colorby_continuous_obs_column(
        self, sampleid_pt15, datafiles
    ):
        """Continuous obs colorby yields a scalar colormap name."""
        sample = preprocessed_sample(
            sampleid_pt15, datafiles, dummy_categories=True
        )
        spl = pl.viz_metrics.ScatterPlot(sample, colorby="total_counts")
        assert spl.colorby == "total_counts"
        df = spl._get_data_df()
        assert df.shape == (2112, 3)
        assert spl._get_cmap_sp(df) == "magma"

    def test_scatter_class_init_var_columns(self, sampleid_pt15, datafiles):
        """var_columns basis is supported for scatter plots."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        spl = pl.viz_metrics.ScatterPlot(
            sample,
            colorby="n_cells_by_counts",
            basis="var_columns",
        )
        assert spl.colorby == "n_cells_by_counts"
        df = spl._get_data_df()
        assert df.shape[1] == 3
        assert spl._get_cmap_sp(df) == "magma"

    def test_scatter_class_init_colorby_var_column(
        self, sampleid_pt15, datafiles
    ):
        """var_column + var basis colorby works for gene ids."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        spl = pl.viz_metrics.ScatterPlot(
            sample,
            colorby="ENSG00000243485",
            var_column="gene_ids",
            basis="var",
        )
        #
        assert spl.colorby == "ENSG00000243485"
        df = spl._get_data_df()
        assert df.shape[1] == 3
        assert len(spl.param.colorby_groups.objects) == 0
        assert spl._get_cmap_sp(df) == "magma"
