"""
tests for base classes for plotting
"""

import pytest
from spatialdata import SpatialData

from sidus import plotting as pl

from .._helpers_tests import preprocessed_sample


class TestHVSDataPlotBase:
    """Tests for `pl.hv_base.HVSDataPlotBase`."""

    def test_basic_build(self, sampleid_pt15, datafiles):
        """Basic construction and defaults are set correctly."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.hv_base.HVSDataPlotBase(sample)
        #
        assert plot_base.table_name == f"{sampleid_pt15}_rna"
        assert plot_base.kind == "base"
        assert plot_base.column.value == [None]
        assert plot_base.plot_options == {"framewise": True}
        #
        with pytest.raises(
            ValueError, match=r"SpatialData object must contain*"
        ):
            pl.hv_base.HVSDataPlotBase(SpatialData())

    def test_column(self, sampleid_pt15, datafiles):
        """Column attribute updates based on `colorby` and assignments."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.hv_base.HVSDataPlotBase(sample)
        #
        # check default column value
        assert plot_base.column.value == [None]
        assert plot_base.column.max_items == 1
        #
        # check that column updates with colorby columns
        plot_base.colorby = "columns"
        assert plot_base.colorby == "columns"
        assert plot_base.column.max_items == 10
        plot_base.colorby = "other"
        assert plot_base.column.max_items == 1
        #
        # update column value
        plot_base.column.value = ["n_genes_by_counts"]
        assert plot_base.column.value[0] == "n_genes_by_counts"
        plot_base.column.value = ["n_genes_by_counts", "CD3E"]
        assert plot_base.column.value[0] == "n_genes_by_counts"
        assert plot_base.column.value[1] == "CD3E"
        assert plot_base.column_value == plot_base.column.value

    def test_column_inputs(self, sampleid_pt15, datafiles):
        """Column inputs accept str/list/dict and reject invalid types."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.hv_base.HVSDataPlotBase(
            sample,
            column="n_genes_by_counts",
        )
        assert plot_base.column.value[0] == "n_genes_by_counts"
        # list
        multi_columns = ["n_genes_by_counts", "CD3E"]
        plot_base = pl.hv_base.HVSDataPlotBase(
            sample,
            column=multi_columns,
            colorby="columns",
        )
        assert plot_base.column.value == multi_columns
        plot_base = pl.hv_base.HVSDataPlotBase(sample, column=multi_columns)
        assert plot_base.column.value[0] == multi_columns[0]
        assert plot_base.columns == multi_columns
        # dictionary
        plot_base = pl.hv_base.HVSDataPlotBase(
            sample,
            kind="violin",
            column={"thing": multi_columns},
            colorby="columns",
        )
        assert plot_base.column.value == multi_columns
        assert plot_base.column_id == "thing"
        with pytest.raises(
            ValueError, match=r"Passing a list of `columns` with*"
        ):
            pl.hv_base.HVSDataPlotBase(sample, column={"thing": multi_columns})
        # numeric
        with pytest.raises(
            TypeError, match=r"column must be a string, list or dict"
        ):
            pl.hv_base.HVSDataPlotBase(sample, column=123)

    def test_grouping_inputs(self, sampleid_pt15, datafiles):
        """groupby_groups input is normalized to list form."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.hv_base.HVSDataPlotBase(sample)
        assert plot_base.groupby_groups == ["All"]
        plot_base = pl.hv_base.HVSDataPlotBase(sample, groupby_groups="All")
        assert plot_base.groupby_groups == ["All"]
        plot_base = pl.hv_base.HVSDataPlotBase(
            sample,
            groupby_groups=["All", "CD3E", "CD8"],
        )
        assert plot_base.groupby_groups == ["All", "CD3E", "CD8"]

    def test_update_column_options(self, sampleid_pt15, datafiles):
        """Column option helpers surface expected obs/var keys."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        plot_base = pl.hv_base.HVSDataPlotBase(sample)
        # pylint: disable=protected-access
        plot_base._on_table_name_change()
        #
        # update obs column options
        assert all(
            x in plot_base._update_obs_column_options()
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
        #
        # update var column options
        assert plot_base._update_var_column_options()[:5] == [
            "MIR1302-2HG",
            "FAM138A",
            "OR4F5",
            "AL627309.1",
            "AL627309.3",
        ]
        plot_base.var_column = "gene_ids"
        assert plot_base._update_var_column_options()[:5] == [
            "ENSG00000243485",
            "ENSG00000237613",
            "ENSG00000186092",
            "ENSG00000238009",
            "ENSG00000239945",
        ]
        #
        # update var columns column options
        assert all(
            x in plot_base._update_var_columns_column_options()
            for x in [
                "n_cells_by_counts",
                "mean_counts",
                "log1p_mean_counts",
                "pct_dropout_by_counts",
                "total_counts",
            ]
        )
        #
        # get grouping options
        assert plot_base._get_grouping_options("spot_id")[:5] == [
            "0",
            "1",
            "2",
            "3",
            "4",
        ]
