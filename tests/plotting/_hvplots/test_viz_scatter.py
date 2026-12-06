"""Tests for the HoloViews scatter plots."""

import holoviews as hv
import numpy as np
import pytest

from sidus import plotting as pl
from sidus.plotting._hvplots import ScatterPlot
from sidus.shared._constants.plotconst import PlotOptions
from sidus.testing import SpatialDataConfig, create_sdata


class TestScatterPlot:
    """Tests for `viz_scatter.ScatterPlot`."""

    @pytest.fixture(autouse=True)
    def setup(self, sdata_metrics):
        """Load the bokeh backend and give ``test_rna`` a second numeric ``var`` column."""
        pl.ensure_backend()
        sdata_metrics["test_rna"].var["n_cells"] = [8.0, 6.0, 4.0]

    def test_defaults_plot_first_two_var_names_when_built(self, sdata_metrics):
        """Without options the plot shows ``X`` of the first two var names, uncolored."""
        spl = ScatterPlot(sdata_metrics)
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert (spl.basis, spl.colorby, spl.var_column) == ("var", "None", "None")
        assert spl.dimensions == ["CD3E", "CD8A"]
        assert spl.param.basis.objects == ["var", "var_columns"]
        assert df.to_dict("list") == {"x": list(range(0, 24, 3)), "y": list(range(1, 24, 3))}
        assert spl._get_cmap_sp() == "magma"  # pylint: disable=protected-access
        assert isinstance(spl.render_graph(), hv.Points)

    @pytest.mark.parametrize(
        ("groups", "expected"),
        [(None, ["T", "B", "T", "Tumor", "B", "T", "Tumor", "T"]), (["T"], ["T"] * 4)],
        ids=["all-groups", "one-group"],
    )
    def test_categorical_colorby_colors_selected_groups_when_given(
        self, sdata_metrics, groups, expected
    ):
        """A categorical ``colorby`` offers its groups and keeps only the selected rows."""
        spl = ScatterPlot(sdata_metrics, colorby="phenotype", colorby_groups=groups)
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert sorted(spl.param.colorby_groups.objects) == ["B", "T", "Tumor"]
        assert df["color"].tolist() == expected
        # pylint: disable-next=protected-access
        assert sorted(spl._get_cmap_sp(df)) == ["B", "T", "Tumor"]
        assert isinstance(spl.render_graph(), hv.Points)

    @pytest.mark.parametrize(
        ("count", "n_groups", "cmap_type"),
        [(19, 19, dict), (20, 0, str)],
        ids=["discrete", "continuous"],
    )
    def test_numeric_colorby_continuous_when_twenty_values(self, count, n_groups, cmap_type):
        """A numeric ``colorby`` with fewer than 20 values is grouped, otherwise continuous."""
        spl = ScatterPlot(create_sdata(SpatialDataConfig(count=count)), colorby="total_counts")
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert len(spl.param.colorby_groups.objects) == n_groups
        assert df.shape == (count, 3)
        assert isinstance(spl._get_cmap_sp(df), cmap_type)  # pylint: disable=protected-access

    def test_var_columns_basis_plots_numeric_var_columns_when_selected(self, sdata_metrics):
        """The ``var_columns`` basis plots numeric ``var`` columns colored by a ``var`` one."""
        spl = ScatterPlot(sdata_metrics, basis="var_columns", colorby="gene_ids")
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert spl.dimensions == ["mean_counts", "n_cells"]
        options = ["None", "gene_ids", "mean_counts", "feature_type", "n_cells"]
        assert spl.param.colorby.objects == options
        assert df[["x", "y"]].to_dict("list") == {"x": [0.5, 1.0, 2.0], "y": [8.0, 6.0, 4.0]}
        assert df["color"].tolist() == ["ENSG1", "ENSG2", "ENSG3"]
        assert [d.label for d in spl.render_graph().kdims] == ["Mean Counts", "N Cells"]

    def test_var_columns_basis_plots_column_against_itself_when_only_one(self, sdata_metrics):
        """With one numeric ``var`` column, the ``var_columns`` basis plots it on both axes."""
        del sdata_metrics["test_rna"].var["n_cells"]
        spl = ScatterPlot(sdata_metrics, basis="var_columns")
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert spl.dimensions == ["mean_counts", "mean_counts"]
        assert df.to_dict("list") == {"x": [0.5, 1.0, 2.0], "y": [0.5, 1.0, 2.0]}

    def test_obsm_basis_plots_embedding_dimensions_when_selected(self, sdata_metrics):
        """An ``X_``-prefixed ``obsm`` field is a basis whose dimensions index its columns."""
        adata = sdata_metrics["test_rna"]
        adata.obsm["X_umap"] = adata.obsm["embedding"]
        spl = ScatterPlot(sdata_metrics, basis="X_umap", dimensions=[0, 1])
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert spl.param.basis.objects == ["var", "var_columns", "X_umap"]
        assert spl.param.x_dimension.objects == [0, 1]
        assert df.to_dict("list") == {"x": list(range(0, 16, 2)), "y": list(range(1, 16, 2))}
        assert [d.label for d in spl.render_graph().kdims] == ["UMAP 0", "UMAP 1"]

    def test_var_column_names_dimensions_and_colorby_when_set(self, sdata_metrics):
        """With ``var_column`` set, dimensions and ``colorby`` take that column's values."""
        spl = ScatterPlot(
            sdata_metrics,
            var_column="gene_ids",
            dimensions=["ENSG1", "ENSG2"],
            colorby="ENSG3",
        )
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert spl.param.x_dimension.objects == ["ENSG1", "ENSG2", "ENSG3"]
        expected = {"x": list(range(0, 24, 3)), "y": list(range(1, 24, 3))}
        assert df[["x", "y"]].to_dict("list") == expected
        assert df["color"].astype(float).tolist() == list(map(float, range(2, 24, 3)))

    @pytest.mark.xfail(
        strict=True,
        reason="uselog is reset at init and never applied to the scatter data",
    )
    def test_uselog_transforms_plotted_values_when_set(self, sdata_metrics):
        """``uselog="log1p"`` plots the natural log of one plus each value on both axes."""
        spl = ScatterPlot(sdata_metrics, uselog="log1p")
        df = spl._get_data_df()  # pylint: disable=protected-access

        assert spl.uselog == "log1p"
        np.testing.assert_allclose(df["x"], np.log1p(np.arange(0, 24, 3)), rtol=1e-12)

    @pytest.mark.parametrize(
        ("name", "value", "attr", "expected"),
        [
            ("basis", "var_columns", "dimensions", ["mean_counts", "n_cells"]),
            ("var_column", "gene_ids", "dimensions", ["ENSG1", "ENSG2"]),
            ("colorby", "array_row", "colorby_groups", ["0", "1", "2", "3"]),
            ("table_name", "dummy", "colorby", "None"),
        ],
        ids=["basis", "var-column", "colorby", "table-name"],
    )
    def test_widget_change_updates_dependents_when_dynamic(
        self, sdata_metrics, name, value, attr, expected
    ):
        """After a dynamic render, a widget change refreshes the options that depend on it."""
        spl = ScatterPlot(sdata_metrics, colorby="phenotype")
        spl.render_output()
        setattr(spl, name, value)

        assert getattr(spl, attr) == expected
        assert spl._nrenders == 1  # pylint: disable=protected-access

    @pytest.mark.parametrize(
        ("dimension", "expected"),
        [("x_dimension", ["MS4A1", "CD8A"]), ("y_dimension", ["CD3E", "MS4A1"])],
        ids=["x", "y"],
    )
    def test_dimension_change_assigns_new_dimensions_when_dynamic(
        self, sdata_metrics, dimension, expected
    ):
        """An x or y dimension change assigns a new ``dimensions`` list that watchers see."""
        spl = ScatterPlot(sdata_metrics, basis="var", dimensions=["CD3E", "CD8A"])
        spl.render_output()
        before, events = spl.dimensions, []
        spl.param.watch(lambda event: events.append(event.new), "dimensions")
        setattr(spl, dimension, "MS4A1")

        assert spl.dimensions == expected
        assert events == [expected]
        assert before == ["CD3E", "CD8A"]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dimensions": [["CD3E", "CD8A"], ["CD8A", "MS4A1"]]},
            {"colorby": ["phenotype", "total_counts"]},
            {"table_name": ["test_rna", "dummy"]},
        ],
        ids=["dimensions", "colorby", "tables"],
    )
    def test_render_output_lays_out_each_plot_when_given_several(self, sdata_metrics, kwargs):
        """Several dimension pairs, ``colorby`` columns, or tables render one plot each."""
        layout = ScatterPlot(sdata_metrics, **kwargs).render_output()

        assert isinstance(layout, hv.Layout)
        assert [type(plot) for plot in layout] == [hv.Points, hv.Points]

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, hv.Image),
            ({"colorby": "phenotype"}, hv.Overlay),
            ({"colorby": "phenotype", "colorby_groups": ["T"]}, hv.Overlay),
        ],
        ids=["uncolored", "groups", "one-group"],
    )
    def test_render_graph_rasterizes_when_over_threshold(
        self, sdata_metrics, monkeypatch, kwargs, expected
    ):
        """Above the datashader threshold the scatter renders as an aggregated raster."""
        monkeypatch.setattr(PlotOptions, "DATASHADER_THRESHOLD", 2)
        graph = ScatterPlot(sdata_metrics, **kwargs).render_graph()

        assert isinstance(graph, expected)
        assert hv.render(graph) is not None

    def test_continuous_colorby_rasterizes_mean_when_over_threshold(self, monkeypatch):
        """Above the threshold a continuous ``colorby`` aggregates to its mean per pixel."""
        monkeypatch.setattr(PlotOptions, "DATASHADER_THRESHOLD", 2)
        sdata = create_sdata(SpatialDataConfig(count=20))
        graph = ScatterPlot(sdata, colorby="total_counts").render_graph()

        assert isinstance(graph, hv.Image)
        assert hv.render(graph) is not None
