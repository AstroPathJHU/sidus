"""Tests for the HoloViews scatter plots."""

import holoviews as hv
import numpy as np
import pytest

from sidus import plotting as pl
from sidus.plotting._hvplots import ScatterPlot
from sidus.testing import AnnDataConfig, SpatialDataConfig, create_sdata


class TestScatterPlot:
    """Tests for `viz_scatter.ScatterPlot`."""

    @pytest.fixture(autouse=True)
    def setup(self, sdata_metrics):
        """Load the bokeh backend and give ``test_rna`` a second numeric ``var`` column."""
        pl.ensure_backend()
        sdata_metrics["test_rna"].var["n_cells"] = [8.0, 6.0, 4.0]

    def test_defaults_plot_first_two_var_names_when_built(self, sdata_metrics):
        """Without options the plot shows ``X`` of the first two var names as points."""
        spl = ScatterPlot(sdata_metrics)
        graph = spl.render_graph()

        assert spl.basis == "var"
        assert spl.dimensions == ["CD3E", "CD8A"]
        assert spl.param.basis.objects == ["var", "var_columns"]
        expected = {"x": list(range(0, 24, 3)), "y": list(range(1, 24, 3))}
        assert graph.data.to_dict("list") == expected
        assert isinstance(graph, hv.Points)

    def test_categorical_colorby_colors_selected_groups_when_given(self, sdata_metrics):
        """A categorical ``colorby`` filters to selected groups yet colors every group."""
        spl = ScatterPlot(sdata_metrics, colorby="phenotype", colorby_groups=["T"])
        graph = spl.render_graph()

        assert sorted(spl.param.colorby_groups.objects) == ["B", "T", "Tumor"]
        assert graph.data["color"].tolist() == ["T"] * 4
        assert sorted(graph.opts.get().kwargs["cmap"]) == ["B", "T", "Tumor"]
        assert isinstance(graph, hv.Points)

    def test_numeric_colorby_becomes_groups_when_values_are_few(self, sdata_metrics):
        """A numeric ``colorby`` with few values colors by each value as a group."""
        spl = ScatterPlot(sdata_metrics, colorby="total_counts")
        graph = spl.render_graph()

        groups = ["10.0", "20.0", "30.0", "40.0", "50.0", "60.0", "70.0", "80.0"]
        assert spl.param.colorby_groups.objects == groups
        assert graph.data["color"].tolist() == groups
        assert list(graph.opts.get().kwargs["cmap"]) == groups

    def test_var_columns_basis_plots_numeric_var_columns_when_selected(self, sdata_metrics):
        """The ``var_columns`` basis plots numeric ``var`` columns colored by a ``var`` one."""
        spl = ScatterPlot(sdata_metrics, basis="var_columns", colorby="gene_ids")
        graph = spl.render_graph()

        assert spl.dimensions == ["mean_counts", "n_cells"]
        options = ["None", "gene_ids", "mean_counts", "feature_type", "n_cells"]
        assert spl.param.colorby.objects == options
        expected = {"x": [0.5, 1.0, 2.0], "y": [8.0, 6.0, 4.0]}
        assert graph.data[["x", "y"]].to_dict("list") == expected
        assert graph.data["color"].tolist() == ["ENSG1", "ENSG2", "ENSG3"]
        assert [d.label for d in graph.kdims] == ["Mean Counts", "N Cells"]

    def test_obsm_basis_plots_embedding_dimensions_when_selected(self, sdata_metrics):
        """An ``X_``-prefixed ``obsm`` field is a basis whose dimensions index its columns."""
        adata = sdata_metrics["test_rna"]
        adata.obsm["X_umap"] = adata.obsm["embedding"]
        spl = ScatterPlot(sdata_metrics, basis="X_umap", dimensions=[0, 1])
        graph = spl.render_graph()

        assert spl.param.basis.objects == ["var", "var_columns", "X_umap"]
        assert spl.param.x_dimension.objects == [0, 1]
        expected = {"x": list(range(0, 16, 2)), "y": list(range(1, 16, 2))}
        assert graph.data.to_dict("list") == expected
        assert [d.label for d in graph.kdims] == ["UMAP 0", "UMAP 1"]

    def test_var_column_names_dimensions_and_colorby_when_set(self, sdata_metrics):
        """With ``var_column`` set, dimensions and ``colorby`` take that column's values."""
        options = {"var_column": "gene_ids", "dimensions": ["ENSG1", "ENSG2"]}
        spl = ScatterPlot(sdata_metrics, colorby="ENSG3", **options)
        data = spl.render_graph().data

        assert spl.param.x_dimension.objects == ["ENSG1", "ENSG2", "ENSG3"]
        expected = {"x": list(range(0, 24, 3)), "y": list(range(1, 24, 3))}
        assert data[["x", "y"]].to_dict("list") == expected
        colors = [2.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 23.0]
        assert data["color"].astype(float).tolist() == colors

    @pytest.mark.xfail(
        strict=True,
        reason="uselog is reset at init and never applied to the scatter data",
    )
    def test_uselog_transforms_plotted_values_when_set(self, sdata_metrics):
        """``uselog="log1p"`` plots the natural log of one plus each value on both axes."""
        spl = ScatterPlot(sdata_metrics, uselog="log1p")
        data = spl.render_graph().data

        assert spl.uselog == "log1p"
        expected = [0.0, 1.386294, 1.945910, 2.302585, 2.564949, 2.772589, 2.944439, 3.091042]
        np.testing.assert_allclose(data["x"], expected, rtol=1e-6)

    def test_var_column_change_renames_dimensions_when_dynamic(self, sdata_metrics):
        """A dynamic ``var_column`` change names the dimensions by that column's values."""
        spl = ScatterPlot(sdata_metrics, colorby="phenotype")
        spl.render_output()
        spl.var_column = "gene_ids"

        assert spl.dimensions == ["ENSG1", "ENSG2"]

    @pytest.mark.parametrize(
        ("axis", "expected"),
        [("x_dimension", ["MS4A1", "CD8A"]), ("y_dimension", ["CD3E", "MS4A1"])],
        ids=["x", "y"],
    )
    def test_axis_change_assigns_new_list_when_dynamic(self, sdata_metrics, axis, expected):
        """An x or y dimension change assigns a new ``dimensions`` list that watchers see."""
        spl = ScatterPlot(sdata_metrics, basis="var", dimensions=["CD3E", "CD8A"])
        spl.render_output()
        before, events = spl.dimensions, []
        spl.param.watch(lambda event: events.append(event.new), "dimensions")
        setattr(spl, axis, "MS4A1")

        assert spl.dimensions == expected
        assert events == [expected]
        assert before == ["CD3E", "CD8A"]

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"dimensions": [["CD3E", "CD8A"], ["CD8A", "MS4A1"]]},
                [["CD3E", "CD8A"], ["CD8A", "MS4A1"]],
            ),
            (
                {"colorby": ["phenotype", "total_counts"]},
                [["CD3E", "CD8A", "Phenotype"], ["CD3E", "CD8A", "Total Counts"]],
            ),
            ({"table_name": ["test_rna", "dummy"]}, [["CD3E", "CD8A"], ["CD3E", "CD8A"]]),
        ],
        ids=["dimensions", "colorby", "tables"],
    )
    def test_layout_draws_each_plot_when_several_given(self, sdata_metrics, kwargs, expected):
        """Several dimension pairs, ``colorby`` columns, or tables render one plot each."""
        layout = ScatterPlot(sdata_metrics, **kwargs).render_output()

        assert isinstance(layout, hv.Layout)
        assert [[d.label for d in plot.dimensions()] for plot in layout] == expected

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, hv.Image),
            ({"colorby": "phenotype"}, hv.Overlay),
            ({"colorby": "phenotype", "colorby_groups": ["T"]}, hv.Overlay),
        ],
        ids=["uncolored", "groups", "one-group"],
    )
    def test_render_graph_rasterizes_when_over_threshold(self, kwargs, expected):
        """Above the datashader threshold the scatter renders as an aggregated raster."""
        table = AnnDataConfig(obs_cols={"phenotype": ["B"] + ["T"] * 10_001})
        sdata = create_sdata(SpatialDataConfig(count=10_002, table_config=table))
        graph = ScatterPlot(sdata, **kwargs).render_graph()

        assert isinstance(graph, expected)
        assert hv.render(graph) is not None

    def test_continuous_colorby_rasterizes_mean_when_over_threshold(self):
        """Continuous ``colorby`` has no groups; past the threshold it rasterizes its mean."""
        sdata = create_sdata(SpatialDataConfig(count=10_001))
        spl = ScatterPlot(sdata, colorby="total_counts")
        graph = spl.render_graph()

        assert not spl.param.colorby_groups.objects
        assert isinstance(graph, hv.Image)
        assert hv.render(graph) is not None
