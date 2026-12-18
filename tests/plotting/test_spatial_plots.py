"""Lifecycle tests for :mod:`sidus.plotting.spatial_plots`.

``SpatialPlot`` and ``SubPlots`` are covered for the wrapper's own delta:
request lifecycle, show orchestration, renderer-cache invalidation, and
deprecation aliases. Per-renderer drawing behavior is owned by the seams in
``tests/plotting/_spatial``.
"""

import dask
import matplotlib.pyplot as plt
import numpy as np
import pytest
from IPython.lib.pretty import pretty
from matplotlib.collections import LineCollection
from matplotlib.legend import Legend

from sidus.logging.exceptions import AxesInputError
from sidus.plotting.spatial_plots import SpatialPlot, SubPlots
from sidus.testing import SpatialDataConfig, create_sdata, refuse_compute, scaled_cs
from sidus.tools.elements._types import DataElementType
from sidus.tools.elements.dsl import shape
from sidus.utils import _spatial as sp
from sidus.utils._spatial import BBox


class TestSpatialPlotDeprecationHandling:
    """Legacy constructor inputs warn and act as their replacements."""

    @pytest.mark.parametrize("image_alias", ["images_element_id", "image_element_id"])
    def test_legacy_aliases_map_to_replacements_when_constructed(
        self, sdata_image, caplog, image_alias
    ):
        """Each legacy alias warns once and acts as its replacement, which stays silent.

        ``bb`` is read as ``(xmin, ymin, xmax, ymax)``.
        """
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=sdata_image,
                shapes_element_id="test_shapes",
                bb=(0, 0, 5, 2),
                groups={"region": ["tumor"]},
                cmap="magma",
                **{image_alias: "test_hires_image"},
            )
        expected = [
            f"'{image_alias}' is deprecated use 'images' instead.",
            "'shapes_element_id' is deprecated use 'shapes' instead.",
            "'bb' is deprecated use 'bbox' instead.",
            "'groups' is deprecated use 'where' instead.",
            "'cmap' is deprecated use 'imshow_kwargs' instead.",
        ]
        assert [caplog.text.count(message) for message in expected] == [1, 1, 1, 1, 1]
        assert viz._images.style.cmap == "magma"  # pylint: disable=protected-access
        _, ax = viz.show()
        # pylint: disable-next=protected-access
        assert viz._ehandler.element_ids == ["test_hires_image", "test_shapes"]
        assert viz.plot_context.context.bounds == BBox(ymin=0, ymax=2, xmin=0, xmax=5)
        assert len(ax.collections[0].get_paths()) == 3
        #
        caplog.clear()
        with caplog.at_level("WARNING", logger="sidus"):
            SpatialPlot(data=sdata_image, shapes="test_shapes", imshow_kwargs={"cmap": "gray"})
        assert "deprecated" not in caplog.text

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"images": "test_hires_image", "imvisible": False}, id="false"),
            pytest.param({"shapes": "test_shapes", "imvisible": True}, id="true"),
        ],
    )
    def test_adds_images_when_imvisible_and_drops_otherwise(self, sdata_image, caplog, kwargs):
        """Legacy ``imvisible`` warns once and adds or drops the images type by its value."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(data=sdata_image, **kwargs)
        assert caplog.text.count("'imvisible' is deprecated use 'elements_to_plot'") == 1
        # pylint: disable-next=protected-access
        assert (DataElementType.IMAGES in viz._element_types_to_plot) is kwargs["imvisible"]


class TestSpatialPlotRepr:
    """Printing a plot describes its elements without drawing or computing them."""

    @pytest.mark.parametrize(
        "request_kwargs",
        [{"images": "test_image"}, {"labels": "test_labels"}],
        ids=["images", "labels"],
    )
    def test_repr_builds_and_computes_nothing_when_printed(
        self, sdata_labels, image, request_kwargs
    ):
        """Printing builds no renderer and computes nothing, before or after ``show``."""
        sdata_labels.images["test_image"] = image
        viz = SpatialPlot(data=sdata_labels, **request_kwargs)
        with dask.config.set(scheduler=refuse_compute):
            pretty(viz)
        assert not viz._images.renderers  # pylint: disable=protected-access
        assert not viz._labels.renderers  # pylint: disable=protected-access
        viz.show()
        with dask.config.set(scheduler=refuse_compute):
            pretty(viz)

    def test_later_shows_and_prints_compute_nothing_when_points_shown(self, sdata, mocker):
        """Bounds and canvas facts compute once, surviving later shows, adds, and prints."""
        viz = SpatialPlot(data=sdata, points="test_points", column="genes")
        spy = mocker.spy(sp.dd, "compute")
        viz.show()
        viz.show()
        viz.add_shapes("test_shapes")
        viz.show()
        pretty(viz)
        assert spy.call_count == 2


class TestSpatialPlotRequestLifecycle:
    """Requests decide the element types drawn, and ``add_*`` extends them."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            pytest.param({}, ["images", "labels", "shapes", "points"], id="no-selector"),
            pytest.param({"elements_to_plot": ["images"]}, ["images"], id="explicit"),
        ],
    )
    def test_plots_explicit_types_or_all_by_default(self, sdata_image, kwargs, expected):
        """``elements_to_plot`` sets the drawn types; without it, every spatial type is drawn."""
        viz = SpatialPlot(data=sdata_image, **kwargs)
        assert viz._element_types_to_plot == expected  # pylint: disable=protected-access

    def test_draws_requested_types_when_requests_are_added(self, sdata_image):
        """``show`` draws only the requested types; an ``add_*`` that resolves extends them."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        handler = viz._ehandler  # pylint: disable=protected-access
        context = viz.plot_context.context
        assert viz._resolver.context is context  # pylint: disable=protected-access
        assert handler.context is context
        with pytest.raises(ValueError, match="No elements were resolved"):
            viz.add_points("absent")
        assert handler.element_ids == ["test_hires_image"]
        _, ax = viz.show()
        assert len(ax.images) == 1
        assert not ax.collections
        #
        assert viz.add_shapes("test_shapes") is viz
        assert handler.element_ids == ["test_hires_image", "test_shapes"]
        _, ax = viz.show()
        assert len(ax.images) == 1
        assert ax.collections
        #
        viz.add_image("test_lowres_image")
        assert handler.element_ids == ["test_hires_image", "test_shapes", "test_lowres_image"]

    def test_draws_image_under_labels_only_when_sample_given(self, sdata_labels, image):
        """``labels`` alone draws only its label image; a sample id adds the image under it."""
        sdata_labels.images["test_image"] = image
        _, alone_ax = SpatialPlot(data=sdata_labels, labels="test_labels").show()
        by_sample = SpatialPlot(data=sdata_labels, sampleid="test", labels="test_labels")
        _, by_sample_ax = by_sample.show()
        #
        assert [artist.get_array().shape for artist in alone_ax.images] == [(32, 32, 4)]
        shapes = [artist.get_array().shape for artist in by_sample_ax.images]
        assert shapes == [(64, 128, 3), (32, 32, 4)]

    def test_add_spares_other_layers_and_widens_extent_when_shown_again(self, sdata):
        """``add_*`` keeps other layers' renderers and held bounds; the next show widens."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        renderer = viz._shapes.renderers["test_shapes"]  # pylint: disable=protected-access
        held = viz.plot_context.context.bounds
        viz.add_points("test_points")
        viz.show()
        fresh = SpatialPlot(data=sdata, shapes="test_shapes", points="test_points")
        fresh.show()
        #
        assert viz.plot_context.context.bounds == fresh.plot_context.context.bounds
        # pylint: disable-next=protected-access
        assert viz._shapes.renderers["test_shapes"] is renderer
        assert viz._ehandler.elements[0].bounds == held  # pylint: disable=protected-access


class TestSpatialPlotShowAndContext:
    """``show`` routes its inputs to the plot context, the layers, and the extent."""

    def test_routes_kwargs_to_styles_when_constructed_and_shown(self, sdata_image):
        """Constructor kwargs reach their styles as copies; ``show`` kwargs merge over them."""
        image, shapes, points, legend = {"alpha": 0.5}, {"lw": 1.2}, {"s": 10}, {"loc": "best"}
        viz = SpatialPlot(
            data=sdata_image,
            images="test_hires_image",
            fontsize=12,
            imshow_kwargs=image,
            shapes_kwargs=shapes,
            points_kwargs=points,
            legend_kwargs=legend,
        )
        image["alpha"], shapes["lw"], points["s"], legend["loc"] = 0.1, 2.0, 99, "upper left"
        figure, ax = viz.show(
            imshow_kwargs={"interpolation": "nearest"},
            fig_kwargs={"figsize": (2, 2), "dpi": 100},
            legend_kwargs={"ncols": 2},
            axes_visible=True,
            label_color="red",
        )
        context = viz.plot_context
        assert figure is context.figure
        assert ax is context.ax
        # pylint: disable-next=protected-access
        assert viz._images.style.kwargs == {"alpha": 0.5, "interpolation": "nearest"}
        assert viz._shapes.style.kwargs["lw"] == 1.2  # pylint: disable=protected-access
        assert viz._points.style.kwargs == {"s": 10}  # pylint: disable=protected-access
        assert context.legend_style.kwargs == {"loc": "best", "ncols": 2}
        assert (tuple(context.fig_style.figsize), context.fig_style.dpi) == ((2, 2), 100)
        assert context.axes_style.axes_visible is True
        assert context.axes_style.label_color == "red"
        assert context.axes_style.fontsize_style.fontsize == 12

    def test_fontsize_and_facecolor_none_and_resets(self, sdata_image):
        """An explicit ``fontsize`` and figure ``facecolor`` of ``None`` survive later shows."""
        viz = SpatialPlot(
            data=sdata_image,
            images="test_hires_image",
            fontsize=None,
            fig_kwargs={"facecolor": None},
            imshow_kwargs={"alpha": 0.5},
            shapes_kwargs={"lw": 1.2},
            points_kwargs={"s": 10},
            legend_kwargs={"loc": "best"},
        )
        context = viz.plot_context
        assert context.axes_style.fontsize_style.fontsize is None
        assert context.fig_style.facecolor is None
        _ = viz.show(
            imshow_kwargs={"interpolation": "nearest"},
            fig_kwargs={"figsize": (2, 2), "dpi": 100},
            legend_kwargs={"ncols": 2},
            axes_visible=True,
            label_color="red",
        )
        context = viz.plot_context
        assert context.fig_style.facecolor is None
        assert context.axes_style.fontsize_style.fontsize is None
        _ = viz.show(fig_kwargs={"figsize": (3, 3)})
        context = viz.plot_context
        assert context.axes_style.fontsize_style.fontsize is None
        assert context.fig_style.facecolor is None

    def test_bbox_replaces_extent_when_shown_until_context_reset(self, sdata):
        """A ``show`` bbox replaces the extent and axes limits until ``reset_context``."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds
        #
        _, ax = viz.show(bbox=(0, 3, 0, 2))
        assert viz.plot_context.context.bounds == BBox.from_input((0, 3, 0, 2))
        assert (sorted(ax.get_xlim()), sorted(ax.get_ylim())) == ([0, 2], [0, 3])
        #
        viz.show(reset_context=True)
        assert viz.plot_context.context.bounds == resolved

    @pytest.mark.parametrize(
        ("system", "scale"), [("scaled", 10.0), ("global", 1.0)], ids=["switched", "same"]
    )
    def test_rescales_when_system_switches_and_keeps_otherwise(self, sdata, system, scale):
        """A ``show`` coordinate system becomes the plot's and rescales the extent into it."""
        scaled_cs(sdata["test_shapes"], cs="scaled", sx=10.0, sy=10.0)
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        expected = [value * scale for value in viz.plot_context.context.bounds[:4]]
        #
        viz.show(coordinate_system=system)
        assert viz.coordinate_system == system
        np.testing.assert_allclose(viz.plot_context.context.bounds[:4], expected, rtol=1e-12)

    @pytest.mark.parametrize(("facecolor", "painted"), [("red", True), (None, False)])
    def test_paints_facecolor_under_hidden_axes_when_given(self, sdata, facecolor, painted):
        """A ``facecolor`` keyword paints red behind the points on the default hidden axes."""
        figure, _ = SpatialPlot(data=sdata, points="test_points").show(facecolor=facecolor)
        figure.canvas.draw()
        rgb = np.asarray(figure.canvas.buffer_rgba())[..., :3]
        assert np.all(rgb == (255, 0, 0), axis=-1).any() == painted


class TestSpatialPlotViewportUpdates:
    """A re-show rebuilds the viewport-dependent image renderers only when they go stale."""

    @pytest.mark.parametrize(
        ("change", "kept"),
        [
            pytest.param({"fig_kwargs": {"figsize": (3, 3), "dpi": 150}}, False, id="figure"),
            pytest.param({"imshow_kwargs": {"alpha": 0.4}}, False, id="image-style"),
            pytest.param({}, True, id="plain"),
        ],
    )
    def test_rebuilds_images_when_changed_and_keeps_otherwise(self, sdata_image, change, kept):
        """Each re-show opens a figure and rebuilds images for a new viewport or style only."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        first_figure, _ = viz.show()
        first = viz._images.renderers["test_hires_image"]  # pylint: disable=protected-access
        #
        figure, _ = viz.show(**change)
        # pylint: disable-next=protected-access
        assert (viz._images.renderers["test_hires_image"] is first) is kept
        assert figure is not first_figure
        assert first_figure.number in plt.get_fignums()

    @pytest.mark.parametrize(
        ("axes", "kept"),
        [
            pytest.param({"figsize": (6, 6), "dpi": 50}, False, id="differs"),
            pytest.param({"figsize": (3, 3), "dpi": 200}, True, id="matches"),
        ],
    )
    def test_rebuilds_when_new_axes_differ_and_keeps_otherwise(self, sdata_image, axes, kept):
        """Showing on given axes opens no figure and rebuilds images for a new viewport."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz.show()
        first = viz._images.renderers["test_hires_image"]  # pylint: disable=protected-access
        _, ax = plt.subplots(**axes)
        fignums = plt.get_fignums()
        #
        viz.show(ax=ax)
        # pylint: disable-next=protected-access
        assert (viz._images.renderers["test_hires_image"] is first) is kept
        assert viz.plot_context.ax is ax
        assert plt.get_fignums() == fignums


class TestSpatialPlotShowAxesAndFigures:
    """``ax`` and ``fig_kwargs`` are exclusive; show-time legend kwargs reach the shapes."""

    def test_raises_when_constructor_gets_ax_and_fig_kwargs(self, sdata_image):
        """Constructing with both ``ax`` and ``fig_kwargs`` fails eagerly."""
        _, ax = plt.subplots()
        with pytest.raises(AxesInputError, match="cannot be applied"):
            SpatialPlot(data=sdata_image, ax=ax, fig_kwargs={"figsize": (3, 3)})

    def test_raises_without_changing_axes_when_show_gets_ax_and_fig_kwargs(self, sdata_image):
        """``show`` rejects ``ax`` with ``fig_kwargs`` and keeps the plot's axes."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        original_ax = viz.plot_context.ax
        _, ax = plt.subplots()
        with pytest.raises(AxesInputError, match="cannot be applied"):
            viz.show(ax=ax, fig_kwargs={"figsize": (3, 3)})
        assert viz.plot_context.ax is original_ax

    def test_updates_shapes_legend_when_show_receives_legend_kwargs(self, sdata):
        """``show`` legend kwargs reach the shapes layer and draw its legend."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes", column="phenotype")
        _, ax = viz.show()
        assert ax.get_legend() is None
        #
        _, ax = viz.show(legend_kwargs={"legend": True, "loc": "upper left"})
        # pylint: disable-next=protected-access
        assert ax.get_legend()._loc == Legend.codes["upper left"]


class TestSpatialPlotShowWithPointsShapes:
    """``show`` draws points and shapes through the styles its inputs resolve."""

    def test_shades_points_with_user_alpha_when_points_shown(self, sdata):
        """``show`` shades points into one image whose style carries the user alpha."""
        viz = SpatialPlot(data=sdata, points="test_points", points_kwargs={"alpha": 1})
        _, ax = viz.show()
        assert len(ax.images) == 1
        assert (ax.images[0].get_array()[..., 3] > 0).any()
        # pylint: disable-next=protected-access
        assert viz._points.renderers["test_points"].style.alpha == 255

    @pytest.mark.parametrize(
        ("backend", "n_images", "n_fills"),
        [("geopandas", 1, 1), ("datashader", 2, 0)],
        ids=["geopandas", "datashader"],
    )
    def test_draws_image_and_shapes_when_scale_set_on_plot(
        self, sdata_image, backend, n_images, n_fills
    ):
        """A plot-level ``scale`` reaches the image alone, so the shapes beside it draw."""
        request = {"images": "test_hires_image", "shapes": "test_shapes", "scale": 0}
        viz = SpatialPlot(sdata_image, shapes_kwargs={"backend": backend}, **request)
        _, ax = viz.show()
        fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
        assert (len(ax.images), len(fills)) == (n_images, n_fills)

    @pytest.mark.parametrize(
        ("backend", "image_zorders", "fill_zorders"),
        [("geopandas", [0, 0.25, 0.75], {0.5}), ("datashader", [0, 0.25, 0.5, 0.75], set())],
        ids=["geopandas", "datashader"],
    )
    def test_paints_each_type_over_the_last_when_zorder_defaults(
        self, sdata_labels, image, backend, image_zorders, fill_zorders
    ):
        """Points paint over shapes, shapes over label images, label images over images.

        Rasters are drawn in type order, so ``ax.images`` lists the image, the label image,
        the datashader shapes when drawn, then the points.
        """
        sdata_labels.images["test_image"] = image
        viz = SpatialPlot(sdata_labels, sampleid="test", shapes_kwargs={"backend": backend})
        _, ax = viz.show()
        assert [artist.get_zorder() for artist in ax.images] == image_zorders
        assert {artist.get_zorder() for artist in ax.collections} == fill_zorders

    def test_moves_a_layer_or_an_element_when_given_a_zorder(self, sdata):
        """A layer mapping's ``zorder`` moves the layer; a request's moves its element."""
        shapes = shape("test_shapes", zorder=0.9)
        viz = SpatialPlot(
            sdata, shapes=shapes, points="test_points", points_kwargs={"zorder": 0.1}
        )
        _, ax = viz.show()
        assert [artist.get_zorder() for artist in ax.images] == [0.1]
        assert {artist.get_zorder() for artist in ax.collections} == {0.9}

    @pytest.mark.parametrize("legend_kwargs", [{}, {"legend": True}], ids=["plain", "legend"])
    def test_shades_shapes_without_legend_when_datashader(self, sdata, legend_kwargs):
        """Datashader shades the shapes into one image and drops a requested legend."""
        shapes_kwargs = {"backend": "datashader"}
        viz = SpatialPlot(sdata, shapes="test_shapes", shapes_kwargs=shapes_kwargs)
        _, ax = viz.show(legend_kwargs=legend_kwargs)
        assert len(ax.images) == 1
        assert (ax.images[0].get_array()[..., 3] > 0).any()
        assert ax.get_legend() is None

    def test_draws_legend_from_geopandas_when_layer_mixes_backends(self):
        """A legend request reaches both backends; geopandas draws it, datashader drops it."""
        sdata = create_sdata(SpatialDataConfig(with_annotation=True))
        shapes = ["test_shapes", "test_annotations"]
        shapes_kwargs = {"cells_kwargs": {"backend": "datashader"}}
        viz = SpatialPlot(sdata, shapes=shapes, shapes_kwargs=shapes_kwargs)
        _, ax = viz.show(legend_kwargs={"legend": True})
        fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
        assert (len(ax.images), len(fills)) == (1, 1)
        assert ax.get_legend() is not None

    @pytest.mark.parametrize(
        ("backend", "key", "error"),
        [("datashader", "lw", TypeError), ("geopandas", "how", AttributeError)],
        ids=["lw-on-datashader", "how-on-geopandas"],
    )
    def test_raises_when_layer_gets_other_backends_key(self, sdata, backend, key, error):
        """A key the drawing backend does not take reaches that backend, which rejects it."""
        shapes_kwargs = {"backend": backend, key: 0.5}
        viz = SpatialPlot(sdata, shapes="test_shapes", shapes_kwargs=shapes_kwargs)
        with pytest.raises(error, match=f"unexpected keyword argument '{key}'"):
            viz.show()

    def test_draws_cells_and_annotations_when_only_cells_have_mapping(self):
        """A mapping for cells alone leaves the annotations beside them drawable."""
        sdata = create_sdata(SpatialDataConfig(with_annotation=True))
        shapes = ["test_shapes", "test_annotations"]
        shapes_kwargs = {"cells_kwargs": {"cmap": "magma"}}
        _, ax = SpatialPlot(sdata, shapes=shapes, shapes_kwargs=shapes_kwargs).show()
        fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
        assert len(fills) == 2

    def test_draws_the_shapes_when_they_are_colored_by_a_table_label(self, sdata):
        """A joined frame keeps the transform the renderer needs, so a table label colors."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes", column="total_counts")
        _, ax = viz.show()
        fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
        assert sum(len(c.get_paths()) for c in fills) == 4

    def test_show_kwargs_merge_over_style_when_column_set_earlier(self, sdata):
        """``show`` shapes kwargs merge over a column set through ``update_shapes_style``."""
        shapes = sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        assert viz.update_shapes_style(column="score") is viz
        #
        viz.show(shapes_kwargs={"scheme": "quantiles", "k": 2})
        style = viz._shapes.renderers["test_shapes"].style  # pylint: disable=protected-access
        assert style.resolved_column == "score"
        assert list(style.bin_edges) == [1.5, 3.0]


class TestSubPlots:
    """SubPlots lays plots out on one figure's grid."""

    def test_grids_plots_by_columns_when_some_were_shown(self, sdata_image):
        """Plots, shown before or not, are redrawn row by row into ``columns`` columns."""
        plots = [SpatialPlot(data=sdata_image, images="test_hires_image") for _ in range(3)]
        plots[0].show()
        #
        sub = SubPlots(*plots, columns=2)
        axes = [plot.plot_context.ax for plot in plots]
        assert [ax.figure for ax in axes] == [sub.fig] * 3
        expected = [(2, 2, 0, 0), (2, 2, 1, 1), (2, 2, 2, 2)]
        assert [ax.get_subplotspec().get_geometry() for ax in axes] == expected

    def test_raises_when_columns_not_positive(self, sdata_image):
        """Non-positive columns raise instead of failing obscurely."""
        p = SpatialPlot(data=sdata_image, images="test_hires_image")
        with pytest.raises(ValueError, match="columns"):
            SubPlots(p, columns=0)
