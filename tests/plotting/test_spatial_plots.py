# pylint: disable=protected-access
"""Lifecycle tests for :mod:`sidus.plotting.spatial_plots`.

``SpatialPlot`` and ``SubPlots`` are covered for the wrapper's own delta:
request lifecycle, show orchestration, renderer-cache invalidation, and
deprecation aliases. Per-renderer drawing behavior is owned by the seams in
``tests/plotting/_spatial``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from IPython.lib.pretty import pretty
from matplotlib.collections import LineCollection
from matplotlib.legend import Legend
from spatialdata.models import ShapesModel

from sidus.plotting._spatial._shapes_styles import AnnoGeomsStyle
from sidus.plotting._spatial._utils import _check_imvisible_deprecation
from sidus.plotting.spatial_plots import SpatialPlot, SubPlots
from sidus.testing import SpatialDataConfig, create_sdata, scaled_cs
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.handlers._labels import LabelsHandler
from sidus.utils import _spatial as sp
from sidus.utils._spatial import BBox


class TestSpatialPlotDeprecationHandling:
    """Deprecation handling coverage for legacy input aliases."""

    def test_map_legacy_inputs_for_wrapper_compatibility(self, sdata_image, caplog):
        """Keep legacy ctor aliases working for existing wrappers."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=sdata_image,
                images_element_id="test_hires_image",
                shapes_element_id="test_shapes",
                bb=(1, 2, 3, 4),
            )
        assert "'images_element_id' is deprecated use 'images' instead." in caplog.text
        assert "'shapes_element_id' is deprecated use 'shapes' instead." in caplog.text
        assert "'bb' is deprecated use 'bbox' instead." in caplog.text
        #
        viz.show()
        assert "test_hires_image" in viz._ehandler.images.element_ids()
        assert "test_shapes" in viz._ehandler.shapes.element_ids()
        #
        assert viz._ehandler.context.bounds == BBox.from_input((1, 2, 3, 4))

    @pytest.mark.parametrize(
        ("legacy_kwarg", "value"),
        [
            pytest.param("cmap", "magma", id="cmap"),
            pytest.param("ctransform", None, id="ctransform"),
            pytest.param("ctransform_kwargs", {"a": 1}, id="ctransform-kwargs"),
        ],
    )
    def test_maps_legacy_image_aliases_onto_image_style(
        self, sdata_image, caplog, legacy_kwarg, value
    ):
        """Each deprecated image kwarg lands on the image style attribute it names."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=sdata_image,
                images="test_hires_image",
                **{legacy_kwarg: value},
            )
        assert f"'{legacy_kwarg}' is deprecated use 'imshow_kwargs' instead." in caplog.text
        assert getattr(viz._images.style, legacy_kwarg) == value

    def test_map_legacy_imvisible_alias_to_image_style(self, sdata_image, caplog):
        """Map deprecated imvisible input onto image visibility style."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=sdata_image,
                images="test_hires_image",
                imvisible=False,
            )
        assert "'imvisible' is deprecated use 'elements_to_plot' instead." in caplog.text
        assert DataElementType.IMAGES not in viz._element_types_to_plot

    def test_check_imvisible_deprecation_does_not_mutate_input_list(self):
        """Adding the deprecated image type back should return a new list, not mutate the input."""
        original = [DataElementType.SHAPES]
        result = _check_imvisible_deprecation(imvisible=True, elements_to_plot=original)
        assert original == [DataElementType.SHAPES]
        assert result == [DataElementType.SHAPES, DataElementType.IMAGES]


class TestSpatialPlotRequestLifecycle:
    """Request orchestration coverage."""

    def test_resolve_lifecycle(self, sdata_image):
        """Resolve should reuse the same handler until requests change.

        Adding a request should clear cached handler and re-resolve later.
        """
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        # constructor only selects the proper element.
        assert "test_lowres_image" not in viz._ehandler.images.element_ids()
        out = viz.add_image("test_lowres_image")
        assert out is viz
        assert "test_lowres_image" in viz._ehandler.images.element_ids()
        assert viz._resolver.context is viz.plot_context.context
        assert viz._ehandler.context is viz.plot_context.context

    def test_failed_add_leaves_the_plot_usable(self, sdata_image):
        """A request that resolves nothing does not change the plot's state."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        #
        with pytest.raises(ValueError, match="No elements were resolved"):
            viz.add_points("absent")
        #
        assert DataElementType.POINTS not in viz._element_types_to_plot
        assert viz._ehandler.element_ids == ["test_hires_image"]
        viz.show()

    def test_call_show_selects_elements_to_plot_and_can_be_added_to(self, sdata_image, mocker):
        """Adding a request should add that element type to rendered types."""
        viz = SpatialPlot(
            data=sdata_image,
            images="test_hires_image",
            elements_to_plot=[DataElementType.IMAGES],
        )
        images_show = mocker.patch.object(viz._images, "show")
        labels_show = mocker.patch.object(viz._labels, "show")
        shapes_show = mocker.patch.object(viz._shapes, "show")
        points_show = mocker.patch.object(viz._points, "show")
        #
        viz.show()
        #
        images_show.assert_called_once()
        labels_show.assert_not_called()
        shapes_show.assert_not_called()
        points_show.assert_not_called()
        #
        viz.add_shapes("test_shapes")
        assert DataElementType.SHAPES in viz._element_types_to_plot
        viz.show()
        #
        assert images_show.call_count == 2
        shapes_show.assert_called_once()
        labels_show.assert_not_called()
        points_show.assert_not_called()

    def test_build_properties_with_copied_kwarg_mappings(self, sdata_image):
        """Plot context stores mutable kwargs as copied mappings."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        imshow_kwargs = {"alpha": 0.5}
        shapes_kwargs = {"lw": 1.2}
        points_kwargs = {"s": 10}
        legend_kwargs = {"loc": "best"}
        #
        viz = SpatialPlot(
            data=sdata_image,
            images="test_hires_image",
            imshow_kwargs=imshow_kwargs,
            shapes_kwargs=shapes_kwargs,
            points_kwargs=points_kwargs,
            legend_kwargs=legend_kwargs,
        )
        #
        assert viz.plot_context.axes_style.axes_visible is False
        assert viz.plot_context.legend_style.kwargs["loc"] == legend_kwargs["loc"]
        assert viz._images.style.kwargs["alpha"] == imshow_kwargs["alpha"]
        assert viz._shapes.style.kwargs["lw"] == shapes_kwargs["lw"]
        assert viz._points.style.kwargs["s"] == points_kwargs["s"]
        #
        imshow_kwargs["alpha"] = 0.1
        shapes_kwargs["lw"] = 2.0
        points_kwargs["s"] = 99
        legend_kwargs["loc"] = "upper left"
        #
        assert viz._images.style.kwargs["alpha"] == 0.5
        assert viz._shapes.style.kwargs["lw"] == 1.2
        assert viz._points.style.kwargs["s"] == 10
        assert viz.plot_context.legend_style.kwargs["loc"] == "best"

    def test_defaults_element_types_to_all_spatial_types_when_no_selector_given(
        self, sdata_image
    ):
        """No element selector should default to every spatial type as a real list."""
        viz = SpatialPlot(data=sdata_image)
        assert viz._element_types_to_plot == [
            DataElementType.IMAGES,
            DataElementType.LABELS,
            DataElementType.SHAPES,
            DataElementType.POINTS,
        ]


class TestSpatialPlotShowAndContext:
    """Show orchestration and coordinate-system behavior."""

    def test_bounds_lifecycle_for_constructor_and_added_types(self, sdata_image):
        """The first resolve sets bounds to the one object and the bounds updates when added."""
        viz = SpatialPlot(data=sdata_image, shapes="test_shapes")
        viz.show()
        expected_xmax = sdata_image["test_shapes"].total_bounds[2]
        assert viz.plot_context.context.bounds.xmax == pytest.approx(expected_xmax)
        #
        viz.add_points("test_points")
        assert DataElementType.POINTS in viz._element_types_to_plot
        viz.show()
        bbox = viz.plot_context.context.bounds
        shapes_bounds = sdata_image["test_shapes"].total_bounds
        points_x = sdata_image["test_points"]["x"].compute()
        points_y = sdata_image["test_points"]["y"].compute()
        #
        assert bbox.xmin == pytest.approx(min(shapes_bounds[0], points_x.min()))
        assert bbox.xmax == pytest.approx(max(shapes_bounds[2], points_x.max()))
        assert bbox.ymin == pytest.approx(min(shapes_bounds[1], points_y.min()))
        assert bbox.ymax == pytest.approx(max(shapes_bounds[3], points_y.max()))

    def test_return_coordinate_system_after_resolve(self, sdata_image):
        """Coordinate system property should read from resolved handler."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz._resolve()
        assert viz.coordinate_system == "global"

    def test_render_smoke_show_with_image_layer(self, multichannel_images_1_3_4):
        """Show should run headlessly and draw an image."""
        viz = SpatialPlot(
            data=create_sdata(SpatialDataConfig(image=multichannel_images_1_3_4)),
            images="test_hires_image",
        )
        viz.show()
        assert viz.plot_context.ax is not None
        assert len(viz.plot_context.ax.images) >= 1

    def test_draws_label_image_when_plot_selects_labels_only(self, sdata_labels):
        """A labels-only plot draws its label image as RGBA with no image selected."""
        viz = SpatialPlot(data=sdata_labels, labels="test_labels")
        #
        _, ax = viz.show()
        #
        assert [artist.get_array().shape for artist in ax.images] == [(32, 32, 4)]

    def test_draws_image_under_labels_when_requested_by_sample(self, sdata_labels, image):
        """A sample id with ``labels`` alone draws the image, then the label image over it."""
        sdata_labels.images["test_image"] = image
        viz = SpatialPlot(data=sdata_labels, sampleid="test", labels="test_labels")
        #
        _, ax = viz.show()
        #
        shapes = [artist.get_array().shape for artist in ax.images]
        assert shapes == [(64, 128, 3), (32, 32, 4)]

    def test_show_updates_base_styles_from_kwargs(self, sdata_image):
        """Show should update plot context and layer base styles."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image", fontsize=12)
        #
        figure, ax = viz.show(
            imshow_kwargs={"alpha": 0.4},
            fig_kwargs={"figsize": (2, 2), "dpi": 100},
            legend_kwargs={"loc": "upper left"},
            axes_visible=True,
            label_color="red",
        )
        #
        assert figure is viz.plot_context.figure
        assert ax is viz.plot_context.ax
        assert viz._images.style.kwargs["alpha"] == 0.4
        assert tuple(viz.plot_context.fig_style.figsize) == (2, 2)
        assert viz.plot_context.fig_style.dpi == 100
        assert viz.plot_context.legend_style.kwargs["loc"] == "upper left"
        assert viz.plot_context.axes_style.axes_visible is True
        assert viz.plot_context.axes_style.label_color == "red"
        assert viz.plot_context.axes_style.fontsize_style.fontsize == 12

    def test_repeated_show_resets_axes_and_applies_figure_kwargs(self, sdata_image):
        """Repeated show calls should recreate axes for new figure settings."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        #
        first_figure, first_ax = viz.show(fig_kwargs={"figsize": (2, 2), "dpi": 100})
        second_figure, second_ax = viz.show(fig_kwargs={"figsize": (3, 3), "dpi": 150})
        #
        assert second_figure is not first_figure
        assert second_ax is not first_ax
        assert tuple(viz.plot_context.fig_style.figsize) == (3, 3)
        assert viz.plot_context.fig_style.dpi == 150


class TestSpatialPlotViewportUpdates:
    """Show orchestration coverage for viewport-dependent renderers."""

    def test_show_clears_viewport_dependent_renderers_for_figure_changes(
        self, sdata_image, mocker
    ):
        """Changing figure size or DPI should clear image/label renderers."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz.show()
        images_clear = mocker.spy(viz._images, "clear_renderers")
        labels_clear = mocker.spy(viz._labels, "clear_renderers")
        #
        viz.show(fig_kwargs={"figsize": (3, 3), "dpi": 150})
        #
        images_clear.assert_called_once()
        labels_clear.assert_called_once()

    def test_show_clears_layer_renderers_for_layer_style_changes(self, sdata_image, mocker):
        """Changing layer style kwargs should clear that layer's renderers."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz.show()
        images_clear = mocker.spy(viz._images, "clear_renderers")
        #
        viz.show(imshow_kwargs={"alpha": 0.4})
        #
        images_clear.assert_called_once()
        assert viz._images.style.kwargs["alpha"] == 0.4

    def test_show_clears_viewport_renderers_when_external_axes_differ(
        self, sdata_image, mocker
    ):
        """An external axes with a new viewport should clear image/label renderers."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz.show()
        images_clear = mocker.spy(viz._images, "clear_renderers")
        labels_clear = mocker.spy(viz._labels, "clear_renderers")
        #
        _, ax = plt.subplots(figsize=(6, 6), dpi=50)
        viz.show(ax=ax)
        #
        images_clear.assert_called_once()
        labels_clear.assert_called_once()

    def test_show_keeps_viewport_renderers_when_external_axes_match(self, sdata_image, mocker):
        """An external axes matching the current viewport should keep renderer caches."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        #
        viz.show()
        first = viz._images.renderers["test_hires_image"]
        images_clear = mocker.spy(viz._images, "clear_renderers")
        #
        viz.show()
        assert viz._images.renderers["test_hires_image"] is first
        images_clear.assert_not_called()
        #
        _, ax = plt.subplots(figsize=(3, 3), dpi=200)
        viz.show(ax=ax)
        images_clear.assert_not_called()

    def test_does_not_rebuild_renderers_when_added_element_is_not_the_same(self, sdata_image):
        """An add_* for a different element does not trigger a build on a different element."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz.show()
        first = viz._images.renderers["test_hires_image"]
        first_bbox = viz.plot_context.context.bounds
        #
        viz.add_points("test_points")
        _ = viz.show()
        #
        bbox = viz.plot_context.context.bounds
        assert bbox.xmin != first_bbox.xmin
        assert viz._images.renderers["test_hires_image"] is first

    def test_skips_element_bounds_recompute_when_re_show_keeps_elements(self, sdata, mocker):
        """Re-resolution with an unchanged element set reuses cached element bounds."""
        viz = SpatialPlot(data=sdata, points="test_points")
        viz.show()
        bounds_spy = mocker.spy(PointsHandler, "_set_default_bounds")
        #
        viz.show()
        bounds_spy.assert_not_called()

    def test_does_not_recompute_bounds_when_added_element(self, sdata_image, mocker):
        """Adding one element recomputes bounds for it alone; cached bounds are reused."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz.show()
        points_bounds_spy = mocker.spy(PointsHandler, "_set_default_bounds")
        image_bounds_spy = mocker.spy(ImageHandler, "_set_default_bounds")
        viz.add_points("test_points")
        viz.show()
        points_bounds_spy.assert_called_once()
        image_bounds_spy.assert_not_called()


class TestSpatialPlotShowAxesAndFigures:
    """Show orchestration coverage for axes and figure handling."""

    def test_keeps_ticks_across_bbox_when_extent_wider_than_data(self, sdata):
        """Ticks should span the requested bbox, not the shapes' data extent."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes", bbox=(-50, 50, -50, 50))
        #
        _, ax = viz.show()
        #
        xticks = ax.get_xticks()
        assert xticks.min() < -10
        assert xticks.max() > 10

    def test_creates_new_figure_when_show_is_repeated(self, sdata_image):
        """Each show() without ax opens a new figure and leaves earlier ones open."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        viz.show()
        fignums_before = plt.get_fignums()
        first_figure = viz.plot_context.figure
        #
        viz.show()
        #
        fignums_after = plt.get_fignums()
        assert len(fignums_after) == len(fignums_before) + 1
        assert first_figure.number in fignums_after

    def test_draws_on_external_axes_when_show_receives_ax(self, sdata_image):
        """show(ax=...) draws directly on the given axis without a new figure."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        _, external_ax = plt.subplots()
        fignums_before = plt.get_fignums()
        #
        viz.show(ax=external_ax)
        #
        assert plt.get_fignums() == fignums_before
        assert viz.plot_context.ax is external_ax

    def test_raises_when_constructor_ax_and_fig_kwargs_combined(self, sdata_image):
        """Constructing with both ax and fig_kwargs should fail eagerly."""
        _, ax = plt.subplots()
        #
        with pytest.raises(
            ValueError,
            match="fig_kwargs cannot be applied when an existing ax is passed",
        ):
            SpatialPlot(
                data=sdata_image,
                images="test_hires_image",
                ax=ax,
                fig_kwargs={"figsize": (3, 3)},
            )

    def test_raise_without_mutating_axes_when_ax_and_fig_kwargs_passed(self, sdata_image):
        """Existing axes cannot be combined with figure creation kwargs."""
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        original_ax = viz.plot_context.ax
        _, external_ax = plt.subplots()
        #
        with pytest.raises(
            ValueError,
            match="fig_kwargs cannot be applied when an existing ax is passed",
        ):
            viz.show(ax=external_ax, fig_kwargs={"figsize": (3, 3)})
        assert viz.plot_context.ax is original_ax

    def test_draws_legend_when_shapes_kwargs_request_it(self, sdata):
        """shapes_kwargs={"legend": True, "legend_kwds": {...}} should draw a legend."""
        viz = SpatialPlot(
            data=sdata,
            shapes="test_shapes",
            column="phenotype",
            shapes_kwargs={"legend": True, "legend_kwds": {"loc": "upper left"}},
        )
        _, ax = viz.show()
        #
        legend = ax.get_legend()
        assert legend is not None
        assert legend._loc == Legend.codes["upper left"]

    def test_updates_shapes_legend_when_show_receives_legend_kwargs(self, sdata):
        """show(legend_kwargs=...) should reach the shapes layer's legend style."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes", column="phenotype")
        _, ax = viz.show()
        assert ax.get_legend() is None
        #
        _, ax = viz.show(legend_kwargs={"legend": True, "loc": "upper left"})
        #
        legend = ax.get_legend()
        assert legend is not None
        assert legend._loc == Legend.codes["upper left"]


class TestSpatialPlotResolvedContext:
    """The resolved spatial context is carried, not re-resolved, once a plot resolves."""

    @staticmethod
    def _add_distant_shapes(sdata, element_id="distant_shapes", shift=100.0):
        """Register a copy of the shapes element translated well outside its extent."""
        shapes = sdata["test_shapes"]
        moved = shapes.set_geometry(shapes.geometry.translate(shift, shift))
        sdata[element_id] = ShapesModel.parse(moved)
        return element_id

    def test_an_element_keeps_resolved_bounds_when_a_layer_is_added(self, mocker, sdata):
        """`add_*` after a show does not re-resolve the bbox from the wider element set."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds
        #
        bounds_spy = mocker.spy(ShapesHandler, "_set_default_bounds")
        viz.add_shapes(self._add_distant_shapes(sdata))
        _ = viz.show()
        #
        assert viz._ehandler.elements[0].bounds == resolved
        bounds_spy.assert_called_once()

    def test_updates_bbox_when_show_receives_a_bbox(self, sdata):
        """A deliberate bbox update through `show` replaces the resolved extent."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        #
        _, ax = viz.show(bbox=(0, 3, 0, 2))
        #
        assert viz.plot_context.context.bounds == BBox.from_input((0, 3, 0, 2))
        assert sorted(ax.get_xlim()) == pytest.approx([0, 2])
        assert sorted(ax.get_ylim()) == pytest.approx([0, 3])

    def test_recomputes_bbox_when_show_switches_coordinate_system(self, sdata):
        """Switching coordinate system invalidates the extent and resolves it again."""
        scaled_cs(sdata["test_shapes"], cs="scaled", sx=10.0, sy=10.0)
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds
        #
        viz.show(coordinate_system="scaled")
        #
        scaled = viz.plot_context.context.bounds
        assert viz.plot_context.context.coordinate_system == "scaled"
        assert scaled.xmax == pytest.approx(resolved.xmax * 10.0)
        assert scaled.ymax == pytest.approx(resolved.ymax * 10.0)

    def test_keeps_bbox_when_show_repeats_the_same_coordinate_system(self, sdata):
        """Re-requesting the coordinate system a plot already resolved changes nothing."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds
        #
        viz.show(coordinate_system="global")
        #
        assert viz.plot_context.context.bounds == resolved

    def test_recomputes_bbox_when_the_resolved_context_is_cleared(self, sdata):
        """Clearing `plot_context.context` drops the resolved extent so it resolves again."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds
        viz.add_shapes(self._add_distant_shapes(sdata))
        #
        viz.update_spatial_context(reset_context=True)
        viz.show()
        #
        assert viz.plot_context.context.bounds.xmax > resolved.xmax


class TestSpatialPlotShowWithPointsShapes:
    """Show orchestration coverage for points and shapes layers."""

    def test_render_smoke_show_with_points_layer(self, sdata):
        """Show should shade dask points headlessly and draw one image."""
        viz = SpatialPlot(data=sdata, points="test_points")
        _, ax = viz.show()
        assert len(ax.images) == 1
        assert (ax.images[0].get_array()[..., 3] > 0).any()

    def test_draws_the_shapes_when_they_are_colored_by_a_table_label(self, sdata):
        """A joined frame keeps the transform the renderer needs, so a table label colors."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes", column="total_counts")
        _, ax = viz.show()
        assert len(ax.collections[0].get_paths()) == 4

    @pytest.mark.parametrize(
        "plot_kwargs",
        [
            pytest.param({"column": "genes"}, id="discrete-column"),
            pytest.param({"column": "instance_id"}, id="numeric-column"),
            pytest.param({"bbox": (-1, 1, -1, 1)}, id="bbox"),
            pytest.param({"where": {"genes": "CD8"}}, id="where"),
            pytest.param({"shapes": "test_shapes"}, id="with-shapes"),
        ],
    )
    def test_show_points_when_selection_options_vary(self, sdata, plot_kwargs):
        """Points render alongside column, bbox, where, and shapes selections."""
        viz = SpatialPlot(data=sdata, points="test_points", **plot_kwargs)
        _, ax = viz.show()
        assert len(ax.images) == 1
        assert (ax.images[0].get_array()[..., 3] > 0).any()
        assert "test_points" in viz._points.renderers

    @pytest.mark.parametrize(
        "column_kwargs",
        [
            pytest.param({}, id="no-column"),
            pytest.param({"column": "genes"}, id="with-colour-column"),
        ],
    )
    def test_draws_nothing_when_points_selection_is_empty(self, sdata, column_kwargs):
        """An all-empty points selection draws nothing; a blank plot is not a warning."""
        viz = SpatialPlot(
            data=sdata,
            points="test_points",
            where={"genes": "missing"},
            **column_kwargs,
        )
        _, ax = viz.show()
        assert not ax.images

    def test_carries_a_user_alpha_into_the_resolved_datashader_style(self, sdata):
        """A user alpha reaches the style, which reads 1 as a fully opaque fraction."""
        viz = SpatialPlot(data=sdata, points="test_points", points_kwargs={"alpha": 1})
        viz.show()
        assert viz._points.renderers["test_points"].style.alpha == 255

    def test_colors_by_column_when_update_shapes_style_sets_it(self, sdata):
        """update_shapes_style(column=...) should rebuild the resolved query."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.update_shapes_style(column="phenotype")
        viz.show()
        assert viz._shapes.renderers["test_shapes"].style.resolved_column == "phenotype"

    def test_colors_by_column_when_show_receives_shapes_kwargs(self, sdata):
        """show(shapes_kwargs={"column": ...}) should rebuild the resolved query."""
        viz = SpatialPlot(data=sdata, shapes="test_shapes")
        viz.show(shapes_kwargs={"column": "phenotype"})
        assert viz._shapes.renderers["test_shapes"].style.resolved_column == "phenotype"

    def test_classifies_when_show_receives_a_scheme_in_shapes_kwargs(self, sdata):
        """show(shapes_kwargs={"scheme": ...}) reaches the style and fits the requested k."""
        shapes = sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        viz = SpatialPlot(data=sdata, shapes="test_shapes", column="score")
        #
        viz.show(shapes_kwargs={"scheme": "quantiles", "k": 2})
        #
        style = viz._shapes.renderers["test_shapes"].style
        assert style.resolved_column == "score"
        assert len(style.bin_edges) == 2

    def test_reshow_draws_the_same_classification_for_a_scheme(self, sdata):
        """Two successive show() calls on a scheme'd column draw the same classes."""
        shapes = sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        viz = SpatialPlot(
            data=sdata,
            shapes="test_shapes",
            column="score",
            shapes_kwargs={"scheme": "quantiles", "k": 2},
        )

        def _fill_colors(ax):
            for collection in ax.collections:
                collection.update_scalarmappable()
            fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
            return fills[0].get_facecolors()

        #
        _, ax = viz.show()
        first = _fill_colors(ax).copy()
        _, ax = viz.show()
        second = _fill_colors(ax)
        #
        assert np.allclose(first, second)
        # a merely continuous re-render would also draw identical colours twice;
        # pin the class count so this cannot pass on an unclassified column.
        assert len({tuple(c) for c in first}) == 2
        assert len(viz._shapes.renderers["test_shapes"].style.bin_edges) == 2

    def test_reshow_draws_the_same_classification_for_a_scheme_on_points(self, sdata):
        """Two successive show() calls on a scheme'd points column draw the same classes."""
        points = sdata["test_points"]
        points["score"] = points["x"] * 2.0
        viz = SpatialPlot(
            data=sdata,
            points="test_points",
            column="score",
            points_kwargs={"scheme": "quantiles", "k": 2},
        )
        #
        _, ax = viz.show()
        first = ax.images[0].get_array().copy()
        _, ax = viz.show()
        second = ax.images[0].get_array()
        #
        np.testing.assert_array_equal(first, second)
        assert len(viz._points.renderers["test_points"].style.bin_edges) == 2

    def test_reuses_the_cached_spot_renderer_without_compounding_buffering(self):
        """Repeated show() redraws the same buffered spot area instead of compounding.

        The reused renderer stores compact point geometry; buffering is per render.
        """
        viz = SpatialPlot(
            data=create_sdata(SpatialDataConfig(with_spots=True)), shapes="test_spots"
        )
        renderers = []
        areas = []
        for _ in range(3):
            viz.show()
            renderer = viz._shapes.renderers["test_spots"]
            assert (renderer.data.geometry.geom_type == "Point").all()
            renderers.append(renderer)
            areas.append(renderer.resolve_data_values().geometry.area.iloc[0])
        #
        assert renderers[0] is renderers[1] is renderers[2]
        assert (renderers[0].data.geometry.geom_type == "Point").all()
        assert areas == pytest.approx([np.pi * 1.25**2] * 3, rel=0.02)

    def test_renders_annotation_shapes_when_lname_column_present(self):
        """Annotation shapes with an lname column should render via AnnoGeomsStyle."""
        viz = SpatialPlot(
            data=create_sdata(SpatialDataConfig(with_annotation=True)),
            shapes="test_annotations",
        )
        _, ax = viz.show()
        assert len(ax.collections) >= 1
        assert isinstance(viz._shapes.renderers["test_annotations"].style, AnnoGeomsStyle)


class TestSpatialPlotRepr:
    """Pretty-repr coverage: printing resolves elements but must not load data."""

    def test_pretty_repr_resolves_without_loading_image_data(self, sdata_image, mocker):
        """Pretty-printing should resolve elements without building renderers or images."""
        query_spy = mocker.spy(ImageHandler, "query")
        viz = SpatialPlot(data=sdata_image, images="test_hires_image")
        #
        pretty(viz)
        #
        assert not viz._images.renderers
        query_spy.assert_not_called()
        #
        viz.show()
        #
        pretty(viz)
        pretty(viz)
        #
        query_spy.assert_called_once()

    def test_pretty_repr_resolves_without_querying_label_image(self, sdata_labels, mocker):
        """Printing a labels plot names its label image without querying it until shown."""
        query_spy = mocker.spy(LabelsHandler, "query")
        viz = SpatialPlot(data=sdata_labels, labels="test_labels")
        #
        assert "test_labels" in pretty(viz)
        assert not viz._labels.renderers
        query_spy.assert_not_called()
        #
        viz.show()
        pretty(viz)
        #
        query_spy.assert_called_once()

    def test_reshows_and_reprints_points_without_recomputing_canvas_facts(self, sdata, mocker):
        """The interactive loop costs the aggregation and nothing else.

        The canvas facts are fixed for a renderer's lifetime, so a plain re-show
        must not walk the graph for them again and a print must not walk it at all.
        """
        viz = SpatialPlot(data=sdata, points="test_points", column="genes")
        viz.show()
        spy = mocker.spy(sp.dd, "compute")
        #
        viz.show()
        pretty(viz)
        #
        spy.assert_not_called()


class TestSubPlots:
    """SubPlots layout and re-show integration coverage."""

    def test_places_shown_plots_in_subplot_figure(self, sdata_image):
        """A plot shown before SubPlots should be redrawn into the subplot figure."""
        p = SpatialPlot(data=sdata_image, images="test_hires_image")
        p.show()
        #
        sub = SubPlots(p)
        #
        assert p.plot_context.ax.figure is sub.fig

    def test_lays_out_rows_from_columns(self, sdata_image):
        """Three plots with columns=2 should lay out across two rows."""
        plots = [SpatialPlot(data=sdata_image, images="test_hires_image") for _ in range(3)]
        #
        SubPlots(*plots, columns=2)
        #
        for pl in plots:
            gridspec = pl.plot_context.ax.get_subplotspec().get_gridspec()
            assert gridspec.nrows == 2
            assert gridspec.ncols == 2

    def test_raises_when_columns_not_positive(self, sdata_image):
        """Non-positive columns should raise instead of failing obscurely."""
        p = SpatialPlot(data=sdata_image, images="test_hires_image")
        #
        with pytest.raises(ValueError, match="columns"):
            SubPlots(p, columns=0)
