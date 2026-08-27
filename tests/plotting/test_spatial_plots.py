# pylint: disable=protected-access
"""lifecycle tests for :mod:`sidus.plotting.viz_base`."""

from typing import ClassVar

import dask.dataframe as dd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from IPython.lib.pretty import pretty
from matplotlib.collections import LineCollection
from matplotlib.legend import Legend
from spatialdata.models import PointsModel, ShapesModel

from sidus.plotting._spatial._shapes_styles import AnnoGeomsStyle
from sidus.plotting._spatial._utils import _check_imvisible_deprecation
from sidus.plotting.spatial_plots import SpatialPlot, SubPlots
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers import _annotated
from sidus.tools.handlers._images import ImageHandler
from sidus.utils._spatial import BBox
from tests._helpers_tests import _scaled_cs, _translated_cs


class TestSpatialPlotRequestLifecycle:
    """Request orchestration coverage."""

    def test_resolve_in_constructor_and_keep_resolve_idempotent(self, mock_sdata_image):
        """Resolve should reuse the same handler until requests change."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")

        viz._resolve()
        first = viz.ehandler
        #
        viz._resolve()
        second = viz.ehandler
        #
        assert first is second
        assert viz.ehandler is first

    def test_invalidate_resolved_state_when_adding_requests(self, mock_sdata_image):
        """Adding a request should clear cached handler and re-resolve later."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz._resolve()
        original = viz.ehandler
        assert "test_lowres_image" not in original.images.element_ids()

        out = viz.add_image("test_lowres_image")
        assert out is viz
        assert viz.ehandler is None

        viz._resolve()
        assert viz.ehandler is not original
        assert "test_lowres_image" in viz.ehandler.images.element_ids()

    def test_add_shapes_request_with_helper_method(self, mock_sdata_image):
        """`add_shapes` should append a shapes request and re-resolve."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")

        viz.add_shapes("test_shapes")
        viz._resolve()

        assert "test_shapes" in viz.ehandler.shapes.element_ids()

    def test_add_request_enables_type_outside_initial_elements_to_plot(
        self, mock_sdata_image, mocker
    ):
        """Adding a request should add that element type to rendered types."""
        viz = SpatialPlot(
            data=mock_sdata_image,
            images="test_hires_image",
            elements_to_plot=[DataElementType.IMAGES],
        )
        images_show = mocker.patch.object(viz._images, "show")
        labels_show = mocker.patch.object(viz._labels, "show")
        shapes_show = mocker.patch.object(viz._shapes, "show")
        points_show = mocker.patch.object(viz._points, "show")

        viz.add_shapes("test_shapes")
        assert DataElementType.SHAPES in viz._element_types_to_plot

        viz.show()

        images_show.assert_called_once()
        labels_show.assert_not_called()
        shapes_show.assert_called_once()
        points_show.assert_not_called()

    def test_add_points_and_labels_requests_with_helper_methods(self, mock_sdata_image):
        """add_points/add_labels should append requests and invalidate state."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz._resolve()
        assert viz.ehandler is not None

        out_points = viz.add_points("test_points")
        assert out_points is viz
        assert viz.ehandler is None

        out_labels = viz.add_labels("test_labels")
        assert out_labels is viz
        assert viz.ehandler is None

    def test_build_properties_with_copied_kwarg_mappings(self, mock_sdata_image):
        """Plot context stores mutable kwargs as copied mappings."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        imshow_kwargs = {"alpha": 0.5}
        shapes_kwargs = {"lw": 1.2}
        points_kwargs = {"s": 10}
        legend_kwargs = {"loc": "best"}

        viz = SpatialPlot(
            data=mock_sdata_image,
            images="test_hires_image",
            imshow_kwargs=imshow_kwargs,
            shapes_kwargs=shapes_kwargs,
            points_kwargs=points_kwargs,
            legend_kwargs=legend_kwargs,
        )
        #
        # pylint: disable=protected-access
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

    def test_defaults_element_types_to_a_list_when_no_selector_given(self, mock_sdata_image):
        """No element selector should default to every spatial type as a real list."""
        viz = SpatialPlot(data=mock_sdata_image)
        assert isinstance(viz._element_types_to_plot, list)

    def test_limits_auto_bbox_to_plotted_types_when_selector_is_partial(
        self, mock_sdata_image
    ):
        """A shapes-only selector scopes the auto bbox to shapes."""
        viz = SpatialPlot(data=mock_sdata_image, shapes="test_shapes")

        viz.show()

        expected_xmax = mock_sdata_image["test_shapes"].total_bounds[2]
        assert viz.plot_context.context.bounds.xmax == pytest.approx(expected_xmax)

    def test_extends_plotted_types_when_add_points_called(self, mock_sdata_image):
        """add_points widens both the plotted types and the auto bbox to cover points."""
        viz = SpatialPlot(data=mock_sdata_image, shapes="test_shapes")

        viz.add_points("test_points")
        assert DataElementType.POINTS in viz._element_types_to_plot

        viz.show()
        bbox = viz.plot_context.context.bounds

        shapes_bounds = mock_sdata_image["test_shapes"].total_bounds
        points_x = mock_sdata_image["test_points"]["x"].compute()
        points_y = mock_sdata_image["test_points"]["y"].compute()

        assert bbox.xmin == pytest.approx(min(shapes_bounds[0], points_x.min()))
        assert bbox.xmax == pytest.approx(max(shapes_bounds[2], points_x.max()))
        assert bbox.ymin == pytest.approx(min(shapes_bounds[1], points_y.min()))
        assert bbox.ymax == pytest.approx(max(shapes_bounds[3], points_y.max()))


class TestSpatialPlotDeprecationHandling:
    """Deprecation handling coverage for legacy input aliases."""

    def test_map_legacy_inputs_for_wrapper_compatibility(self, mock_sdata_image, caplog):
        """Keep legacy ctor aliases working for existing wrappers."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=mock_sdata_image,
                images_element_id="test_hires_image",
                shapes_element_id="test_shapes",
                bb=(1, 2, 3, 4),
            )
        assert "'images_element_id' is deprecated use 'images' instead." in caplog.text
        assert "'shapes_element_id' is deprecated use 'shapes' instead." in caplog.text
        assert "'bb' is deprecated use 'bbox' instead." in caplog.text

        viz.show()
        assert "test_hires_image" in viz.ehandler.images.element_ids()
        assert "test_shapes" in viz.ehandler.shapes.element_ids()
        #
        assert viz.ehandler.context.bounds == BBox.from_input((1, 2, 3, 4))

    def test_map_legacy_cmap_alias_to_image_style(self, mock_sdata_image, caplog):
        """Map deprecated cmap input onto image style colormap handling."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=mock_sdata_image,
                images="test_hires_image",
                cmap="magma",
            )
        assert "'cmap' is deprecated use 'imshow_kwargs' instead." in caplog.text
        assert viz._images.style.cmap == "magma"

    def test_map_legacy_ctransform_alias_to_image_style(self, mock_sdata_image, caplog):
        """Map deprecated ctransform input onto image transform style."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=mock_sdata_image,
                images="test_hires_image",
                ctransform=None,
            )
        assert "'ctransform' is deprecated use 'imshow_kwargs' instead." in caplog.text
        assert viz._images.style.ctransform is None

    def test_map_legacy_ctransform_kwargs_alias_to_image_style(self, mock_sdata_image, caplog):
        """Map deprecated ctransform kwargs onto image transform kwargs."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=mock_sdata_image,
                images="test_hires_image",
                ctransform_kwargs={"a": 1},
            )
        assert "'ctransform_kwargs' is deprecated use 'imshow_kwargs' instead." in caplog.text
        assert "a" in viz._images.style.ctransform_kwargs
        assert viz._images.style.ctransform_kwargs["a"] == 1

    def test_map_legacy_imvisible_alias_to_image_style(self, mock_sdata_image, caplog):
        """Map deprecated imvisible input onto image visibility style."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = SpatialPlot(
                data=mock_sdata_image,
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


class TestSpatialPlotErrorHandling:
    """Error handling coverage for common user mistakes."""

    def test_raise_for_nonexistent_image_selector(self, mock_sdata_image):
        """Raise a helpful error when selector matches no image elements."""
        with pytest.raises(ValueError, match="Could not find"):
            SpatialPlot(
                data=mock_sdata_image,
                images_element_id="nonexistent",
            ).show()

    def test_raise_for_missing_common_coordinate_system(self, mock_sdata_image):
        """Raise when selected elements share no common coordinate system."""
        mock_sdata_image["test2_image"] = mock_sdata_image["test_hires_image"].copy()
        _translated_cs(mock_sdata_image["test2_image"])

        with pytest.raises(ValueError, match="No common coordinate system found across"):
            SpatialPlot(data=mock_sdata_image, sampleid=None).show()


class TestSpatialPlotShowAndContext:
    """Show orchestration and coordinate-system behavior."""

    def test_raise_when_accessing_coordinate_system_before_resolve(self, mock_sdata_image):
        """Coordinate system property should read from resolved handler."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        with pytest.raises(ValueError, match="Elements are not resolved"):
            _ = viz.coordinate_system

    def test_return_coordinate_system_after_resolve(self, mock_sdata_image):
        """Coordinate system property should read from resolved handler."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz._resolve()
        assert viz.coordinate_system == "global"

    def test_render_smoke_show_with_image_layer(self, mock_sdata_image_param):
        """Show should run headlessly and draw an image."""
        viz = SpatialPlot(data=mock_sdata_image_param, images="test_hires_image")
        viz.show()
        assert viz.plot_context.ax is not None
        assert len(viz.plot_context.ax.images) >= 1

    def test_show_updates_base_styles_from_kwargs(self, mock_sdata_image_param):
        """Show should update plot context and layer base styles."""
        viz = SpatialPlot(
            data=mock_sdata_image_param,
            images="test_hires_image",
            fontsize=12,
        )

        figure, ax = viz.show(
            imshow_kwargs={"alpha": 0.4},
            fig_kwargs={"figsize": (2, 2), "dpi": 100},
            legend_kwargs={"loc": "upper left"},
            axes_visible=True,
            label_color="red",
        )

        assert figure is viz.plot_context.figure
        assert ax is viz.plot_context.ax
        assert viz._images.style.kwargs["alpha"] == 0.4
        assert tuple(viz.plot_context.fig_style.figsize) == (2, 2)
        assert viz.plot_context.fig_style.dpi == 100
        assert viz.plot_context.legend_style.kwargs["loc"] == "upper left"
        assert viz.plot_context.axes_style.axes_visible is True
        assert viz.plot_context.axes_style.label_color == "red"
        assert viz.plot_context.axes_style.fontsize_style.fontsize == 12

    def test_repeated_show_resets_axes_and_applies_figure_kwargs(self, mock_sdata_image_param):
        """Repeated show calls should recreate axes for new figure settings."""
        viz = SpatialPlot(data=mock_sdata_image_param, images="test_hires_image")

        first_figure, first_ax = viz.show(fig_kwargs={"figsize": (2, 2), "dpi": 100})
        second_figure, second_ax = viz.show(fig_kwargs={"figsize": (3, 3), "dpi": 150})

        assert second_figure is not first_figure
        assert second_ax is not first_ax
        assert tuple(viz.plot_context.fig_style.figsize) == (3, 3)
        assert viz.plot_context.fig_style.dpi == 150

    def test_renders_identical_spot_geometry_when_show_repeats(self, mock_sdata_spots):
        """Repeated show() draws the same buffered spot area instead of compounding."""
        viz = SpatialPlot(data=mock_sdata_spots, shapes="test_spots")
        areas = []
        for _ in range(3):
            viz.show()
            renderer = viz._shapes.renderers["test_spots"]
            areas.append(renderer.resolve_data_values().geometry.area.iloc[0])
        assert areas == pytest.approx([np.pi * 1.25**2] * 3, rel=0.02)

    def test_keeps_compact_point_geometry_on_renderer_between_shows(self, mock_sdata_spots):
        """The renderer's stored frame keeps point geometries; buffering is per render."""
        viz = SpatialPlot(data=mock_sdata_spots, shapes="test_spots")
        viz.show()
        viz.show()
        renderer = viz._shapes.renderers["test_spots"]
        assert (renderer.data.geometry.geom_type == "Point").all()

    def test_reuses_cached_renderer_objects_when_plain_show_repeats(self, mock_sdata_spots):
        """A plain re-show keeps renderer objects for the schema-preview workflow."""
        viz = SpatialPlot(data=mock_sdata_spots, shapes="test_spots")
        viz.show()
        first = viz._shapes.renderers["test_spots"]
        viz.show()
        assert viz._shapes.renderers["test_spots"] is first

    def test_renders_annotation_shapes_when_lname_column_present(self, mock_sdata_anno):
        """Annotation shapes with an lname column should render via AnnoGeomsStyle."""
        viz = SpatialPlot(data=mock_sdata_anno, shapes="test_annotations")
        _, ax = viz.show()
        assert len(ax.collections) >= 1
        assert isinstance(viz._shapes.renderers["test_annotations"].style, AnnoGeomsStyle)

    def test_show_clears_viewport_dependent_renderers_for_figure_changes(
        self, mock_sdata_image_param, mocker
    ):
        """Changing figure size or DPI should clear image/label renderers."""
        viz = SpatialPlot(data=mock_sdata_image_param, images="test_hires_image")
        viz.show()
        images_clear = mocker.spy(viz._images, "clear_renderers")
        labels_clear = mocker.spy(viz._labels, "clear_renderers")

        viz.show(fig_kwargs={"figsize": (3, 3), "dpi": 150})

        images_clear.assert_called_once()
        labels_clear.assert_called_once()

    def test_show_clears_layer_renderers_for_layer_style_changes(
        self, mock_sdata_image_param, mocker
    ):
        """Changing layer style kwargs should clear that layer's renderers."""
        viz = SpatialPlot(data=mock_sdata_image_param, images="test_hires_image")
        viz.show()
        images_clear = mocker.spy(viz._images, "clear_renderers")

        viz.show(imshow_kwargs={"alpha": 0.4})

        images_clear.assert_called_once()
        assert viz._images.style.kwargs["alpha"] == 0.4

    def test_show_consumes_resolved_state_once(self, mock_sdata_image):
        """`_resolve` should rebuild once after a show, then stay idempotent."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()
        shown = viz.ehandler

        viz._resolve()
        rebuilt = viz.ehandler
        assert rebuilt is not shown

        viz._resolve()
        assert viz.ehandler is rebuilt

    def test_show_clears_viewport_renderers_when_external_axes_differ(
        self, mock_sdata_image, mocker
    ):
        """An external axes with a new viewport should clear image/label renderers."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()
        images_clear = mocker.spy(viz._images, "clear_renderers")
        labels_clear = mocker.spy(viz._labels, "clear_renderers")

        _, ax = plt.subplots(figsize=(6, 6), dpi=50)
        viz.show(ax=ax)

        images_clear.assert_called_once()
        labels_clear.assert_called_once()

    def test_show_keeps_viewport_renderers_when_external_axes_match(
        self, mock_sdata_image, mocker
    ):
        """An external axes matching the current viewport should keep renderer caches."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()
        images_clear = mocker.spy(viz._images, "clear_renderers")

        _, ax = plt.subplots(figsize=(3, 3), dpi=200)
        viz.show(ax=ax)

        images_clear.assert_not_called()

    def test_does_not_rebuild_image_renderers_when_added_element_is_not_the_same(
        self, mock_sdata_image
    ):
        """An add_* that widens the auto bbox rebuilds image renderers for the new viewport."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()
        first = viz._images.renderers["test_hires_image"]
        first_bbox = viz.plot_context.context.bounds

        viz.add_points("test_points")
        _, ax = viz.show()

        bbox = viz.plot_context.context.bounds
        assert bbox.xmin == first_bbox.xmin
        assert viz._images.renderers["test_hires_image"] is first
        assert sorted(ax.get_xlim()) == pytest.approx([bbox.xmin, bbox.xmax])
        assert sorted(ax.get_ylim()) == pytest.approx([bbox.ymin, bbox.ymax])

    def test_reuses_image_renderers_when_re_show_keeps_bbox(self, mock_sdata_image, mocker):
        """A plain re-show with an unchanged auto bbox keeps cached image renderers."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()
        first = viz._images.renderers["test_hires_image"]
        images_clear = mocker.spy(viz._images, "clear_renderers")

        viz.show()

        assert viz._images.renderers["test_hires_image"] is first
        images_clear.assert_not_called()

    def test_keeps_shapes_renderers_when_added_element_widens_bbox(self, mock_sdata_image):
        """Shapes renderer caches stay valid when the auto bbox only widens."""
        viz = SpatialPlot(data=mock_sdata_image, shapes="test_shapes")
        viz.show()
        first = viz._shapes.renderers["test_shapes"]

        viz.add_points("test_points")
        viz.show()

        assert viz._shapes.renderers["test_shapes"] is first

    def test_skips_element_bounds_recompute_when_re_show_keeps_elements(
        self, mock_sdata, mocker
    ):
        """Re-resolution with an unchanged element set reuses cached element bounds."""
        viz = SpatialPlot(data=mock_sdata, points="test_points")
        viz.show()
        bounds_spy = mocker.spy(_annotated, "bbox_from_points_model")

        viz.show()

        bounds_spy.assert_not_called()

    def test_does_not_recompute_bounds_when_added_element(self, mock_sdata_image, mocker):
        """Adding one element recomputes bounds for it alone; cached bounds are reused."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()
        points_bounds_spy = mocker.spy(_annotated, "bbox_from_points_model")
        image_bounds_spy = mocker.spy(ImageHandler, "_set_default_bounds")
        viz.add_points("test_points")
        viz.show()
        points_bounds_spy.assert_not_called()
        image_bounds_spy.assert_not_called()

    def test_raise_without_mutating_axes_when_ax_and_fig_kwargs_passed(self, mock_sdata_image):
        """Existing axes cannot be combined with figure creation kwargs."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        original_ax = viz.plot_context.ax
        _, external_ax = plt.subplots()

        with pytest.raises(
            ValueError,
            match="fig_kwargs cannot be applied when an existing ax is passed",
        ):
            viz.show(ax=external_ax, fig_kwargs={"figsize": (3, 3)})

        assert viz.plot_context.ax is original_ax

    # pylint: disable=protected-access
    def test_call_only_selected_layer_show_methods(self, mock_sdata_image, mocker):
        """Show should call only renderers for selected types."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        images_show = mocker.patch.object(viz._images, "show")
        labels_show = mocker.patch.object(viz._labels, "show")
        shapes_show = mocker.patch.object(viz._shapes, "show")
        points_show = mocker.patch.object(viz._points, "show")

        viz.show()

        images_show.assert_called_once()
        labels_show.assert_not_called()
        shapes_show.assert_not_called()
        points_show.assert_not_called()

    def test_render_smoke_show_with_points_layer(self, mock_sdata):
        """Show should shade dask points headlessly and draw one image."""
        viz = SpatialPlot(data=mock_sdata, points="test_points")
        _, ax = viz.show()
        assert len(ax.images) == 1
        assert (ax.images[0].get_array()[..., 3] > 0).any()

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
    def test_show_points_when_selection_options_vary(self, mock_sdata, plot_kwargs):
        """Points render alongside column, bbox, where, and shapes selections."""
        viz = SpatialPlot(data=mock_sdata, points="test_points", **plot_kwargs)
        _, ax = viz.show()
        assert len(ax.images) == 1
        assert (ax.images[0].get_array()[..., 3] > 0).any()
        assert "test_points" in viz._points.renderers

    def test_renders_points_when_first_partition_has_no_matching_rows(self, mock_sdata):
        """A multi-partition selection renders whenever rows match in any partition."""
        single = SpatialPlot(data=mock_sdata, points="test_points", where={"genes": "CD8"})
        _, single_ax = single.show()
        assert (single_ax.images[0].get_array()[..., 3] > 0).any()

        points = mock_sdata["test_points"].compute()
        ordered = pd.concat(
            [
                points[points["genes"] != "CD8"],
                points[points["genes"] == "CD8"],
            ]
        ).reset_index(drop=True)
        n_other = int((points["genes"] != "CD8").sum())
        split = dd.concat(
            [
                dd.from_pandas(ordered.iloc[:n_other], npartitions=1),
                dd.from_pandas(ordered.iloc[n_other:], npartitions=1),
            ]
        )
        mock_sdata["test_points"] = PointsModel.parse(
            split, feature_key="genes", instance_key="instance_id"
        )

        viz = SpatialPlot(data=mock_sdata, points="test_points", where={"genes": "CD8"})
        _, split_ax = viz.show()

        assert len(split_ax.images) == 1
        assert (split_ax.images[0].get_array()[..., 3] > 0).any()
        assert np.array_equal(split_ax.images[0].get_array(), single_ax.images[0].get_array())

    def test_draws_nothing_when_points_selection_is_empty(self, mock_sdata):
        """An all-empty points selection draws nothing; a blank plot is not a warning."""
        viz = SpatialPlot(data=mock_sdata, points="test_points", where={"genes": "missing"})

        _, ax = viz.show()

        assert not ax.images

    def test_draws_nothing_when_points_selection_is_empty_with_column(self, mock_sdata):
        """An all-empty selection with a colour column draws nothing and does not crash."""
        viz = SpatialPlot(
            data=mock_sdata,
            points="test_points",
            column="genes",
            where={"genes": "missing"},
        )

        _, ax = viz.show()

        assert not ax.images
        assert not viz._points.renderers

    def test_call_points_layer_show_when_points_requested(self, mock_sdata, mocker):
        """Show should call the points layer only when points are requested."""
        viz = SpatialPlot(data=mock_sdata, points="test_points")
        shapes_show = mocker.patch.object(viz._shapes, "show")
        points_show = mocker.patch.object(viz._points, "show")

        viz.show()

        points_show.assert_called_once()
        shapes_show.assert_not_called()

    def test_colors_by_column_when_update_shapes_style_sets_it(self, mock_sdata):
        """update_shapes_style(column=...) should rebuild the resolved query."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes")
        viz.update_shapes_style(column="phenotype")
        viz.show()
        assert viz._shapes.renderers["test_shapes"].style.resolved_column == "phenotype"

    def test_colors_by_column_when_show_receives_shapes_kwargs(self, mock_sdata):
        """show(shapes_kwargs={"column": ...}) should rebuild the resolved query."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes")
        viz.show(shapes_kwargs={"column": "phenotype"})
        assert viz._shapes.renderers["test_shapes"].style.resolved_column == "phenotype"

    def test_keeps_ticks_across_bbox_when_extent_wider_than_data(self, mock_sdata):
        """Ticks should span the requested bbox, not the shapes' data extent."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes", bbox=(-50, 50, -50, 50))

        _, ax = viz.show()

        xticks = ax.get_xticks()
        assert xticks.min() < -10
        assert xticks.max() > 10

    def test_creates_new_figure_when_show_is_repeated(self, mock_sdata_image):
        """Each show() without ax opens a new figure and leaves earlier ones open."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()
        fignums_before = plt.get_fignums()
        first_figure = viz.plot_context.figure

        viz.show()

        fignums_after = plt.get_fignums()
        assert len(fignums_after) == len(fignums_before) + 1
        assert first_figure.number in fignums_after

    def test_draws_on_external_axes_when_show_receives_ax(self, mock_sdata_image):
        """show(ax=...) draws directly on the given axis without a new figure."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        _, external_ax = plt.subplots()
        fignums_before = plt.get_fignums()

        viz.show(ax=external_ax)

        assert plt.get_fignums() == fignums_before
        assert viz.plot_context.ax is external_ax

    def test_raises_when_constructor_ax_and_fig_kwargs_combined(self, mock_sdata_image):
        """Constructing with both ax and fig_kwargs should fail eagerly."""
        _, ax = plt.subplots()

        with pytest.raises(
            ValueError,
            match="fig_kwargs cannot be applied when an existing ax is passed",
        ):
            SpatialPlot(
                data=mock_sdata_image,
                images="test_hires_image",
                ax=ax,
                fig_kwargs={"figsize": (3, 3)},
            )

    def test_draws_legend_when_shapes_kwargs_request_it(self, mock_sdata):
        """shapes_kwargs={"legend": True, "legend_kwds": {...}} should draw a legend."""
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="phenotype",
            shapes_kwargs={"legend": True, "legend_kwds": {"loc": "upper left"}},
        )
        _, ax = viz.show()

        legend = ax.get_legend()
        assert legend is not None
        assert legend._loc == Legend.codes["upper left"]

    def test_updates_shapes_legend_when_show_receives_legend_kwargs(self, mock_sdata):
        """show(legend_kwargs=...) should reach the shapes layer's legend style."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes", column="phenotype")
        _, ax = viz.show()
        assert ax.get_legend() is None

        _, ax = viz.show(legend_kwargs={"legend": True, "loc": "upper left"})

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

    def test_keeps_resolved_bbox_when_a_layer_is_added(self, mock_sdata):
        """`add_*` after a show does not re-resolve the bbox from the wider element set."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds

        viz.add_shapes(self._add_distant_shapes(mock_sdata))
        _, ax = viz.show()

        assert viz.plot_context.context.bounds == resolved
        assert viz.ehandler.get_global_bounds() == resolved
        assert sorted(ax.get_xlim()) == pytest.approx([resolved.xmin, resolved.xmax])

    def test_updates_bbox_when_show_receives_a_bbox(self, mock_sdata):
        """A deliberate bbox update through `show` replaces the resolved extent."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes")
        viz.show()

        _, ax = viz.show(bbox=(0, 3, 0, 2))

        assert viz.plot_context.context.bounds == BBox.from_input((0, 3, 0, 2))
        assert sorted(ax.get_xlim()) == pytest.approx([0, 2])
        assert sorted(ax.get_ylim()) == pytest.approx([0, 3])

    def test_recomputes_bbox_when_show_switches_coordinate_system(self, mock_sdata):
        """Switching coordinate system invalidates the extent and resolves it again."""
        _scaled_cs(mock_sdata["test_shapes"], cs="scaled", sx=10.0, sy=10.0)
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds

        viz.show(coordinate_system="scaled")

        scaled = viz.plot_context.context.bounds
        assert viz.plot_context.context.coordinate_system == "scaled"
        assert scaled.xmax == pytest.approx(resolved.xmax * 10.0)
        assert scaled.ymax == pytest.approx(resolved.ymax * 10.0)

    def test_keeps_bbox_when_show_repeats_the_same_coordinate_system(self, mock_sdata):
        """Re-requesting the coordinate system a plot already resolved changes nothing."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds

        viz.show(coordinate_system="global")

        assert viz.plot_context.context.bounds == resolved

    def test_raises_when_an_element_is_missing_the_requested_coordinate_system(
        self, mock_sdata
    ):
        """The resolver rejects elements absent from the requested coordinate system."""
        _scaled_cs(mock_sdata["test_shapes"], cs="scaled", sx=10.0, sy=10.0)
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            points="test_points",
            coordinate_system="scaled",
        )

        with pytest.raises(ValueError, match="Could not find any matching elements"):
            viz.show()

    def test_recomputes_bbox_when_the_resolved_context_is_cleared(self, mock_sdata):
        """Clearing `plot_context.context` drops the resolved extent so it resolves again."""
        viz = SpatialPlot(data=mock_sdata, shapes="test_shapes")
        viz.show()
        resolved = viz.plot_context.context.bounds
        viz.add_shapes(self._add_distant_shapes(mock_sdata))

        viz.update_spatial_context(reset_context=True)
        viz.show()

        assert viz.plot_context.context.bounds.xmax > resolved.xmax


class TestSpatialPlotBoundaryColors:
    """Column-coloured outlines must agree with the fills they trace."""

    #: Equal fill and edge alpha so the two RGBA arrays are directly comparable.
    MATCHED_ALPHA: ClassVar[dict[str, float]] = {"alpha": 0.6, "edgealpha": 0.6}

    @staticmethod
    def _drawn_colors(ax) -> tuple[np.ndarray, np.ndarray]:
        """Return the polygon fill RGBA and the boundary outline RGBA drawn on ``ax``."""
        for collection in ax.collections:
            collection.update_scalarmappable()
        fills = [c for c in ax.collections if not isinstance(c, LineCollection)]
        outlines = [c for c in ax.collections if isinstance(c, LineCollection)]
        return fills[0].get_facecolors(), outlines[0].get_edgecolors()

    def test_matches_outlines_to_fills_for_non_lexicographic_categories(self, mock_sdata):
        """A pre-categorised column must colour outlines by its own category order."""
        shapes = mock_sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="phenotype",
            shapes_kwargs=self.MATCHED_ALPHA,
        )

        _, ax = viz.show()

        fills, outlines = self._drawn_colors(ax)
        assert np.allclose(fills, outlines)

    def test_matches_outlines_to_fills_for_string_column(self, mock_sdata):
        """The previously safe plain-string column must keep agreeing."""
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="phenotype",
            shapes_kwargs=self.MATCHED_ALPHA,
        )

        _, ax = viz.show()

        fills, outlines = self._drawn_colors(ax)
        assert np.allclose(fills, outlines)

    def test_matches_outlines_to_fills_for_continuous_column(self, mock_sdata):
        """Continuous outlines must share the fills' full-column normalization."""
        shapes = mock_sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="score",
            shapes_kwargs={**self.MATCHED_ALPHA, "categorical": False},
        )

        _, ax = viz.show()

        fills, outlines = self._drawn_colors(ax)
        assert np.allclose(fills, outlines)

    def test_keeps_outline_scale_when_a_category_has_no_polygons(self, mock_sdata):
        """A category drawn only as points must not rescale the polygon outlines."""
        shapes = mock_sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        without_boundary = shapes["phenotype"] == "Macrophage"
        shapes.loc[without_boundary, "geometry"] = shapes.loc[
            without_boundary, "geometry"
        ].centroid
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="phenotype",
            shapes_kwargs=self.MATCHED_ALPHA,
        )

        _, ax = viz.show()

        fills, outlines = self._drawn_colors(ax)
        assert np.allclose(fills, outlines)

    def test_leaves_geometries_with_a_missing_category_unoutlined(self, mock_sdata):
        """A geometry the fill skips for a missing value must not be outlined."""
        shapes = mock_sdata["test_shapes"]
        shapes["phenotype"] = pd.Categorical(
            shapes["phenotype"], categories=["Tumor", "CD8", "Treg", "Macrophage"]
        )
        shapes.loc[shapes.index[:2], "phenotype"] = None
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="phenotype",
            shapes_kwargs=self.MATCHED_ALPHA,
        )

        _, ax = viz.show()

        fills, outlines = self._drawn_colors(ax)
        assert len(outlines) == len(shapes.index) - 2
        assert np.allclose(fills, outlines)

    def test_normalizes_outlines_over_explicit_vmin_and_vmax(self, mock_sdata):
        """Explicit colour limits reach the fill, so the outlines must share them."""
        shapes = mock_sdata["test_shapes"]
        shapes["score"] = np.arange(len(shapes.index), dtype=float)
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="score",
            shapes_kwargs={
                **self.MATCHED_ALPHA,
                "categorical": False,
                "vmin": 0.0,
                "vmax": 100.0,
            },
        )

        _, ax = viz.show()

        fills, outlines = self._drawn_colors(ax)
        assert np.allclose(fills, outlines)

    @pytest.mark.parametrize("edgealpha", [0.4, 1.0])
    def test_draws_column_boundaries_at_the_configured_edge_alpha(self, mock_sdata, edgealpha):
        """Column-coloured boundaries must use ``edgealpha`` unchanged."""
        viz = SpatialPlot(
            data=mock_sdata,
            shapes="test_shapes",
            column="phenotype",
            shapes_kwargs={"edgealpha": edgealpha},
        )

        _, ax = viz.show()

        outlines = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert len(outlines) == 1
        assert outlines[0].get_alpha() == pytest.approx(edgealpha)


class TestSpatialPlotRepr:
    """Pretty-repr coverage: printing resolves elements but must not load data."""

    def test_pretty_repr_resolves_without_loading_image_data(self, mock_sdata_image, mocker):
        """Pretty-printing should resolve elements without building renderers or images."""
        get_image_spy = mocker.spy(ImageHandler, "get_image")
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")

        pretty(viz)

        assert viz.ehandler is not None
        assert not viz._images.renderers
        get_image_spy.assert_not_called()

    def test_pretty_repr_reuses_resolved_state_after_show(self, mock_sdata_image):
        """Post-show reprs should rebuild the consumed state once, then reuse it."""
        viz = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        viz.show()

        pretty(viz)
        first = viz.ehandler
        pretty(viz)

        assert viz.ehandler is first


class TestSubPlots:
    """SubPlots layout and re-show integration coverage."""

    def test_places_shown_plots_in_subplot_figure(self, mock_sdata_image):
        """A plot shown before SubPlots should be redrawn into the subplot figure."""
        p = SpatialPlot(data=mock_sdata_image, images="test_hires_image")
        p.show()

        sub = SubPlots(p)

        assert p.plot_context.ax.figure is sub.fig

    def test_lays_out_rows_from_columns(self, mock_sdata_image):
        """Three plots with columns=2 should lay out across two rows."""
        plots = [
            SpatialPlot(data=mock_sdata_image, images="test_hires_image") for _ in range(3)
        ]

        SubPlots(*plots, columns=2)

        for pl in plots:
            gridspec = pl.plot_context.ax.get_subplotspec().get_gridspec()
            assert gridspec.nrows == 2
            assert gridspec.ncols == 2

    def test_raises_when_columns_not_positive(self, mock_sdata_image):
        """Non-positive columns should raise instead of failing obscurely."""
        p = SpatialPlot(data=mock_sdata_image, images="test_hires_image")

        with pytest.raises(ValueError, match="columns"):
            SubPlots(p, columns=0)
