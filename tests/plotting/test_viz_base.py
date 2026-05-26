# pylint: disable=protected-access
"""lifecycle tests for :mod:`sidus.plotting.viz_base`."""

import matplotlib.pyplot as plt

from sidus.plotting.viz_base import VizBase
from sidus.tools.elements._elements import DataElementType
from sidus.tools.sdata_utils import BBox


class TestVizBaseRequestLifecycle:
    """Request orchestration coverage."""

    def test_should_resolve_in_constructor_and_keep_resolve_idempotent(
        self, mock_sdata_image
    ):
        """Resolve should reuse the same handler until requests change."""
        viz = VizBase(data=mock_sdata_image, images="test_hires_image")

        viz.resolve()
        first = viz.ehandler
        #
        viz.resolve()
        second = viz.ehandler
        #
        assert first is second
        assert viz.ehandler is first

    def test_should_invalidate_resolved_state_when_adding_requests(
        self, mock_sdata_image
    ):
        """Adding a request should clear cached handler and re-resolve later."""
        viz = VizBase(data=mock_sdata_image, images="test_hires_image")
        viz.resolve()
        original = viz.ehandler
        assert "test_lowres_image" not in original.images.element_ids()

        out = viz.add_image("test_lowres_image")
        assert out is viz
        assert viz.ehandler is None

        viz.resolve()
        assert viz.ehandler is not original
        assert "test_lowres_image" in viz.ehandler.images.element_ids()

    def test_should_add_shapes_request_with_helper_method(
        self, mock_sdata_image
    ):
        """`add_shapes` should append a shapes request and re-resolve."""
        viz = VizBase(data=mock_sdata_image, images="test_hires_image")

        viz.add_shapes("test_shapes")
        viz.resolve()

        assert "test_shapes" in viz.ehandler.shapes.element_ids()

    def test_should_build_plot_context_with_copied_kwarg_mappings(
        self, mock_sdata_image
    ):
        """Plot context stores mutable kwargs as copied mappings."""
        viz = VizBase(data=mock_sdata_image, images="test_hires_image")
        imshow_kwargs = {"alpha": 0.5}
        shapes_kwargs = {"lw": 1.2}
        points_kwargs = {"s": 10}
        legend_kwargs = {"loc": "best"}

        viz = VizBase(
            data=mock_sdata_image,
            images="test_hires_image",
            imshow_kwargs=imshow_kwargs,
            shapes_kwargs=shapes_kwargs,
            points_kwargs=points_kwargs,
            legend_kwargs=legend_kwargs,
        )
        #
        assert viz.plot_context.axes_style.axes_visible is True
        assert viz.plot_context.legend_kwargs == legend_kwargs
        assert viz.plot_context.imshow_kwargs == imshow_kwargs
        assert viz.plot_context.shapes_kwargs == shapes_kwargs
        assert viz.plot_context.points_kwargs == points_kwargs
        #
        imshow_kwargs["alpha"] = 0.1
        shapes_kwargs["lw"] = 2.0
        points_kwargs["s"] = 99
        legend_kwargs["loc"] = "upper left"
        #
        assert viz.plot_context.imshow_kwargs["alpha"] == 0.5
        assert viz.plot_context.shapes_kwargs["lw"] == 1.2
        assert viz.plot_context.points_kwargs["s"] == 10
        assert viz.plot_context.legend_kwargs["loc"] == "best"

    def test_should_map_legacy_inputs_for_wrapper_compatibility(
        self, mock_sdata_image, caplog
    ):
        """keep legacy ctor aliases working for existing wrappers."""
        with caplog.at_level("WARNING", logger="sidus"):
            viz = VizBase(
                data=mock_sdata_image,
                images_element_id="test_hires_image",
                shapes_element_id="test_shapes",
                bb=(1, 2, 3, 4),
            )
        assert (
            "'images_element_id' is deprecated use 'images' instead."
            in caplog.text
        )
        assert (
            "'shapes_element_id' is deprecated use 'shapes' instead."
            in caplog.text
        )
        assert "'bb' is deprecated use 'bbox' instead." in caplog.text

        viz.resolve()
        assert "test_hires_image" in viz.ehandler.images.element_ids()
        assert "test_shapes" in viz.ehandler.shapes.element_ids()
        #
        assert viz.ehandler.context.bbox is not None
        assert viz.ehandler.context.bbox == BBox.from_input((1, 2, 3, 4))

    def test_should_add_generic_request_with_string_element_type(
        self, mock_sdata_image
    ):
        """
        `add_request` should accept string element types via enum coercion.
        """
        viz = VizBase(data=mock_sdata_image, images="test_hires_image")
        # pylint: disable=protected-access
        viz._add_request(
            element_type="images",
            element_id="test_lowres_image",
        )
        viz.resolve()

        assert "test_lowres_image" in viz.ehandler.images.element_ids()
        assert DataElementType.IMAGES in viz.ehandler.element_types


def teardown_module():
    """Close plot handles created by tests."""
    plt.close("all")
