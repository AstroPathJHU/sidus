# pylint: disable=protected-access
"""Prompt 1 lifecycle tests for :mod:`sidus.plotting.viz_base`."""

import matplotlib.pyplot as plt

from sidus.plotting.viz_base import VizBase
from sidus.tools.elements._elements import DataElementType

from .._helpers_tests import _dummy_sdata


class TestVizBaseRequestLifecycle:
    """Request orchestration coverage
    for Prompt 1.
    """

    def test_should_resolve_in_constructor_and_keep_resolve_idempotent(
        self, image_cyx
    ):
        """Resolve should reuse the same handler until requests change."""
        sdata = _dummy_sdata(image=image_cyx)
        viz = VizBase(data=sdata, images="test_hires_image")

        first = viz.resolve()
        second = viz.resolve()

        assert viz._resolved is True
        assert first is second
        assert viz.ehandler is first

    def test_should_invalidate_resolved_state_when_adding_requests(
        self, image_cyx
    ):
        """Adding a request should clear cached handler and re-resolve later."""
        sdata = _dummy_sdata(image=image_cyx)
        viz = VizBase(data=sdata, images="test_hires_image")

        original = viz.resolve()
        assert "test_lowres_image" not in original.images.element_ids()

        out = viz.add_image("test_lowres_image")
        assert out is viz
        assert viz._resolved is False
        assert viz.ehandler is None

        updated = viz.resolve()
        assert updated is viz.ehandler
        assert updated is not original
        assert "test_lowres_image" in updated.images.element_ids()

    def test_should_add_shapes_request_with_helper_method(self, image_cyx):
        """`add_shapes` should append a shapes request and re-resolve."""
        sdata = _dummy_sdata(image=image_cyx)
        viz = VizBase(data=sdata, images="test_hires_image")

        viz.add_shapes("test_shapes")
        handler = viz.resolve()

        assert "test_shapes" in handler.shapes.element_ids()

    def test_should_build_plot_context_with_copied_kwarg_mappings(
        self, image_cyx
    ):
        """Plot context stores mutable kwargs as copied mappings."""
        sdata = _dummy_sdata(image=image_cyx)
        imshow_kwargs = {"alpha": 0.5}
        shapes_kwargs = {"lw": 1.2}
        points_kwargs = {"s": 10}
        legend_kwargs = {"loc": "best"}

        viz = VizBase(
            data=sdata,
            images="test_hires_image",
            imshow_kwargs=imshow_kwargs,
            shapes_kwargs=shapes_kwargs,
            points_kwargs=points_kwargs,
            legend_kwargs=legend_kwargs,
        )

        context = viz._build_plot_context(fontsize=8)
        assert context.axes_visible is True
        assert context.legend_kwargs == legend_kwargs
        assert context.imshow_kwargs == imshow_kwargs
        assert context.shapes_kwargs == shapes_kwargs
        assert context.points_kwargs == points_kwargs

        imshow_kwargs["alpha"] = 0.1
        shapes_kwargs["lw"] = 2.0
        points_kwargs["s"] = 99
        legend_kwargs["loc"] = "upper left"

        assert context.imshow_kwargs["alpha"] == 0.5
        assert context.shapes_kwargs["lw"] == 1.2
        assert context.points_kwargs["s"] == 10
        assert context.legend_kwargs["loc"] == "best"

    def test_should_map_legacy_inputs_for_wrapper_compatibility(
        self, image_cyx
    ):
        """Prompt 1 keeps legacy ctor aliases working for existing wrappers."""
        sdata = _dummy_sdata(image=image_cyx)
        viz = VizBase(
            data=sdata,
            images_element_id="test_hires_image",
            shapes_element_id="test_shapes",
            bb=(1, 2, 3, 4),
        )

        handler = viz.resolve()
        assert "test_hires_image" in handler.images.element_ids()
        assert "test_shapes" in handler.shapes.element_ids()
        assert handler.context.bbox is not None

    def test_should_add_generic_request_with_string_element_type(
        self, image_cyx
    ):
        """
        `add_request` should accept string element types via enum coercion.
        """
        sdata = _dummy_sdata(image=image_cyx)
        viz = VizBase(data=sdata, images="test_hires_image")

        viz.add_request(
            element_type="images",
            element_id="test_lowres_image",
        )
        handler = viz.resolve()

        assert "test_lowres_image" in handler.images.element_ids()
        assert DataElementType.IMAGES in handler.element_types


def teardown_module():
    """Close plot handles created by tests."""
    plt.close("all")
