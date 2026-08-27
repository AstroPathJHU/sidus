"""Unit tests for image styles and image renderer behavior."""

import pytest

from sidus.logging.exceptions import ImageCropTooSmallError
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._images import ImageRendererFactory, ImageStyle
from sidus.tools.elements._elements import SpatialContext
from sidus.tools.handlers._images import ImageHandler
from sidus.utils._spatial import BBox


class TestImageStyle:
    """Coverage for image scale selection behavior."""

    def test_return_explicit_scale_when_set(self, image_multiscale_param, plot_context):
        """Explicit style scale should bypass viewport-based scale discovery."""
        style = ImageStyle(scale="scale1")
        out = style.scale_from_extent_and_axes(image_multiscale_param, plot_context)
        assert out == "scale1"

    def test_raise_when_bbox_missing_for_scale_resolution(self, image_multiscale_param):
        """Scale resolution should fail fast when plot bbox is unavailable."""
        context = SpatialContext(coordinate_system="global", bbox=None)
        plot_context = PlotContext(context=context)
        with pytest.raises(ValueError, match="Bounding box should be provided"):
            ImageStyle().scale_from_extent_and_axes(image_multiscale_param, plot_context)

    def test_pick_first_matching_scale_by_viewport(self, image_multiscale_param, plot_context):
        """Viewport-based selection should return first fitting scale."""
        out = ImageStyle().scale_from_extent_and_axes(image_multiscale_param, plot_context)
        assert out == "/scale0"

    def test_picks_coarsest_scale_covering_viewport(self, mock_sdata_multiscale):
        """Scale selection should keep the coarsest scale that still covers the viewport.

        The pyramid has scales at 2048/1024/512 px; a 600 px viewport is covered by
        scale0 (2048 px) and scale1 (1024 px) but not scale2 (512 px), so the coarsest
        scale that still covers the viewport, scale1, should be picked.
        """
        context = SpatialContext(
            coordinate_system="global", bbox=BBox.from_input((0.0, 2048.0, 0.0, 2048.0))
        )
        plot_context = PlotContext(context=context, fig_kwargs={"figsize": (3, 3), "dpi": 200})
        out = ImageStyle().scale_from_extent_and_axes(
            mock_sdata_multiscale.images["test_hires_image"], plot_context
        )
        assert out == "/scale1"


class TestImageRenderer:
    """Coverage for image renderer integration flow."""

    @pytest.mark.parametrize(
        ("fixture_name", "expected_scale"),
        [
            ("mock_sdata_multiscale", "/scale0"),
            ("mock_sdata_image", None),
        ],
    )
    def test_return_none_scale_for_non_datatree_data(
        self, plot_context, fixture_name, expected_scale, request
    ):
        """Renderer scale lookup should return None for non-DataTree style."""
        mock_sdata = request.getfixturevalue(fixture_name)
        image_handler = ImageHandler.from_inputs(mock_sdata, shapes="test_hires_image")
        renderer = ImageRendererFactory(image_handler, plot_context, ImageStyle())
        renderer.get_scale(image_handler.get_element("test_hires_image"))
        out = renderer.style.scale
        if expected_scale is None:
            assert out is None
        else:
            assert out == "/scale0"

    @pytest.mark.parametrize(
        ("origin", "expected_extent"),
        [
            ("upper", (-0.5, 2.5, 2.5, -0.5)),
            ("lower", (-0.5, 2.5, -0.5, 2.5)),
        ],
    )
    def test_render_image_and_apply_limits(
        self, mocker, mock_sdata_multiscale, plot_context, origin, expected_extent
    ):
        """Render should draw row 0 at ymin for either origin and set limits."""
        plot_context.update_styles(origin=origin)
        plot_context.context.bbox = (0.0, 2.0, 0.0, 2.0)
        image_handler = ImageHandler.from_inputs(
            mock_sdata_multiscale, shapes="test_hires_image"
        )
        image_handler.context = plot_context.context
        get_image_spy = mocker.spy(ImageHandler, "get_image")
        renderer_factory = ImageRendererFactory(
            image_handler, plot_context, ImageStyle(kwargs={"alpha": 0.8})
        )
        renderer_cls = renderer_factory.resolve_renderer("test_hires_image")
        renderer_cls.render()
        #
        get_image_spy.assert_called_once()
        #
        assert len(plot_context.ax.images) == 1
        image = plot_context.ax.images[0]
        assert image.origin == origin
        #
        assert image.get_extent() == pytest.approx(expected_extent)
        assert plot_context.ax.get_xlim() == pytest.approx(expected_extent[:2])
        assert plot_context.ax.get_ylim() == pytest.approx(expected_extent[2:])

    def test_raise_clear_error_when_bbox_crops_below_two_pixels(self, mock_sdata_image):
        """A bbox that crops an axis to under 2 pixels should raise a clear error."""
        context = SpatialContext(
            coordinate_system="global", bbox=BBox.from_input((0, 64, 10.2, 10.8))
        )
        plot_context = PlotContext(context=context)
        plot_context.create_axes()
        image_handler = ImageHandler.from_inputs(mock_sdata_image, images="test_hires_image")
        image_handler.context = plot_context.context
        renderer_factory = ImageRendererFactory(
            images=image_handler, plot_context=plot_context, style=ImageStyle()
        )
        with pytest.raises(ImageCropTooSmallError, match="at least 2 pixels"):
            renderer_factory.resolve_renderer("test_hires_image").render()
