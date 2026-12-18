"""Unit tests for image styles and image renderer behavior.

Scale selection is covered at the ``ImageStyle`` seam; rendering and error
behavior through ``ImageRendererFactory.resolve_renderer`` and ``render``.
"""

import pytest

from sidus.logging.exceptions import ImageCropTooSmallError
from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._images import ImageRendererFactory, ImageStyle
from sidus.testing import ImageConfig, SpatialDataConfig, create_image, create_sdata
from sidus.tools.elements._elements import SpatialContext
from sidus.tools.handlers._images import ImageHandler
from sidus.utils._spatial import BBox


class TestImageStyle:
    """Coverage for image scale selection and the ``imshow`` export."""

    @pytest.mark.parametrize(
        ("inputs", "expected"),
        [({"alpha": 0.8}, {"alpha": 0.8, "zorder": 0}), ({"zorder": 2}, {"zorder": 2})],
        ids=["default-zorder", "set-zorder"],
    )
    def test_exports_undeclared_keys_and_zorder_when_zorder_varies(self, inputs, expected):
        """Images paint at zorder 0 unless given one, beside the keys the style leaves open."""
        assert ImageStyle.from_inputs(**inputs).to_kwargs() == expected

    def test_raise_when_bbox_missing_for_scale_resolution(self, image_multiscale):
        """Scale resolution should fail fast when plot bbox is unavailable."""
        context = SpatialContext(coordinate_system="global", bbox=None)
        plot_context = PlotContext(context=context)
        with pytest.raises(ValueError, match="Bounding box should be provided"):
            ImageStyle().scale_from_extent_and_axes(image_multiscale, plot_context)

    @pytest.mark.parametrize(
        ("scale", "bbox", "picked"),
        [
            ("scale1", (0.0, 2.0, 0.0, 2.0), "scale1"),
            (None, (0.0, 2.0, 0.0, 2.0), "/scale0"),
            (None, (0.0, 2048.0, 0.0, 2048.0), "/scale1"),
        ],
        ids=["explicit", "finest-when-none-covers", "coarsest-covering"],
    )
    def test_picks_scale_when_set_or_bbox_varies(self, sdata_multiscale, scale, bbox, picked):
        """A set scale wins; else the coarsest scale covering the viewport, else the finest."""
        context = SpatialContext(coordinate_system="global", bbox=BBox.from_input(bbox))
        plot_context = PlotContext(context=context, fig_kwargs={"figsize": (3, 3), "dpi": 200})
        image = sdata_multiscale.images["test_hires_image"]
        out = ImageStyle(scale=scale).scale_from_extent_and_axes(image, plot_context)
        assert out == picked


class TestImageRenderer:
    """Coverage for image renderer integration flow."""

    @pytest.mark.parametrize(
        ("multiscale", "scale"), [(True, "/scale0"), (False, None)], ids=["tree", "array"]
    )
    def test_sets_scale_when_tree_and_none_otherwise(self, plot_context, multiscale, scale):
        """Scale lookup resolves a DataTree scale and leaves a plain array scale-less."""
        image = create_image(ImageConfig(shape=(64, 64), multiscale=multiscale))
        sdata = create_sdata(SpatialDataConfig(image=image))
        images = ImageHandler.from_inputs(sdata, images="test_hires_image")
        factory = ImageRendererFactory(images, plot_context, ImageStyle())
        factory.get_scale(images.get_element("test_hires_image"))
        assert factory.style.scale == scale

    @pytest.mark.parametrize(
        ("origin", "extent"),
        [("upper", [-0.5, 2.5, 2.5, -0.5]), ("lower", [-0.5, 2.5, -0.5, 2.5])],
        ids=["upper", "lower"],
    )
    def test_pads_extent_when_rendered(self, sdata_multiscale, plot_context, origin, extent):
        """Render draws one image at the half-pixel-padded extent for the axes' origin."""
        plot_context.update_styles(origin=origin)
        images = ImageHandler.from_inputs(sdata_multiscale, images="test_hires_image")
        images.context = plot_context.context
        factory = ImageRendererFactory(images, plot_context, ImageStyle(kwargs={"alpha": 0.8}))
        factory.resolve_renderer("test_hires_image").render()

        assert len(plot_context.ax.images) == 1
        image = plot_context.ax.images[0]
        assert image.origin == origin
        assert image.get_extent() == extent
        assert image.get_alpha() == pytest.approx(0.8)

    def test_raise_clear_error_when_bbox_crops_below_two_pixels(self, sdata_image):
        """A bbox that crops an axis to under 2 pixels should raise a clear error."""
        context = SpatialContext(
            coordinate_system="global", bbox=BBox.from_input((0, 64, 10.2, 10.8))
        )
        plot_context = PlotContext(context=context)
        image_handler = ImageHandler.from_inputs(sdata_image, images="test_hires_image")
        image_handler.context = plot_context.context
        renderer_factory = ImageRendererFactory(
            handler=image_handler, plot_context=plot_context, style=ImageStyle()
        )
        with pytest.raises(ImageCropTooSmallError, match="pixels along both axes"):
            renderer_factory.resolve_renderer("test_hires_image").render()
