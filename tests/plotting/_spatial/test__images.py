"""Unit tests for image styles and image renderer behavior."""

import numpy as np
import pytest
from spatialdata.transformations.transformations import Identity
from xarray import DataArray

from sidus.plotting._spatial._base_styles import PlotContext
from sidus.plotting._spatial._images import ImageRendererFactory, ImageStyle
from sidus.tools.elements._elements import ImagesElement, SpatialContext


class _FakeImageAtScale:
    """Small helper object exposing `.image` for scale metadata lookup."""

    def __init__(self, image):
        self.image = image


class _FakeDataTree:
    """Minimal DataTree-like object for scale resolution tests."""

    def __init__(self, groups, mapping):
        self.groups = groups
        self._mapping = mapping

    def __getitem__(self, key):
        return self._mapping[key]


class TestImageStyle:
    """Coverage for image scale selection behavior."""

    def test_return_explicit_scale_when_set(self, plot_context):
        """Explicit style scale should bypass viewport-based scale discovery."""
        style = ImageStyle(scale="scale1")
        out = style.scale_from_bbox_and_axes(["/", "scale0"], plot_context)
        assert out == "scale1"

    def test_raise_when_bbox_missing_for_scale_resolution(self):
        """Scale resolution should fail fast when plot bbox is unavailable."""
        context = SpatialContext(coordinate_system="global", bbox=None)
        plot_context = PlotContext(context=context)
        style = ImageStyle(data={})
        with pytest.raises(ValueError, match="Bounding box should be provided"):
            style.scale_from_bbox_and_axes(["scale0"], plot_context)

    def test_pick_first_matching_scale_by_viewport(self, mocker, plot_context):
        """Viewport-based selection should return first fitting scale."""
        mocker.patch(
            "sidus.plotting._spatial._images.get_transformation",
            return_value=Identity(),
        )
        style = ImageStyle(
            data=_FakeDataTree(
                groups=["/", "scale0", "scale1"],
                mapping={
                    "scale0": _FakeImageAtScale(image="im0"),
                    "scale1": _FakeImageAtScale(image="im1"),
                },
            )
        )
        props = [
            mocker.Mock(spacing=(1000.0, 1000.0)),
            mocker.Mock(spacing=(0.1, 0.1)),
        ]
        mocker.patch(
            "sidus.plotting._spatial._images.ImageProperties.from_spatial_image",
            side_effect=props,
        )

        scales = ["/", "scale0", "scale1"]
        out = style.scale_from_bbox_and_axes(scales, plot_context)
        assert out == "scale0"


class TestImageRenderer:
    """Coverage for image renderer integration flow."""

    def test_return_none_scale_for_non_datatree_data(self, mocker, plot_context):
        """Renderer scale lookup should return None for non-DataTree style."""
        handler = mocker.Mock()
        renderer = ImageRendererFactory(handler, plot_context, ImageStyle(data="plain-image"))
        assert renderer.get_scale() is None

    @pytest.mark.parametrize(
        ("origin", "expected_extent"),
        [
            ("upper", (-0.5, 1.5, 1.5, -0.5)),
            ("lower", (-0.5, 1.5, -0.5, 1.5)),
        ],
    )
    def test_render_image_and_apply_limits(
        self, mocker, plot_context, origin, expected_extent
    ):
        """Render should draw row 0 at ymin for either origin and set limits."""
        plot_context.update_styles(origin=origin)
        image_handler = mocker.Mock()
        image_data = DataArray(
            np.zeros((2, 2), dtype=float),
            dims=("y", "x"),
            coords={"y": [0.0, 1.0], "x": [0.0, 1.0]},
        )
        image_element = ImagesElement.from_inputs(
            name="im",
            element_id="sampleid_test_hires_image",
        )
        image_handler.get_element.side_effect = [
            image_element,
            image_data,
        ]
        image_handler.get_image.return_value = image_data

        color_transform = mocker.Mock()
        color_transform.get_display_image.return_value = [[0, 1], [1, 0]]
        mocker.patch(
            "sidus.plotting._spatial._images.ColorTransform",
            return_value=color_transform,
        )

        renderer_factory = ImageRendererFactory(
            images=image_handler,
            plot_context=plot_context,
            style=ImageStyle(kwargs={"alpha": 0.8}),
        )
        mocker.patch.object(renderer_factory, "get_scale", return_value="scale0")

        renderer_cls = renderer_factory.resolve_renderer("sampleid_test_hires_image")
        renderer_cls.render()
        #
        image_handler.get_image.assert_called_once()
        assert len(plot_context.ax.images) == 1
        image = plot_context.ax.images[0]
        # image row 0 sits at y coord 0 (ymin), which imshow places at the
        # top slot for origin="upper" and the bottom slot for origin="lower".
        assert image.origin == origin
        assert image.get_extent() == pytest.approx(expected_extent)
        assert plot_context.ax.get_xlim() == pytest.approx(expected_extent[:2])
        assert plot_context.ax.get_ylim() == pytest.approx(expected_extent[2:])
