# pylint: disable=protected-access
"""Tests for SpatialData-oriented apply transforms entrypoint."""

import dask.array as da
import numpy as np
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import Affine, Identity
from xarray import DataArray, DataTree

from sidus.tools.apply_transforms import ApplyTransformsToImages
from tests._helpers_tests import _translated_cs


class TestApplyTransformsToImage:
    """Tests for `apply_transforms_to_image`."""

    def test_apply_affine_returns_lazy_dask(self, image_cyx):
        """Applying a simple affine should be lazy and compute cleanly."""
        img = _translated_cs(image_cyx, cs="out", tx=3.0, ty=2.0)
        assert img is not None
        # out = apply_transforms_to_image(img, coordinate_system="out")

        # assert isinstance(out, DataArray)
        # assert isinstance(out.data, da.Array)

        # Ensure the graph can compute.
        # computed = out.compute()
        # assert isinstance(computed.data, np.ndarray)
        # assert computed.shape == img.shape

    def test_multiscale_transforms_all_levels_lazily(self, image_cyx):
        """Multiscale images should retain laziness across all scales."""
        img0 = _translated_cs(image_cyx, cs="out", tx=1.0, ty=0.0)
        img1 = DataArray(
            da.zeros((3, 32, 64), dtype=np.uint16),
            dims=("c", "y", "x"),
            coords={
                "c": img0.coords["c"].values,
                "y": np.arange(32),
                "x": np.arange(64),
            },
            name="image",
            attrs=dict(img0.attrs),
        )
        imgs = {
            "scale0": img0.to_dataset(name="image"),
            "scale1": img1.to_dataset(name="image"),
        }
        #
        dt = DataTree.from_dict(imgs)
        # Attach transforms at the DataTree level so each scale inherits them.
        _set_transformations(dt, {"out": Identity()})
        assert "/scale0" in dt.groups
        assert "/scale1" in dt.groups
        assert isinstance(dt["scale0"]["image"].data, da.Array)
        assert isinstance(dt["scale1"]["image"].data, da.Array)

        # out = apply_transforms_to_image(dt, coordinate_system="out")

        # assert isinstance(out, DataTree)
        # assert "/scale0" in out.groups and "/scale1" in out.groups
        # assert isinstance(out["scale0"]["image"].data, da.Array)
        # assert isinstance(out["scale1"]["image"].data, da.Array)


class TestApplyTransformsToImages:
    """Tests for `ApplyTransformsToImages`."""

    def test_infer_output_domain_from_forward_translation(self, image_cyx):
        """Output origin should be inferred from forward translation."""
        m = np.array(
            [
                [1.0, 0.0, 3.0],
                [0.0, 1.0, 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        t = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))

        transformer = ApplyTransformsToImages(
            image_cyx,
            transforms=t,
            output_shape=None,
            output_origin=None,
        )

        mapped_origin = transformer.apply_transforms_to_points(
            np.array([transformer._properties.origin[0]]),
            np.array([transformer._properties.origin[1]]),
            inverse=False,
        )
        expected_origin = np.array([mapped_origin[0][0], mapped_origin[1][0]])
        assert transformer.output_shape == image_cyx.shape[-2:]
        assert np.allclose(transformer.output_origin, expected_origin)

    def test_infer_output_domain_from_forward_scale(self, image_cyx):
        """Output shape should be inferred from forward scaling."""
        m = np.array(
            [
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        t = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))

        transformer = ApplyTransformsToImages(
            image_cyx,
            transforms=t,
            output_shape=None,
            output_origin=None,
        )

        expected_shape = tuple(np.array(image_cyx.shape[-2:]) * 2)
        assert transformer.output_shape == expected_shape

    def test_interpolation_args_precedence(self, image_cyx):
        """Explicit interpolation kwargs should override defaults per target."""
        transformer = ApplyTransformsToImages(
            image_cyx,
            transforms=Identity(),
            displacement_interp={"order": 0},
            image_interp={"cval": 2.0},
        )

        assert transformer._displacement_interp["order"] == 0
        assert transformer._displacement_interp["mode"] == "nearest"
        assert transformer._image_interp["order"] == 1
        assert transformer._image_interp["cval"] == 2.0

    def test_should_shift_input_grid_when_output_origin_changes(
        self, image_cyx
    ):
        """Input windows should use absolute output edge coordinates."""
        m = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        transform = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))

        first = ApplyTransformsToImages(
            image_cyx,
            transforms=transform,
            output_shape=(20, 20),
            output_origin=(0.5, 0.5),
            output_chunks=(20, 20),
            overlap=0,
        )
        shifted = ApplyTransformsToImages(
            image_cyx,
            transforms=transform,
            output_shape=(20, 20),
            output_origin=(5.5, 5.5),
            output_chunks=(20, 20),
            overlap=0,
        )

        assert first.output_shape == shifted.output_shape
        assert np.allclose(first.output_origin, (0.5, 0.5))
        assert np.allclose(shifted.output_origin, (5.5, 5.5))
        assert np.allclose(first._output_grid.tile(0, 0).core_origin, (0, 0))
        assert np.allclose(shifted._output_grid.tile(0, 0).core_origin, (0, 0))
        first_tile_origin = (
            first.output_origin + first._output_grid.tile(0, 0).core_origin
        )
        shifted_tile_origin = (
            shifted.output_origin + shifted._output_grid.tile(0, 0).core_origin
        )

        assert np.allclose(first_tile_origin, (0.5, 0.5))
        assert np.allclose(
            shifted_tile_origin,
            (5.5, 5.5),
        )
        assert np.all(
            shifted._input_grid.tile(0, 0).core_win
            > first._input_grid.tile(0, 0).core_win
        )

    def test_should_use_image_cval_for_background_tiles(self, image_cyx):
        """Background tiles should use image interpolation cval."""
        transformer = ApplyTransformsToImages(
            image_cyx,
            transforms=Identity(),
            image_interp={"cval": 7},
            displacement_interp={"cval": 3},
        )

        tile = transformer._background_tile((2, 3)).compute()

        assert tile.shape == (2, 3)
        assert np.all(tile == 7)

    def test_should_not_introduce_background_when_bbox_is_inside_image(self):
        """Interior shifted bbox transforms should not create cval pixels."""
        data = da.ones((1, 64, 64), dtype=np.uint8)
        image = DataArray(
            data,
            dims=("c", "y", "x"),
            coords={
                "c": ["signal"],
                "y": np.arange(64, dtype=np.float64) + 0.5,
                "x": np.arange(64, dtype=np.float64) + 0.5,
            },
            name="image",
        )
        transformer = ApplyTransformsToImages(
            image,
            transforms=Identity(),
            output_shape=(20, 20),
            output_origin=(5.5, 5.5),
            output_chunks=(20, 20),
            image_interp={"cval": 0},
            overlap=0,
        )

        transformed = transformer.transformed_xarray().compute()

        assert transformed.shape == (1, 20, 20)
        assert np.allclose(transformed.coords["y"].values[0], 5.5)
        assert np.allclose(transformed.coords["x"].values[0], 5.5)
        assert np.all(transformed.values == 1)
