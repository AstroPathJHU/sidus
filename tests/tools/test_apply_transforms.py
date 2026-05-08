"""Tests for SpatialData-oriented apply transforms entrypoint."""

import dask.array as da
import numpy as np
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import Affine, Identity
from xarray import DataArray, DataTree

from sidus.tools.apply_transforms import (
    ApplyTransformsToImages,
    apply_transforms_to_image,
)

# pylint: disable=protected-access


class TestApplyTransformsToImage:
    """Tests for `apply_transforms_to_image`."""

    @staticmethod
    def _translated_cs(
        image: DataArray,
        *,
        cs: str = "out",
        tx: float = 10.0,
        ty: float = -5.0,
    ):
        """Attach a simple 2D translation transform for a coordinate system."""
        m = np.array(
            [
                [1.0, 0.0, tx],
                [0.0, 1.0, ty],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        t = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))
        _set_transformations(image, {cs: t})
        return image

    def test_apply_affine_returns_lazy_dask(self, image_cyx):
        """Applying a simple affine should be lazy and compute cleanly."""
        img = self._translated_cs(image_cyx, cs="out", tx=3.0, ty=2.0)
        out = apply_transforms_to_image(img, coordinate_system="out")

        assert isinstance(out, DataArray)
        assert isinstance(out.data, da.Array)

        # Ensure the graph can compute.
        computed = out.compute()
        assert isinstance(computed.data, np.ndarray)
        assert computed.shape == img.shape

    def test_multiscale_transforms_all_levels_lazily(self, image_cyx):
        """Multiscale images should retain laziness across all scales."""
        img0 = self._translated_cs(image_cyx, cs="out", tx=1.0, ty=0.0)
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

        dt = DataTree.from_dict(
            {
                "scale0": img0.to_dataset(name="image"),
                "scale1": img1.to_dataset(name="image"),
            }
        )
        # Attach transforms at the DataTree level so each scale inherits them.
        _set_transformations(dt, {"out": Identity()})

        out = apply_transforms_to_image(
            dt,
            image_element_id=dt,
            coordinate_system="out",
        )

        assert isinstance(out, DataTree)
        assert "/scale0" in out.groups and "/scale1" in out.groups
        assert isinstance(out["scale0"]["image"].data, da.Array)
        assert isinstance(out["scale1"]["image"].data, da.Array)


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
