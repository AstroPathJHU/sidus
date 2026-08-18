"""tests for properties module."""

import dask.array as da
import numpy as np
import pytest
from xarray import DataArray, Variable

from sidus.utils import _images as iu
from tests._factories import ImageConfig, create_image


class TestImageProperties:
    """Tests for `ImageProperties`."""

    @pytest.mark.parametrize(
        ("ndim", "dims"),
        [(3, ("c", "y", "x")), (4, ("c", "z", "y", "x"))],
    )
    def test_imageproperties(self, ndim, dims):
        """Test ImageProperties."""
        image = create_image(ImageConfig(ndim=ndim, dims=dims))
        #
        assert image.ndim == ndim
        #
        props = iu.ImageProperties.from_spatial_image(image)
        #
        assert props.ndim == ndim - 1
        assert np.allclose(props.origin, np.array([0.5] * (ndim - 1)))
        assert np.allclose(props.spacing, np.array([1.0] * (ndim - 1)))

    def test_default_spacing_and_origin_should_be_numpy_arrays(self):
        """Unset spacing/origin default to numpy arrays, not raw lists."""
        props = iu.ImageProperties(shape=(10, 20))
        assert isinstance(props.spacing, np.ndarray)
        assert isinstance(props.origin, np.ndarray)
        assert props.as_dict == {
            "spacing": [1.0, 1.0],
            "origin": [0.0, 0.0],
            "direction": [[1.0, 0.0], [0.0, 1.0]],
        }
        bbox = props.bbox_physical
        assert np.allclose(bbox, [[-0.5, 9.5], [-0.5, 19.5]])

    def test_affine_should_build_homogeneous_matrix_from_direction_spacing_origin(self):
        """Affine combines direction, spacing (columns), and origin (last column)."""
        direction = np.array([[0.0, -1.0], [1.0, 0.0]])
        props = iu.ImageProperties(spacing=(2.0, 3.0), origin=[5.0, 6.0], direction=direction)
        expected = np.array(
            [
                [0.0, -3.0, 5.0],
                [2.0, 0.0, 6.0],
                [0.0, 0.0, 1.0],
            ]
        )
        assert np.allclose(props.affine, expected)

    def test_from_affine_should_round_trip_rotated_anisotropic_affine(self):
        """from_affine recovers direction/origin from a rotated anisotropic affine."""
        affine = np.array(
            [
                [0.0, -2.0, 0.0, 5.0],
                [3.0, 0.0, 0.0, 6.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        props = iu.ImageProperties.from_affine(affine, ndim=2)
        assert np.allclose(props.affine[:2, :2], affine[:2, :2])
        assert np.allclose(props.origin, affine[:2, 3])

    def test_from_affine_should_raise_for_zooms_mismatch(self):
        """A zooms argument inconsistent with the affine spacing raises ValueError."""
        affine = np.eye(3)
        with pytest.raises(ValueError, match="does not match header zooms"):
            iu.ImageProperties.from_affine(affine, zooms=[2.0, 2.0, 2.0])

    def test_from_ras_affine_should_flip_sign_of_first_two_rows(self):
        """RAS-to-LPS conversion negates the first two rows before extraction."""
        affine = np.array(
            [
                [1.0, 0.0, 0.0, 5.0],
                [0.0, 1.0, 0.0, 6.0],
                [0.0, 0.0, 1.0, 7.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        props = iu.ImageProperties.from_ras_affine(affine, ndim=2)
        assert np.allclose(props.origin, [-5.0, -6.0])

    def test_axes_should_include_z_only_for_3d(self):
        """The axes list includes a z entry only when ndim represents 3D data."""
        axes_2d = iu.ImageProperties(ndim=2).axes
        axes_3d = iu.ImageProperties(ndim=3).axes
        assert [a["name"] for a in axes_2d] == ["c", "y", "x"]
        assert [a["name"] for a in axes_3d] == ["c", "z", "y", "x"]

    def test_shape_setter_should_reject_wrong_length(self):
        """Shape must match ndim in length."""
        with pytest.raises(ValueError, match="Shape must be a tuple or list"):
            iu.ImageProperties(ndim=2, shape=(10, 20, 30))

    def test_direction_setter_should_reject_undersized_input(self):
        """Direction smaller than (ndim, ndim) raises ValueError."""
        with pytest.raises(ValueError, match="Direction must be None"):
            iu.ImageProperties(ndim=2, direction=[[1.0]])

    def test_spacing_setter_should_reject_undersized_input(self):
        """Spacing shorter than ndim raises ValueError."""
        with pytest.raises(ValueError, match="Spacing must be None"):
            iu.ImageProperties(ndim=2, spacing=[1.0])

    def test_bbox_pixel_should_span_zero_to_shape(self):
        """Pixel bounding box spans [0, shape) along each dimension."""
        props = iu.ImageProperties(shape=(10, 20))
        assert np.array_equal(props.bbox_pixel, np.array([[0, 10], [0, 20]]))

    @pytest.mark.parametrize("bbox_attr", ["bbox_physical", "bbox_pixel"])
    def test_bbox_should_raise_when_shape_unset(self, bbox_attr):
        """Both bounding-box properties require shape to be set."""
        props = iu.ImageProperties()
        with pytest.raises(ValueError, match="Shape must be set"):
            getattr(props, bbox_attr)

    def test_from_spatial_image_none_should_return_default_properties(self):
        """Passing None returns default 2D ImageProperties."""
        props = iu.ImageProperties.from_spatial_image(None)
        assert props.ndim == 2
        assert np.allclose(props.origin, [0.0, 0.0])

    def test_from_spatial_image_should_use_actual_origin_when_nonzero(self):
        """Non-zero coordinate origins are used as-is (no re-centering)."""
        image = DataArray(
            np.zeros((1, 3, 4)),
            dims=("c", "y", "x"),
            coords={"y": [10.0, 12.0, 14.0], "x": [100.0, 102.0, 104.0, 106.0]},
        )
        props = iu.ImageProperties.from_spatial_image(image)
        assert np.allclose(props.origin, [10.0, 100.0])
        assert np.allclose(props.spacing, [2.0, 2.0])


# pylint: disable=protected-access
class TestImageHelpers:
    """Tests for image helper functions."""

    def test_compute_coordinates_should_use_half_pixel_centers(self):
        """Coordinates are assigned to pixel centers by default."""
        image = DataArray(np.zeros((1, 2, 3)), dims=("c", "y", "x"))

        out = iu._compute_coordinates(image)

        assert np.allclose(out.coords["y"].values, [0.5, 1.5])
        assert np.allclose(out.coords["x"].values, [0.5, 1.5, 2.5])

    def test_compute_coordinates_should_scale_to_reference_shape(self):
        """Reference shapes adjust coordinates by relative image spacing."""
        image = DataArray(np.zeros((1, 2, 4)), dims=("c", "y", "x"))

        out = iu._compute_coordinates(image, reference_shape=(8, 8))

        assert np.allclose(out.coords["y"].values, [2.0, 6.0])
        assert np.allclose(out.coords["x"].values, [1.0, 3.0, 5.0, 7.0])

    @pytest.mark.parametrize(
        ("image", "dims", "expected_shape"),
        [
            (np.zeros((5, 6, 2)), ["y", "x", "c"], (2, 5, 6)),
            (da.zeros((5, 2, 6)), ["y", "c", "x"], (2, 5, 6)),
        ],
    )
    def test_validate_image_dims_should_move_channel_axis_to_front(
        self, image, dims, expected_shape
    ):
        """Array inputs are reordered so channel is the first dimension."""
        out = iu._validate_image_dims(image, input_dims=dims)
        assert out.shape == expected_shape

    def test_validate_image_dims_should_transpose_dataarray_by_named_dims(self):
        """DataArray inputs are transposed using dimension names."""
        image = DataArray(np.zeros((4, 5, 2)), dims=("y", "x", "c"))

        out = iu._validate_image_dims(image)
        assert out.dims == ("c", "y", "x")
        assert out.shape == (2, 4, 5)

    def test_validate_image_dims_should_pass_through_2d_images(self):
        """2D images (already y, x) are returned unchanged."""
        image = np.zeros((4, 5))
        assert iu._validate_image_dims(image) is image

    @pytest.mark.parametrize(
        "dims",
        [("c", "y", "x"), ("c", "z", "y", "x")],
        ids=["3d", "4d"],
    )
    def test_validate_image_dims_should_pass_through_correctly_ordered_dataarray(self, dims):
        """DataArrays already in (c, [z,] y, x) order are returned unchanged."""
        image = DataArray(np.zeros(tuple(range(2, 2 + len(dims)))), dims=dims)
        out = iu._validate_image_dims(image)
        assert out is image

    def test_validate_image_dims_should_transpose_4d_dataarray_by_named_dims(self):
        """4D DataArrays are transposed to (c, z, y, x) using dimension names."""
        image = DataArray(np.zeros((3, 4, 5, 2)), dims=("z", "y", "x", "c"))
        out = iu._validate_image_dims(image)
        assert out.dims == ("c", "z", "y", "x")
        assert out.shape == (2, 3, 4, 5)

    def test_validate_image_dims_should_reject_unsupported_type(self):
        """A 3D+ array-like that is not ndarray, dask array, or DataArray raises TypeError."""
        variable = Variable(dims=("c", "y", "x"), data=np.zeros((2, 3, 4)))
        with pytest.raises(TypeError, match="Unsupported image type"):
            iu._validate_image_dims(variable)

    def test_validate_image_dims_should_return_image_when_channel_axis_already_first(self):
        """Array inputs already channel-first are returned unchanged."""
        image = np.zeros((2, 5, 6))
        out = iu._validate_image_dims(image, input_dims=["c", "y", "x"])
        assert out is image

    @pytest.mark.parametrize(
        ("scale", "expected"),
        [
            (0, "/scale0"),
            ("scale1", "scale1"),
            ("/scale0", "/scale0"),
            ("scale0", "/scale0"),
        ],
    )
    def test_validate_image_scale_should_resolve_supported_names(self, scale, expected):
        """Scale lookup accepts numeric, slash-prefixed, and plain labels."""
        out = iu._validate_image_scale(["/scale0", "scale1"], scale=scale)
        assert out == expected

    def test_validate_image_dims_should_reject_unsupported_shape(self):
        """Image arrays must be between two and four dimensions."""
        with pytest.raises(ValueError, match="Unsupported image shape"):
            iu._validate_image_dims(np.zeros((1, 2, 3, 4, 5)))

    def test_validate_image_scale_should_raise_for_missing_scale(self):
        """Missing scale values raise with possible scale names."""
        with pytest.raises(ValueError, match="scale 2 not found"):
            iu._validate_image_scale(["/scale0", "scale1"], scale=2)

    @pytest.mark.parametrize(
        ("image", "scale"),
        [(["/scale0", "scale1"], None), (DataArray(np.zeros((2, 2))), 0)],
    )
    def test_validate_image_scale_should_return_none_when_not_applicable(self, image, scale):
        """A None scale, or a non-multiscale image, resolves to None."""
        assert iu._validate_image_scale(image, scale=scale) is None

    def test_cache_display_limits_should_assign_per_channel_min_max(self):
        """Per-channel min/max are cached as `vmin`/`vmax` coordinates."""
        data = np.stack([np.full((3, 3), 1.0), np.full((3, 3), 5.0)])
        data[0, 0, 0] = 0.0
        data[1, 0, 0] = 9.0
        image = DataArray(data, dims=("c", "y", "x"))

        out = iu.cache_display_limits(image)

        assert np.allclose(out.coords["vmin"].values, [0.0, 5.0])
        assert np.allclose(out.coords["vmax"].values, [1.0, 9.0])


class TestMaskBbox:
    """Tests for `iu.mask_bbox`."""

    def test_mask_bbox(self):
        """Test mask_bbox with various mask scenarios."""
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:8, 3:9] = True
        bbox = iu.mask_bbox(mask)
        assert bbox == (2, 3, 8, 9)

    def test_mask_bbox_empty(self):
        """Test mask_bbox with an empty mask."""
        mask = np.zeros((5, 5), dtype=bool)
        bbox = iu.mask_bbox(mask)
        assert bbox is None

    def test_mask_bbox_single_pixel(self):
        """Test mask_bbox with one pixel mask."""
        mask = np.zeros((5, 5), dtype=bool)
        mask[3, 4] = True
        bbox = iu.mask_bbox(mask)
        assert bbox == (3, 4, 4, 5)

    def test_mask_bbox_full(self):
        """Test mask_bbox with a full mask."""
        mask = np.ones((4, 6), dtype=bool)
        bbox = iu.mask_bbox(mask)
        assert bbox == (0, 0, 4, 6)


class TestColorConversion:
    """Tests for `iu.get_channel_axis` and `iu.rgb_to_gray`."""

    def test_rgb_to_gray_should_convert_channel_last_rgb(self):
        """RGB (H, W, 3) images are converted to (H, W) grayscale."""
        image = np.zeros((6, 7, 3), dtype=np.uint8)
        image[..., 0] = 255
        out = iu.rgb_to_gray(image)
        assert out.shape == (6, 7)
        assert np.allclose(out, 255 * 0.2989)

    def test_rgb_to_gray_should_ignore_alpha_channel(self):
        """RGBA images are converted ignoring the alpha channel."""
        image = np.zeros((6, 7, 4), dtype=np.uint8)
        image[..., 3] = 255  # fully transparent alpha, should not affect result
        out = iu.rgb_to_gray(image)
        assert out.shape == (6, 7)
        assert np.allclose(out, 0.0)

    def test_rgb_to_gray_should_convert_channel_first_rgb(self):
        """Channel-first (3, H, W) images are converted to (H, W) grayscale."""
        image = np.zeros((3, 6, 7), dtype=np.uint8)
        image[0] = 255
        out = iu.rgb_to_gray(image)
        assert out.shape == (6, 7)
        assert np.allclose(out, 255 * 0.2989)

    def test_rgb_to_gray_should_pass_through_2d_images(self):
        """2D images are returned unchanged."""
        image = np.arange(20, dtype=np.uint8).reshape(4, 5)
        out = iu.rgb_to_gray(image)
        assert out is image

    def test_rgb_to_gray_should_reject_unsupported_channel_count(self):
        """An unsupported number of channels raises ValueError."""
        image = np.zeros((2, 6, 7), dtype=np.uint8)
        with pytest.raises(ValueError, match="Unsupported number of channels"):
            iu.rgb_to_gray(image)


class TestImagePolarity:
    """Tests for `iu.get_image_polarity`."""

    def test_should_classify_bright_background(self):
        """A majority-white image is classified as bright."""
        img = np.full((10, 10), 250, dtype=np.uint8)
        img[2:4, 2:4] = 10
        assert iu.get_image_polarity(img) == "bright"

    def test_should_classify_dark_background(self):
        """A majority-black image is classified as dark."""
        img = np.zeros((10, 10), dtype=np.uint8)
        img[2:4, 2:4] = 250
        assert iu.get_image_polarity(img) == "dark"

    def test_should_raise_when_background_is_ambiguous(self):
        """Mid-range images with no clear background raise ValueError."""
        img = np.full((10, 10), 128, dtype=np.uint8)
        with pytest.raises(ValueError, match="ambiguous"):
            iu.get_image_polarity(img)

    @pytest.mark.parametrize("polarity", ["bright", "dark"])
    def test_should_return_explicit_polarity_without_analysis(self, polarity):
        """An explicit `image_polarity` is returned directly, bypassing analysis."""
        img = np.full((4, 4), 128, dtype=np.uint8)
        assert iu.get_image_polarity(img, image_polarity=polarity) == polarity

    def test_should_reject_invalid_explicit_polarity(self):
        """An invalid explicit `image_polarity` raises ValueError."""
        img = np.zeros((4, 4), dtype=np.uint8)
        with pytest.raises(ValueError, match="must be either 'bright' or 'dark'"):
            iu.get_image_polarity(img, image_polarity="sideways")

    def test_should_subsample_large_images_with_integer_seed(self):
        """Images larger than `max_pixels` are subsampled using an integer seed."""
        img = np.zeros((10, 10), dtype=np.uint8)
        img[5:, 5:] = 255
        result = iu.get_image_polarity(img, max_pixels=10, rng=0)
        assert result in ("bright", "dark")


class TestImsizeFilter:
    """Tests for `iu.imsize_filter`."""

    def test_should_keep_only_blobs_at_or_above_size(self):
        """Blobs smaller than `size` are removed; larger blobs are kept."""
        im = np.zeros((10, 10), dtype=np.uint8)
        im[1:3, 1:3] = 1  # 4px blob, below size
        im[5:9, 5:9] = 1  # 16px blob, at/above size
        out = iu.imsize_filter(im, size=10)
        assert out.dtype == np.uint8
        assert out[1:3, 1:3].sum() == 0
        assert out[5:9, 5:9].sum() == 16


class TestRescaleImage:
    """Tests for `iu._parse_rescale_factors` and `iu.rescale_image`."""

    def _get_test_image(self):
        """Helper to create a test image."""
        img = np.zeros((12, 24), dtype=np.uint8)
        img[3:9, 6:18] = 1
        return img

    def test_rescale_image_preserves_foreground_shape(self):
        """Test that rescale_image preserves the shape after scaling."""
        img = self._get_test_image()
        # Downscale by 0.5
        out = iu.rescale_image(img, input_scale=1.0, output_scale=2.0)
        # The foreground region should shrink proportionally
        rows = np.any(out, axis=1)
        cols = np.any(out, axis=0)
        #
        ymin = rows.argmax()
        ymax = len(rows) - rows[::-1].argmax()
        xmin = cols.argmax()
        xmax = len(cols) - cols[::-1].argmax()
        # Expect roughly half the size
        assert (ymax - ymin) == 3
        assert (xmax - xmin) == 6

    def test_rescale_image_upscale(self):
        """Test that rescale_image correctly upscales the image."""
        img = self._get_test_image()
        # upscale by 0.5
        out = iu.rescale_image(img, input_scale=1.0, output_scale=0.5)
        # The foreground region should shrink proportionally
        rows = np.any(out, axis=1)
        cols = np.any(out, axis=0)
        #
        ymin = rows.argmax()
        ymax = len(rows) - rows[::-1].argmax()
        xmin = cols.argmax()
        xmax = len(cols) - cols[::-1].argmax()
        # Expect roughly half the size
        assert (ymax - ymin) == 12
        assert (xmax - xmin) == 24

    def test_rescale_image_should_use_explicit_output_shape(self):
        """An explicit `output_shape` is used directly instead of scale factors."""
        img = self._get_test_image()
        out = iu.rescale_image(img, output_shape=(6, 12))
        assert out.shape == (6, 12)

    def test_rescale_image_should_raise_when_missing_required_args(self):
        """Neither `output_shape` nor input/output scale raises ValueError."""
        img = self._get_test_image()
        with pytest.raises(ValueError, match="Either output_shape or both"):
            iu.rescale_image(img)

    @pytest.mark.parametrize("interp", [None, "nearest", "linear", "cubic", "area", "lanczos"])
    def test_rescale_image_should_apply_each_interp_method_when_not_mask(self, interp):
        """Each supported `interp` key resizes non-mask images without error."""
        img = self._get_test_image().astype(np.float32)
        out = iu.rescale_image(img, output_shape=(6, 12), interp=interp, is_mask=False)
        assert out.shape == (6, 12)
        assert out.dtype == np.float32


class TestCoverage:
    """Tests for integral-image based coverage utilities."""

    def test_rect_sum_and_compute_coverage_basic(self):
        """Test rect_sum and compute_coverage with simple ranges."""
        # Create a simple mask and its integral image
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:4, 2:5] = 1
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        # Test rect_sum for a known rectangle
        y0, x0, y1, x1 = 1, 2, 4, 5
        expected_sum = mask[y0:y1, x0:x1].sum()
        actual_sum = iu.rect_sum(s, y0, x0, y1, x1)
        assert actual_sum == expected_sum

        # Test compute_coverage for a single region
        sy = np.array([1])
        sx = np.array([2])
        ty = np.array([4])
        tx = np.array([5])
        coverage = iu.compute_coverage(s, sy, sx, ty, tx)
        assert coverage.shape == (1,)
        assert np.isclose(coverage[0], 1.0)

    def test_rect_sum_and_compute_coverage_vectorized(self):
        """Test rect_sum and compute_coverage for multiple regions."""
        mask = np.ones((6, 6), dtype=np.uint8)
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        starts = np.array([[0, 0], [2, 2]])
        stops = np.array([[3, 3], [6, 6]])
        expected_sums = [mask[0:3, 0:3].sum(), mask[2:6, 2:6].sum()]
        actual_sums = iu.rect_sum(s, starts[:, 0], starts[:, 1], stops[:, 0], stops[:, 1])
        assert np.all(actual_sums == expected_sums)

        coverage = iu.compute_coverage(s, starts[:, 0], starts[:, 1], stops[:, 0], stops[:, 1])
        expected_areas = [(3 * 3), (4 * 4)]
        assert np.allclose(coverage, [1.0, 1.0])
        assert np.all(expected_sums == expected_areas)

    def test_compute_coverage_zero_area(self):
        """Test compute_coverage with zero-area regions."""
        mask = np.ones((4, 4), dtype=np.uint8)
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        starts = np.array([[2, 2]])
        stops = np.array([[2, 2]])  # zero area
        coverage = iu.compute_coverage(s, starts[:, 0], starts[:, 1], stops[:, 0], stops[:, 1])
        assert coverage[0] == 0.0

    def test_rect_sum_and_compute_coverage_partial_coverage(self):
        """Test compute_coverage for partial coverage."""
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:3, 1:4] = 1
        s = np.cumsum(np.cumsum(mask, axis=0), axis=1)
        s = np.pad(s, ((1, 0), (1, 0)), mode="constant")

        starts = np.array([[1, 1]])
        stops = np.array([[4, 4]])
        area = (4 - 1) * (4 - 1)
        covered = mask[1:4, 1:4].sum()
        coverage = iu.compute_coverage(s, starts[:, 0], starts[:, 1], stops[:, 0], stops[:, 1])
        assert np.isclose(coverage[0], covered / area)
