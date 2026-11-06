"""tests for properties module."""

import dask.array as da
import numpy as np
import pytest
from xarray import DataArray, Variable

from sidus.logging.exceptions import ChunkBatchSizeError, ImageDimensionalityError
from sidus.testing import ImageConfig, create_image
from sidus.utils import _images as iu


class TestImageProperties:
    """Tests for `ImageProperties`."""

    def test_defaults_to_unit_spacing_and_zero_origin_when_unset(self):
        """Unset spacing, origin, and direction default to numpy arrays, not raw lists."""
        props = iu.ImageProperties(shape=(10, 20))

        assert isinstance(props.spacing, np.ndarray)
        assert isinstance(props.origin, np.ndarray)
        assert props.as_dict == {
            "spacing": [1.0, 1.0],
            "origin": [0.0, 0.0],
            "direction": [[1.0, 0.0], [0.0, 1.0]],
        }

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            pytest.param(
                {"ndim": 2, "shape": (10, 20, 30)},
                ValueError,
                "Shape must be a tuple or list",
                id="shape",
            ),
            pytest.param(
                {"ndim": 2, "direction": [[1.0]]},
                ValueError,
                "Direction must be None",
                id="direction",
            ),
            pytest.param(
                {"ndim": 2, "spacing": [1.0]},
                ValueError,
                "Spacing must be None",
                id="spacing",
            ),
            pytest.param(
                {"ndim": 1},
                ImageDimensionalityError,
                "Unsupported spatial dimensionality: 1",
                id="ndim",
            ),
        ],
    )
    def test_raises_when_a_property_disagrees_with_the_declared_ndim(
        self, kwargs, error, match
    ):
        """Every property must agree with the spatial dimensionality it is built against."""
        with pytest.raises(error, match=match):
            iu.ImageProperties(**kwargs)

    def test_recovers_direction_and_origin_when_the_affine_is_rotated_and_anisotropic(self):
        """`from_affine` splits a rotated anisotropic affine back into its parts."""
        affine = np.array(
            [
                [0.0, -2.0, 0.0, 5.0],
                [3.0, 0.0, 0.0, 6.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

        props = iu.ImageProperties.from_affine(affine, ndim=2)

        np.testing.assert_allclose(props.affine[:2, :2], affine[:2, :2])
        np.testing.assert_allclose(props.origin, affine[:2, 3])

    def test_raises_when_zooms_disagree_with_the_affine_spacing(self):
        """A zooms argument inconsistent with the affine spacing is rejected."""
        with pytest.raises(ValueError, match="does not match header zooms"):
            iu.ImageProperties.from_affine(np.eye(3), zooms=[2.0, 2.0, 2.0])

    def test_negates_the_first_two_rows_when_the_affine_is_ras(self):
        """`from_ras_affine` converts RAS to LPS before extracting the origin."""
        affine = np.array(
            [
                [1.0, 0.0, 0.0, 5.0],
                [0.0, 1.0, 0.0, 6.0],
                [0.0, 0.0, 1.0, 7.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

        props = iu.ImageProperties.from_ras_affine(affine, ndim=2)

        np.testing.assert_allclose(props.origin, [-5.0, -6.0])

    @pytest.mark.parametrize(
        ("dims", "shape", "ndim", "pixel_shape", "channels"),
        [
            pytest.param(("c", "y", "x"), (2, 3, 4), 2, (3, 4), (0, 1), id="channel-2d"),
            pytest.param(
                ("c", "z", "y", "x"), (2, 3, 4, 5), 3, (3, 4, 5), (0, 1), id="channel-3d"
            ),
            pytest.param(("y", "x"), (4, 5), 2, (4, 5), None, id="no-channel-2d"),
            pytest.param(("z", "y", "x"), (2, 3, 4), 3, (2, 3, 4), None, id="no-channel-3d"),
        ],
    )
    def test_derives_spatial_properties_when_the_image_dims_vary(
        self, dims, shape, ndim, pixel_shape, channels
    ):
        """Only non-``c`` dims count as spatial, and a missing ``c`` reports no channels."""
        image = DataArray(np.zeros(shape), dims=dims)

        props = iu.ImageProperties.from_spatial_image(image)

        assert props.ndim == ndim
        assert props.shape == pixel_shape
        assert props.channels == channels

    def test_reads_channel_names_when_the_image_declares_channel_coordinates(self):
        """Channel coordinates are reported as-is instead of positional indices."""
        image = create_image(ImageConfig(ndim=3, dims=("c", "y", "x"), n_channels=3))

        props = iu.ImageProperties.from_spatial_image(image)

        assert props.channels == ("Channel_0", "Channel_1", "Channel_2")

    @pytest.mark.parametrize(
        ("coords", "origin", "spacing"),
        [
            pytest.param(None, [0.5, 0.5], [1.0, 1.0], id="zero-based-recentred"),
            pytest.param(
                {"y": [10.0, 12.0, 14.0], "x": [100.0, 102.0, 104.0, 106.0]},
                [10.0, 100.0],
                [2.0, 2.0],
                id="non-zero-kept",
            ),
        ],
    )
    def test_reads_origin_and_spacing_from_the_image_coordinates(
        self, coords, origin, spacing
    ):
        """A zero-based image is re-centred on pixel centres; other origins are kept."""
        image = DataArray(np.zeros((1, 3, 4)), dims=("c", "y", "x"), coords=coords)

        props = iu.ImageProperties.from_spatial_image(image)

        np.testing.assert_allclose(props.origin, origin)
        np.testing.assert_allclose(props.spacing, spacing)

    def test_returns_default_properties_when_the_image_is_none(self):
        """A missing image yields the default 2D properties."""
        props = iu.ImageProperties.from_spatial_image(None)

        assert props.ndim == 2
        assert props.shape is None
        np.testing.assert_allclose(props.origin, [0.0, 0.0])

    @pytest.mark.parametrize(
        ("dims", "shape", "match"),
        [
            pytest.param(("c", "x"), (2, 4), "dimensionality: 1", id="one-spatial-dim"),
            pytest.param(
                ("c", "t", "z", "y", "x"),
                (2, 3, 4, 5, 6),
                "dimensionality: 4",
                id="four-spatial-dims",
            ),
        ],
    )
    def test_raises_when_the_image_has_an_unsupported_spatial_dim_count(
        self, dims, shape, match
    ):
        """An image with fewer than two or more than three spatial dims is rejected."""
        image = DataArray(np.zeros(shape), dims=dims)

        with pytest.raises(ImageDimensionalityError, match=match):
            iu.ImageProperties.from_spatial_image(image)

    @pytest.mark.parametrize(
        ("ndim", "names"),
        [
            pytest.param(2, ["c", "y", "x"], id="2d"),
            pytest.param(3, ["c", "z", "y", "x"], id="3d"),
        ],
    )
    def test_lists_axes_when_ndim_varies(self, ndim, names):
        """The axes list always leads with ``c`` and includes ``z`` only for 3D."""
        assert [a["name"] for a in iu.ImageProperties(ndim=ndim).axes] == names

    def test_returns_pixel_and_physical_bounds_when_shape_is_set(self):
        """Pixel bounds span [0, shape); physical bounds extend half a pixel past centres."""
        props = iu.ImageProperties(shape=(10, 20))

        np.testing.assert_array_equal(props.bbox_pixel, [[0, 10], [0, 20]])
        np.testing.assert_allclose(props.bbox_physical, [[-0.5, 9.5], [-0.5, 19.5]])

    @pytest.mark.parametrize("bbox_attr", ["bbox_physical", "bbox_pixel"])
    def test_raises_when_bounds_are_requested_without_a_shape(self, bbox_attr):
        """Both bounding-box properties require shape to be set."""
        props = iu.ImageProperties()

        with pytest.raises(ValueError, match="Shape must be set"):
            getattr(props, bbox_attr)

    def test_builds_an_affine_from_direction_spacing_and_origin(self):
        """The affine scales the direction columns by spacing and carries origin last."""
        direction = np.array([[0.0, -1.0], [1.0, 0.0]])
        props = iu.ImageProperties(spacing=(2.0, 3.0), origin=[5.0, 6.0], direction=direction)

        np.testing.assert_allclose(
            props.affine, [[0.0, -3.0, 5.0], [2.0, 0.0, 6.0], [0.0, 0.0, 1.0]]
        )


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
    """Per-label pixel counts and bounding boxes within one raster chunk."""

    def test_boxes_are_chunk_local_when_labels_are_present(self):
        """Each label maps to its count and (y0, x0, y1, x1) box with exclusive maxima."""
        chunk = np.array([[0, 1, 1], [0, 0, 1], [2, 0, 0]], dtype=np.int32)

        assert iu.mask_bbox(chunk) == {1: (3, 0, 1, 2, 3), 2: (1, 2, 0, 3, 1)}

    def test_returns_empty_when_chunk_is_all_background(self):
        """A chunk holding only the chosen background has no labels."""
        assert not iu.mask_bbox(np.full((2, 2), 5, dtype=np.int32), background=5)


class TestLabelBounds:
    """Per-label pixel counts and bounding boxes are global across chunks."""

    @pytest.mark.parametrize("batch_size", [1, 8], ids=["one-chunk-per-batch", "all-chunks"])
    def test_bounds_are_global_when_labels_span_chunks(self, labels, batch_size):
        """Counts and (y0, x0, y1, x1) boxes match the whole raster for every batch size."""
        expected = {
            1: (8, 1, 0, 4, 3),
            2: (4, 3, 3, 5, 5),
            3: (1, 5, 2, 6, 3),
            4: (1, 5, 7, 6, 8),
        }

        assert iu.label_bounds(labels, batch_size=batch_size) == expected

    def test_background_is_excluded_when_given(self, labels):
        """The background label is skipped and zero is counted like any other label."""
        bounds = iu.label_bounds(labels, background=2)

        assert 2 not in bounds
        assert bounds[0] == (34, 0, 0, 6, 8)

    def test_returns_empty_when_raster_is_all_background(self):
        """A raster holding only the background label has no bounds."""
        assert not iu.label_bounds(da.zeros((4, 4), dtype=np.int32, chunks=2))

    def test_raises_when_batch_size_is_not_positive(self, labels):
        """A batch of zero chunks would silently visit nothing, so it is refused."""
        with pytest.raises(ChunkBatchSizeError, match="must be positive"):
            iu.label_bounds(labels, batch_size=0)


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
