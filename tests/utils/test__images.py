"""Test image utility functions."""

import dask.array as da
import numpy as np
import pytest
from xarray import DataArray, Variable

from sidus.logging.exceptions import ChunkBatchSizeError, ImageDimensionalityError
from sidus.utils import _images as iu


class TestImageProperties:
    """Image properties hold spacing, origin, and direction checked against ``ndim``."""

    def test_defaults_and_bounds_when_only_shape_set(self):
        """Unset properties default to unit spacing and zero origin; bounds follow shape."""
        props = iu.ImageProperties(shape=(10, 20))
        defaults = {"spacing": [1, 1], "origin": [0, 0], "direction": [[1, 0], [0, 1]]}

        assert isinstance(props.spacing, np.ndarray)
        assert isinstance(props.origin, np.ndarray)
        assert props.as_dict == defaults
        np.testing.assert_array_equal(props.bbox_pixel, [[0, 10], [0, 20]])
        np.testing.assert_allclose(props.bbox_physical, [[-0.5, 9.5], [-0.5, 19.5]])

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"shape": (10, 20, 30)}, ValueError, "Shape must be a tuple or list"),
            ({"direction": [[1.0]]}, ValueError, "Direction must be None"),
            ({"spacing": [1.0]}, ValueError, "Spacing must be None"),
            ({"ndim": 1}, ImageDimensionalityError, "spatial dimensionality"),
        ],
        ids=["shape", "direction", "spacing", "ndim"],
    )
    def test_raises_when_property_disagrees_with_ndim(self, kwargs, error, match):
        """Every property must agree with the spatial dimensionality it is built against."""
        with pytest.raises(error, match=match):
            iu.ImageProperties(**kwargs)

    def test_affine_round_trips_when_rotated_and_anisotropic(self):
        """An affine splits into spacing, direction, and origin, and rebuilds from them."""
        affine = np.array([0, -2, 0, 5, 3, 0, 0, 6, 0, 0, 1, 0, 0, 0, 0, 1.0]).reshape(4, 4)

        props = iu.ImageProperties.from_affine(affine, ndim=2)

        np.testing.assert_array_equal(props.spacing, [3, 2])
        np.testing.assert_array_equal(props.direction, [[0, -1], [1, 0]])
        np.testing.assert_array_equal(props.origin, [5, 6])
        np.testing.assert_array_equal(props.affine, [[0, -2, 5], [3, 0, 6], [0, 0, 1]])

    def test_raises_when_zooms_disagree_with_affine_spacing(self):
        """A zooms argument inconsistent with the affine spacing is rejected."""
        with pytest.raises(ValueError, match="does not match header zooms"):
            iu.ImageProperties.from_affine(np.eye(3), zooms=[2.0, 2.0, 2.0])

    def test_first_two_rows_negated_when_affine_is_ras(self):
        """``from_ras_affine`` converts RAS to LPS before extracting the origin."""
        affine = np.eye(4)
        affine[:3, 3] = [5.0, 6.0, 7.0]

        props = iu.ImageProperties.from_ras_affine(affine, ndim=2)

        np.testing.assert_allclose(props.origin, [-5.0, -6.0])

    @pytest.mark.parametrize(
        ("dims", "shape", "ndim", "pixel_shape", "channels"),
        [
            (("c", "y", "x"), (2, 3, 4), 2, (3, 4), (0, 1)),
            (("z", "y", "x"), (2, 3, 4), 3, (2, 3, 4), None),
        ],
        ids=["channel-2d", "no-channel-3d"],
    )
    def test_spatial_properties_derived_when_dims_vary(
        self, dims, shape, ndim, pixel_shape, channels
    ):
        """Only non-``c`` dims are spatial, and a zero-based image is re-centred on pixels."""
        image = DataArray(np.zeros(shape), dims=dims)

        props = iu.ImageProperties.from_spatial_image(image)

        assert (props.ndim, props.shape, props.channels) == (ndim, pixel_shape, channels)
        np.testing.assert_array_equal(props.origin, 0.5)
        np.testing.assert_array_equal(props.spacing, 1.0)

    def test_coordinates_read_when_image_declares_them(self):
        """Declared channel names are reported, and a non-zero origin and spacing are kept."""
        coords = {"c": list("abc"), "y": [10.0, 12.0, 14.0], "x": [100.0, 102.0, 104.0, 106.0]}
        image = DataArray(np.zeros((3, 3, 4)), dims=("c", "y", "x"), coords=coords)

        props = iu.ImageProperties.from_spatial_image(image)

        assert props.channels == ("a", "b", "c")
        np.testing.assert_array_equal(props.origin, [10.0, 100.0])
        np.testing.assert_array_equal(props.spacing, [2.0, 2.0])

    @pytest.mark.parametrize("attr", ["bbox_physical", "bbox_pixel"], ids=["phys", "pix"])
    def test_defaults_without_bounds_when_image_is_none(self, attr):
        """A missing image yields default 2D properties with no shape, so bounds raise."""
        props = iu.ImageProperties.from_spatial_image(None)

        assert (props.ndim, props.shape) == (2, None)
        with pytest.raises(ValueError, match="Shape must be set"):
            getattr(props, attr)

    @pytest.mark.parametrize(
        ("ndim", "names"), [(2, ["c", "y", "x"]), (3, ["c", "z", "y", "x"])], ids=["2d", "3d"]
    )
    def test_lists_axes_when_ndim_varies(self, ndim, names):
        """The axes list always leads with ``c`` and includes ``z`` only for 3D."""
        assert [a["name"] for a in iu.ImageProperties(ndim=ndim).axes] == names


class TestImageHelpers:
    """Loader and handler helpers place coordinates, order dims, and resolve scales."""

    def test_coordinates_at_pixel_centres_when_scaled_or_not(self):
        """Coordinates sit at pixel centres, scaled to a reference shape if given."""
        # pylint: disable=protected-access
        image = DataArray(np.zeros((1, 2, 4)), dims=("c", "y", "x"))

        out = iu._compute_coordinates(image)
        ref = iu._compute_coordinates(image, reference_shape=(8, 8))

        np.testing.assert_array_equal(out.coords["y"].values, [0.5, 1.5])
        np.testing.assert_array_equal(out.coords["x"].values, [0.5, 1.5, 2.5, 3.5])
        np.testing.assert_array_equal(ref.coords["y"].values, [2.0, 6.0])
        np.testing.assert_array_equal(ref.coords["x"].values, [1.0, 3.0, 5.0, 7.0])

    @pytest.mark.parametrize(
        ("build", "shape", "dims"),
        [(np.zeros, (5, 6, 2), ["y", "x", "c"]), (da.zeros, (5, 2, 6), ["y", "c", "x"])],
        ids=["numpy", "dask"],
    )
    def test_channel_axis_moved_first_when_array_given(self, build, shape, dims):
        """Array inputs are reordered so channel is the first dimension."""
        # pylint: disable=protected-access
        out = iu._validate_image_dims(build(shape), input_dims=dims)

        assert out.shape == (2, 5, 6)

    @pytest.mark.parametrize(
        ("dims", "shape", "out_dims", "out_shape"),
        [
            (("y", "x", "c"), (4, 5, 2), ("c", "y", "x"), (2, 4, 5)),
            (("z", "y", "x", "c"), (3, 4, 5, 2), ("c", "z", "y", "x"), (2, 3, 4, 5)),
        ],
        ids=["3d", "4d"],
    )
    def test_dataarray_transposed_when_c_last(self, dims, shape, out_dims, out_shape):
        """DataArray inputs are transposed to channel-first using dimension names."""
        image = DataArray(np.zeros(shape), dims=dims)

        out = iu._validate_image_dims(image)  # pylint: disable=protected-access

        assert (out.dims, out.shape) == (out_dims, out_shape)

    @pytest.mark.parametrize(
        ("shape", "dims"),
        [((4, 5), None), ((2, 5, 6), ["c", "y", "x"])],
        ids=["2d", "c-first"],
    )
    def test_array_returned_when_2d_or_channel_first(self, shape, dims):
        """A 2D array, or one already channel-first, is returned unchanged."""
        # pylint: disable=protected-access
        image = np.zeros(shape)

        assert iu._validate_image_dims(image, input_dims=dims) is image

    @pytest.mark.parametrize("dims", [("c", "y", "x"), ("c", "z", "y", "x")], ids=["3d", "4d"])
    def test_dataarray_returned_when_already_ordered(self, dims):
        """DataArrays already in (c, [z,] y, x) order are returned unchanged."""
        image = DataArray(np.zeros(tuple(range(2, 2 + len(dims)))), dims=dims)

        assert iu._validate_image_dims(image) is image  # pylint: disable=protected-access

    def test_dims_raise_when_type_unsupported(self):
        """A 3D+ array-like that is not ndarray, dask array, or DataArray raises TypeError."""
        variable = Variable(dims=("c", "y", "x"), data=np.zeros((2, 3, 4)))

        with pytest.raises(TypeError, match="Unsupported image type"):
            iu._validate_image_dims(variable)  # pylint: disable=protected-access

    def test_dims_raise_when_shape_unsupported(self):
        """Image arrays must be between two and four dimensions."""
        with pytest.raises(ValueError, match="Unsupported image shape"):
            # pylint: disable=protected-access
            iu._validate_image_dims(np.zeros((1, 2, 3, 4, 5)))

    @pytest.mark.parametrize(
        ("scale", "expected"),
        [(0, "/scale0"), ("scale1", "scale1"), ("scale0", "/scale0"), (1, "scale1")],
        ids=["int-slash", "direct", "plain-to-slash", "int-plain"],
    )
    def test_scale_resolved_when_name_supported(self, scale, expected):
        """Scale lookup accepts numeric, slash-prefixed, and plain labels."""
        # pylint: disable=protected-access
        out = iu._validate_image_scale(["/scale0", "scale1"], scale=scale)

        assert out == expected

    def test_scale_raises_when_missing(self):
        """Missing scale values raise with possible scale names."""
        with pytest.raises(ValueError, match="not found in scales"):
            # pylint: disable=protected-access
            iu._validate_image_scale(["/scale0", "scale1"], scale=2)

    def test_scale_none_when_not_applicable(self):
        """A None scale, or a non-multiscale image, resolves to None."""
        # pylint: disable=protected-access
        assert iu._validate_image_scale(["/scale0", "scale1"], scale=None) is None
        assert iu._validate_image_scale(DataArray(np.zeros((2, 2))), scale=0) is None

    def test_display_limits_cached_when_per_channel(self):
        """Per-channel min/max are cached as ``vmin``/``vmax`` coordinates."""
        data = np.stack([np.full((3, 3), 1.0), np.full((3, 3), 5.0)])
        data[0, 0, 0] = 0.0
        data[1, 0, 0] = 9.0
        image = DataArray(data, dims=("c", "y", "x"))

        out = iu.cache_display_limits(image)

        np.testing.assert_array_equal(out.coords["vmin"].values, [0.0, 5.0])
        np.testing.assert_array_equal(out.coords["vmax"].values, [1.0, 9.0])


class TestMaskBbox:
    """Per-label pixel counts and bounding boxes within one raster chunk."""

    def test_boxes_are_chunk_local_when_labels_are_present(self):
        """Each label maps to its count and (y0, x0, y1, x1) box with exclusive maxima."""
        chunk = np.array([[0, 1, 1], [0, 0, 1], [2, 0, 0]], dtype=np.int32)

        assert iu.mask_bbox(chunk) == {1: (3, 0, 1, 2, 3), 2: (1, 2, 0, 3, 1)}

    def test_returns_empty_when_chunk_is_all_background(self):
        """A chunk holding only the chosen background has no labels."""
        assert not iu.mask_bbox(np.full((2, 2), 5, dtype=np.int32), background=5)


@pytest.mark.parametrize("labels", [(2, 3)], indirect=True, ids=["ragged-chunks"])
class TestLabelBounds:
    """Per-label pixel counts and bounding boxes are global across chunks."""

    def test_bounds_are_global_when_labels_span_chunks(self, labels):
        """Boxes match the whole raster; a given background is skipped and zero is counted."""
        boxes = [(8, 1, 0, 4, 3), (4, 3, 3, 5, 5), (1, 5, 2, 6, 3), (1, 5, 7, 6, 8)]

        assert iu.label_bounds(labels) == dict(enumerate(boxes, start=1))
        bounds = iu.label_bounds(labels, background=2)
        assert 2 not in bounds
        assert bounds[0] == (34, 0, 0, 6, 8)

    def test_raises_when_batch_size_is_not_positive(self, labels):
        """A batch of zero chunks would silently visit nothing, so it is refused."""
        with pytest.raises(ChunkBatchSizeError, match="must be positive"):
            iu.label_bounds(labels, batch_size=0)


class TestColorConversion:
    """``rgb_to_gray`` weights the colour channels of an RGB or RGBA image."""

    @pytest.mark.parametrize(
        ("n_channels", "axis"), [(3, -1), (4, -1), (3, 0)], ids=["rgb", "rgba", "rgb-c-first"]
    )
    def test_red_weighted_and_alpha_ignored_when_converted(self, n_channels, axis):
        """RGB or RGBA, channel last or first, becomes (H, W) gray; alpha has no weight."""
        image = np.zeros((6, 7, n_channels), dtype=np.uint8)
        image[..., 0] = 255
        image[..., 3:] = 255

        out = iu.rgb_to_gray(np.moveaxis(image, -1, axis))

        assert out.shape == (6, 7)
        np.testing.assert_allclose(out, 76.2195, rtol=1e-6)

    def test_image_returned_when_2d(self):
        """2D images are returned unchanged."""
        image = np.arange(20, dtype=np.uint8).reshape(4, 5)

        assert iu.rgb_to_gray(image) is image

    def test_raises_when_channel_count_unsupported(self):
        """An unsupported number of channels raises ValueError."""
        image = np.zeros((2, 6, 7), dtype=np.uint8)

        with pytest.raises(ValueError, match="Unsupported number of channels"):
            iu.rgb_to_gray(image)


class TestImagePolarity:
    """``get_image_polarity`` classifies an image's background as bright or dark."""

    @pytest.mark.parametrize(
        ("background", "patch", "expected"),
        [(250, 10, "bright"), (0, 250, "dark")],
        ids=["bright", "dark"],
    )
    def test_polarity_follows_background_when_classified(self, background, patch, expected):
        """A majority-white image is bright and a majority-black image is dark."""
        img = np.full((10, 10), background, dtype=np.uint8)
        img[2:4, 2:4] = patch

        assert iu.get_image_polarity(img) == expected

    def test_raises_when_background_is_ambiguous(self):
        """Mid-range images with no clear background raise ValueError."""
        img = np.full((10, 10), 128, dtype=np.uint8)

        with pytest.raises(ValueError, match="ambiguous"):
            iu.get_image_polarity(img)

    def test_explicit_polarity_returned_when_valid(self):
        """An explicit polarity is returned without analysis; any other value raises."""
        img = np.full((4, 4), 128, dtype=np.uint8)

        assert iu.get_image_polarity(img, image_polarity="bright") == "bright"
        assert iu.get_image_polarity(img, image_polarity="dark") == "dark"
        with pytest.raises(ValueError, match="must be either 'bright' or 'dark'"):
            iu.get_image_polarity(img, image_polarity="sideways")

    def test_classified_when_subsampled_with_integer_seed(self):
        """Images larger than ``max_pixels`` are subsampled using an integer seed."""
        img = np.zeros((10, 10), dtype=np.uint8)
        img[5:, 5:] = 255

        assert iu.get_image_polarity(img, max_pixels=10, rng=0) == "dark"


class TestImsizeFilter:
    """``imsize_filter`` removes connected blobs below a pixel count."""

    def test_small_blobs_removed_when_below_size(self):
        """Blobs smaller than ``size`` are removed; larger blobs are kept."""
        im = np.zeros((10, 10), dtype=np.uint8)
        im[1:3, 1:3] = 1
        im[5:9, 5:9] = 1

        out = iu.imsize_filter(im, size=10)

        assert out.dtype == np.uint8
        assert out[1:3, 1:3].sum() == 0
        assert out[5:9, 5:9].sum() == 16


class TestRescaleImage:
    """``rescale_image`` resizes an image by scale factors or to an explicit shape."""

    @pytest.mark.parametrize(
        ("output_scale", "shape", "count"),
        [(2.0, (6, 12), 18), (0.5, (24, 48), 288)],
        ids=["downscale", "upscale"],
    )
    def test_foreground_scales_when_rescaled(self, output_scale, shape, count):
        """The image and its foreground scale by the ratio of input to output scale."""
        img = np.zeros((12, 24), dtype=np.uint8)
        img[3:9, 6:18] = 1

        out = iu.rescale_image(img, input_scale=1.0, output_scale=output_scale)

        assert (out.shape, out.sum()) == (shape, count)

    def test_raises_when_shape_and_scales_missing(self):
        """Neither ``output_shape`` nor input/output scale raises ValueError."""
        with pytest.raises(ValueError, match="Either output_shape or both"):
            iu.rescale_image(np.zeros((12, 24), dtype=np.uint8))

    @pytest.mark.parametrize("interp", [None, "area"], ids=["default", "area"])
    def test_interp_resizes_image_when_not_mask(self, interp):
        """A supported ``interp`` key resizes a non-mask image to the given shape."""
        img = np.zeros((12, 24), dtype=np.float32)
        img[3:9, 6:18] = 1

        out = iu.rescale_image(img, output_shape=(6, 12), interp=interp, is_mask=False)

        assert (out.shape, out.dtype) == ((6, 12), np.float32)


class TestCoverage:
    """Integral-image sums give each region's covered pixel count and fraction."""

    def test_sums_and_fractions_when_regions_vary(self):
        """Full, partial, and zero-area regions sum their pixels; zero area covers nothing."""
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:4, 2:5] = 1
        s = np.pad(mask.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        sy, sx, ty, tx = np.array([[1, 0, 2], [2, 0, 2], [4, 3, 2], [5, 3, 2]])

        np.testing.assert_array_equal(iu.rect_sum(s, sy, sx, ty, tx), [9, 2, 0])
        coverage = iu.compute_coverage(s, sy, sx, ty, tx)
        np.testing.assert_allclose(coverage, [1.0, 2 / 9, 0.0], rtol=1e-6)
