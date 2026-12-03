"""Test methods for reading image data."""

import pickle

import numpy as np
import pytest
import tifffile
import zarr
from xarray import DataArray, DataTree

from sidus.io.loaders._images import ImageReader, read_image
from sidus.logging.exceptions import TIFFReadError, _image_io_errors
from sidus.shared._constants import (
    ImageIOCONST,
    SpatialCONST,
    SpatialDataCONST,
    SpatialImageCONST,
    TransformCONST,
)
from sidus.testing import ImageConfig, create_image
from sidus.testing.test_io import (
    create_displacement_zarr,
    create_ndpi,
    create_ome_zarr,
    create_xarray_zarr,
)


class TestImageReader:
    """Tests for ImageReader class."""

    @pytest.mark.parametrize("image_type", ["dataarray", "datatree", "ome_zarr"])
    def test_infer_image_type(self, tmp_path, image_type):
        """Test inferring image type from xarray DataArray."""
        test_store = None
        #
        if image_type == "ome_zarr":
            test_store = create_ome_zarr(tmp_path)
        elif image_type == "dataarray":
            test_store = create_xarray_zarr(tmp_path, multiscale=False)
        elif image_type == "datatree":
            test_store = create_xarray_zarr(tmp_path, multiscale=True)
        #
        assert ImageReader.create(test_store).type_of == image_type

    @pytest.mark.parametrize(
        ("name", "image_type"),
        [("a.ndpi", "ndpi"), ("a.ome.tif", "ome_tiff"), ("a.ome.tiff", "ome_tiff")],
        ids=["ndpi", "ome-tif", "ome-tiff"],
    )
    def test_infers_tiff_type_when_given_suffix(self, tmp_path, name, image_type):
        """A TIFF image's type is inferred from its file suffix."""
        assert ImageReader.create(tmp_path / name).type_of == image_type


class TestReadImage:
    """Tests for read_image function."""

    def _coordinate_system_assertions(self, image, sf):
        #
        assert SpatialCONST.TRANSFORM_DICT in image.attrs
        transforms = image.attrs[SpatialCONST.TRANSFORM_DICT]
        assert isinstance(transforms, list)
        assert len(transforms) == 2
        #
        to_physical, to_global = transforms
        if sf:
            assert to_physical[TransformCONST.TYPE] == TransformCONST.SCALE
            assert to_physical[TransformCONST.SCALE] == sf
        else:
            assert to_physical[TransformCONST.TYPE] == TransformCONST.IDENTITY
        #
        assert to_global[TransformCONST.TYPE] == TransformCONST.IDENTITY
        #
        outputs = [t[TransformCONST.OUTPUT][TransformCONST.NAME] for t in transforms]
        assert outputs == [SpatialCONST.PHYSICAL, SpatialDataCONST.GLOBAL_CS]
        #
        spatial_dims = list(SpatialCONST.LABEL_DIMS_2D)
        for t in transforms:
            assert t[TransformCONST.INPUT][TransformCONST.NAME] == SpatialCONST.INTRINSIC
            input_axes = t[TransformCONST.INPUT][TransformCONST.AXES]
            assert [axis[TransformCONST.NAME] for axis in input_axes] == spatial_dims
            output_axes = t[TransformCONST.OUTPUT][TransformCONST.AXES]
            assert [axis[TransformCONST.NAME] for axis in output_axes] == spatial_dims

    def _datatree_assertions(self, image: DataTree):
        #
        assert isinstance(image, DataTree)
        shapes = [(4, 512, 512), (4, 256, 256), (4, 128, 128)]
        for level, shape in enumerate(shapes):
            scale = image[f"{SpatialCONST.SCALE}{level}"]
            assert scale[SpatialImageCONST.IMAGE_KEY].shape == shape
        # check the y and x coordinates at index 0 are .5 * spacing
        for i, sc in enumerate(image):
            coords = image[sc][SpatialImageCONST.IMAGE_KEY].coords
            assert np.isclose(coords[SpatialCONST.Y].values[0], 0.5 * (2**i))
            assert np.isclose(coords[SpatialCONST.X].values[0], 0.5 * (2**i))

    @pytest.mark.parametrize("transpose", [False, True])
    @pytest.mark.parametrize("scale", [None, {SpatialCONST.Y: [0.49], SpatialCONST.X: [0.49]}])
    def test_read_dataarray_image(self, tmp_path, transpose, scale):
        """Test reading an xarray DataArray image."""
        test_store = create_xarray_zarr(tmp_path, transpose_dims=transpose, scale=scale)
        image = read_image(test_store)
        assert image.dims == SpatialCONST.IMAGE_DIMS_2D
        assert image.shape == (4, 512, 512)
        #
        sf = [scale[SpatialCONST.Y][0], scale[SpatialCONST.X][0]] if scale else None
        self._coordinate_system_assertions(image, sf)

    @pytest.mark.parametrize("transpose", [False, True])
    @pytest.mark.parametrize("scale", [None, {SpatialCONST.Y: [0.49], SpatialCONST.X: [0.49]}])
    def test_read_datatree_image(self, tmp_path, transpose, scale):
        """Test reading a multiscale xarray DataArray image."""
        #
        test_store = create_xarray_zarr(
            tmp_path, transpose_dims=transpose, multiscale=True, scale=scale
        )
        image = read_image(test_store)
        self._datatree_assertions(image)
        #
        sf = [scale[SpatialCONST.Y][0], scale[SpatialCONST.X][0]] if scale else None
        scale0 = image[SpatialImageCONST.SCALE0][SpatialImageCONST.IMAGE_KEY]
        self._coordinate_system_assertions(scale0, sf)

    def test_read_datatree_keeps_scales_when_given_in_memory(self):
        """An in-memory multiscale image reads back with each scale and its transforms."""
        tree = create_image(ImageConfig(n_channels=4, multiscale=True, transform=None))
        image = read_image(tree)
        self._datatree_assertions(image)
        #
        scale0 = image[SpatialImageCONST.SCALE0][SpatialImageCONST.IMAGE_KEY]
        self._coordinate_system_assertions(scale0, None)

    def test_read_ome_zarr_image(self, tmp_path):
        """Test reading an OME-ZARR image."""
        test_store = create_ome_zarr(tmp_path)
        image = read_image(test_store)
        self._datatree_assertions(image)
        sf = [0.5, 0.5]
        scale0 = image[SpatialImageCONST.SCALE0][SpatialImageCONST.IMAGE_KEY]
        self._coordinate_system_assertions(scale0, sf)

    def test_read_displacement_field_ome_zarr(self, tmp_path):
        """Test reading an OME-ZARR image with displacement fields."""
        zarr_path = create_displacement_zarr(tmp_path)
        result = read_image(zarr_path)

        assert isinstance(result, DataArray)

        assert result.dims == SpatialCONST.IMAGE_DIMS_2D
        assert result.shape == (2, 512, 512)

        coords = result.coords
        assert len(coords[SpatialCONST.C].values) == 2

        np.testing.assert_allclose(coords[SpatialCONST.Y].values[:3], np.array([2, 6, 10]))

        np.testing.assert_allclose(coords[SpatialCONST.X].values[:4], np.array([2, 6, 10, 14]))

        transforms = result.attrs[SpatialCONST.TRANSFORM_DICT]
        assert len(transforms) == 1
        assert transforms[0][TransformCONST.TYPE] == TransformCONST.IDENTITY
        output = transforms[0][TransformCONST.OUTPUT]
        assert output[TransformCONST.NAME] == SpatialDataCONST.GLOBAL_CS

    @pytest.mark.parametrize(
        ("scale", "translation", "y", "x"),
        [
            (None, None, [0.5, 1.5], [0.5, 1.5]),
            ([4.0, 4.0], None, [0.5, 4.5], [0.5, 4.5]),
            (None, [0.0, 0.0], [0.5, 1.5], [0.5, 1.5]),
            ([4.0, 2.0], [1.5, 0.5], [2.0, 6.0], [1.0, 3.0]),
        ],
        ids=["no-steps", "scale-only", "zero-translation", "anisotropic"],
    )
    def test_displacement_origin_adds_translation_when_steps_vary(
        self, tmp_path, scale, translation, y, x
    ):
        """A displacement field's coordinates start at the half pixel plus its translation."""
        zarr_path = create_displacement_zarr(tmp_path)
        store = zarr.open(zarr_path, mode="a")
        steps = {TransformCONST.SCALE: scale, TransformCONST.TRANSLATION: translation}
        sequence = {
            TransformCONST.TYPE: TransformCONST.SEQUENCE,
            TransformCONST.TRANSFORMATIONS: [
                {TransformCONST.TYPE: kind, kind: values}
                for kind, values in steps.items()
                if values
            ],
        }
        ome = store.attrs[ImageIOCONST.OME]
        ome[TransformCONST.COORDINATE_TRANSFORMATIONS] = [sequence]
        store.attrs[ImageIOCONST.OME] = ome

        coords = read_image(zarr_path).coords

        np.testing.assert_allclose(coords[SpatialCONST.Y].values[:2], y, rtol=1e-12)
        np.testing.assert_allclose(coords[SpatialCONST.X].values[:2], x, rtol=1e-12)

    def test_ndpi_pyramid_extends_to_target_scales_when_given(self, tmp_path):
        """An NDPI image holds its stored levels and computes the rest of ``target_scales``."""
        level0 = (np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(64, 48, 3)
        level1 = level0[::2, ::2] + 1
        path = create_ndpi(tmp_path, [level0, level1], resolution=(20000, 40000))
        image = read_image(path, target_scales=3)
        scale0, scale1 = image["scale0"]["image"], image["scale1"]["image"]
        to_physical, to_global = scale0.attrs[SpatialCONST.TRANSFORM_DICT]
        shapes = [(3, 64, 48), (3, 32, 24), (3, 16, 12)]

        assert [level["image"].shape for level in image.children.values()] == shapes
        assert scale0.coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(scale0.values, level0.transpose(2, 0, 1))
        np.testing.assert_array_equal(scale1.values, level1.transpose(2, 0, 1))
        # 10000 microns per centimeter over 40000 and 20000 pixels per centimeter in y and x
        assert to_physical[TransformCONST.SCALE] == [0.25, 0.5]
        assert to_global[TransformCONST.TYPE] == TransformCONST.IDENTITY

    @pytest.mark.parametrize("xenium_sample", [{"aligned_images": ("he",)}], indirect=True)
    def test_ome_tiff_levels_compute_when_unpickled(self, xenium_sample):
        """An OME-TIFF image's lazy levels compute their stored values after pickling."""
        image = read_image(xenium_sample / "spatial_rna" / "dataset_he_image.ome.tif")
        scale1 = pickle.loads(pickle.dumps(image["scale1"]["image"]))  # noqa: S301

        np.testing.assert_array_equal(scale1[:, 28, 40].values, [80, 81, 82])


class TestReadImageErrors:
    """Regression tests for image-loader exception paths."""

    def test_raise_invalid_omezarr_metadata_when_missing_multiscale(self, tmp_path):
        """Should raise combined OME-Zarr metadata-count error."""
        test_store = create_ome_zarr(tmp_path, use_multiscales=False)

        with pytest.raises(
            _image_io_errors.OMEZarrReadError, match="Zarr store could not be read"
        ):
            read_image(test_store)

    def test_raise_multiple_displacement_when_multiple_coordinate_systems(self, tmp_path):
        """Should raise displacement metadata multiplicity error."""
        zarr_path = create_displacement_zarr(tmp_path)
        store = zarr.open_group(zarr_path.parent, mode="a")
        ome = store["displacements"].attrs[ImageIOCONST.OME]
        system = ome[TransformCONST.COORDINATE_SYSTEMS][0]
        ome[TransformCONST.COORDINATE_SYSTEMS] = [system, system]
        store["displacements"].attrs[ImageIOCONST.OME] = ome

        with pytest.raises(
            _image_io_errors.DisplacementFieldReadError, match="coordinateSystems"
        ):
            read_image(zarr_path)

    def test_raise_missing_transform_when_transform_missing_output(self, tmp_path):
        """Should include transform context when output/input is missing."""
        test_store = create_ome_zarr(tmp_path)
        root = zarr.open_group(test_store, mode="a")
        ome = root.attrs[ImageIOCONST.OME]
        step = {TransformCONST.TYPE: TransformCONST.SCALE, TransformCONST.SCALE: [2.0, 2.0]}
        multiscale = ome[ImageIOCONST.MULTISCALES][0]
        multiscale[TransformCONST.COORDINATE_TRANSFORMATIONS] = [step, step]
        root.attrs[ImageIOCONST.OME] = ome

        with pytest.raises(
            _image_io_errors.OMEZarrTransformError, match="'Input' and 'output'"
        ):
            read_image(test_store)

    def test_raises_when_tiff_axes_unsupported(self, tmp_path):
        """A TIFF neither interleaved RGB nor channel-first is refused at read."""
        image = tmp_path / "stack.ome.tif"
        tifffile.imwrite(image, np.zeros((2, 8, 8), np.uint8), metadata={"axes": "ZYX"})
        with pytest.raises(TIFFReadError, match="neither interleaved RGB"):
            read_image(image)
