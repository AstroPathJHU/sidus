"""Test methods for reading image data."""

import numpy as np
import pytest
import zarr
from xarray import DataArray, DataTree

from sidus.io.loaders._images import ImageReader, read_image
from sidus.logging.exceptions import _image_io_errors
from tests._helpers_tests import (
    create_displacement_zarr,
    create_ome_zarr,
    create_xarray_zarr,
)


class TestImageReader:
    """Tests for ImageReader class."""

    @pytest.mark.parametrize(
        "image_type", ["dataarray", "datatree", "ome_zarr"]
    )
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

    def _coordinate_system_assertions(self, image, sf):
        #
        assert "transform_dict" in image.attrs
        assert isinstance(image.attrs["transform_dict"], list)
        assert len(image.attrs["transform_dict"]) == 2
        #
        if sf:
            assert image.attrs["transform_dict"][0]["type"] == "scale"
            assert image.attrs["transform_dict"][0]["scale"] == sf
        else:
            assert image.attrs["transform_dict"][0]["type"] == "identity"
        #
        assert image.attrs["transform_dict"][0]["output"]["name"] == "physical"
        #
        assert image.attrs["transform_dict"][1]["type"] == "identity"
        assert image.attrs["transform_dict"][1]["output"]["name"] == "global"
        #
        for t in image.attrs["transform_dict"]:
            t["input"]["name"] = "intrinsic"
            input_axes = t["input"]["axes"]
            assert [axis["name"] for axis in input_axes] == ["y", "x"]
            output_axes = t["output"]["axes"]
            assert [axis["name"] for axis in output_axes] == ["y", "x"]

    def _datatree_assertions(self, image: DataTree):
        #
        assert isinstance(image, DataTree)
        assert image["scale0"].image.shape == (4, 512, 512)
        assert image["scale1"].image.shape == (4, 256, 256)
        assert image["scale2"].image.shape == (4, 128, 128)
        # check the y and x coordinates at index 0 are .5 * spacing
        for i, sc in enumerate(image):
            y_coord = image[sc].image.coords["y"].values[0]
            x_coord = image[sc].image.coords["x"].values[0]
            assert np.isclose(y_coord, 0.5 * (2**i))
            assert np.isclose(x_coord, 0.5 * (2**i))


class TestReadImage:
    """Tests for read_image function."""

    def _coordinate_system_assertions(self, image, sf):
        #
        assert "transform_dict" in image.attrs
        assert isinstance(image.attrs["transform_dict"], list)
        assert len(image.attrs["transform_dict"]) == 2
        #
        if sf:
            assert image.attrs["transform_dict"][0]["type"] == "scale"
            assert image.attrs["transform_dict"][0]["scale"] == sf
        else:
            assert image.attrs["transform_dict"][0]["type"] == "identity"
        #
        assert image.attrs["transform_dict"][0]["output"]["name"] == "physical"
        #
        assert image.attrs["transform_dict"][1]["type"] == "identity"
        assert image.attrs["transform_dict"][1]["output"]["name"] == "global"
        #
        for t in image.attrs["transform_dict"]:
            t["input"]["name"] = "intrinsic"
            input_axes = t["input"]["axes"]
            assert [axis["name"] for axis in input_axes] == ["y", "x"]
            output_axes = t["output"]["axes"]
            assert [axis["name"] for axis in output_axes] == ["y", "x"]

    def _datatree_assertions(self, image: DataTree):
        #
        assert isinstance(image, DataTree)
        assert image["scale0"].image.shape == (4, 512, 512)
        assert image["scale1"].image.shape == (4, 256, 256)
        assert image["scale2"].image.shape == (4, 128, 128)
        # check the y and x coordinates at index 0 are .5 * spacing
        for i, sc in enumerate(image):
            y_coord = image[sc].image.coords["y"].values[0]
            x_coord = image[sc].image.coords["x"].values[0]
            assert np.isclose(y_coord, 0.5 * (2**i))
            assert np.isclose(x_coord, 0.5 * (2**i))

    @pytest.mark.parametrize("transpose", [False, True])
    @pytest.mark.parametrize("scale", [None, {"y": [0.49], "x": [0.49]}])
    def test_read_dataarray_image(self, tmp_path, transpose, scale):
        """Test reading an xarray DataArray image."""
        test_store = create_xarray_zarr(
            tmp_path, transpose_dims=transpose, scale=scale
        )
        image = read_image(test_store)
        assert image.dims == ("c", "y", "x")
        assert image.shape == (4, 512, 512)
        #
        sf = [scale["y"][0], scale["x"][0]] if scale else None
        self._coordinate_system_assertions(image, sf)

    @pytest.mark.parametrize("transpose", [False, True])
    @pytest.mark.parametrize("scale", [None, {"y": [0.49], "x": [0.49]}])
    def test_read_datatree_image(self, tmp_path, transpose, scale):
        """Test reading a multiscale xarray DataArray image."""
        #
        test_store = create_xarray_zarr(
            tmp_path, transpose_dims=transpose, multiscale=True, scale=scale
        )
        image = read_image(test_store)
        self._datatree_assertions(image)
        #
        sf = [scale["y"][0], scale["x"][0]] if scale else None
        self._coordinate_system_assertions(image["scale0"].image, sf)

    def test_read_ome_zarr_image(self, tmp_path):
        """Test reading an OME-ZARR image."""
        test_store = create_ome_zarr(tmp_path)
        image = read_image(test_store)
        self._datatree_assertions(image)
        sf = [0.5, 0.5]
        self._coordinate_system_assertions(image["scale0"].image, sf)

    def test_read_displacement_field_ome_zarr(self, tmp_path):
        """Test reading an OME-ZARR image with displacement fields."""
        zarr_path = create_displacement_zarr(tmp_path)
        result = read_image(zarr_path)

        assert isinstance(result, DataArray)

        assert result.dims == ("c", "y", "x")
        assert result.shape == (2, 512, 512)

        assert len(result.coords["c"].values) == 2

        np.testing.assert_allclose(
            result.coords["y"].values[:3],
            np.array([2, 6, 10]),
        )

        np.testing.assert_allclose(
            result.coords["x"].values[:4],
            np.array([2, 6, 10, 14]),
        )

        assert result.attrs["transform_dict"][0]["type"] == "identity"
        assert result.attrs["transform_dict"][0]["output"]["name"] == "global"
        assert len(result.attrs["transform_dict"]) == 1


class TestReadImageErrors:
    """Regression tests for image-loader exception paths."""

    def test_raise_invalid_omezarr_metadata_when_missing_multiscale(
        self, tmp_path
    ):
        """Should raise combined OME-Zarr metadata-count error."""
        test_store = create_ome_zarr(tmp_path, use_multiscales=False)

        with pytest.raises(
            _image_io_errors.InvalidOMEZarrMetadataCountError,
            match="Expected exactly one multiscale definition",
        ):
            read_image(test_store)

    def test_raise_multiple_displacement_when_multiple_coordinate_systems(
        self, tmp_path
    ):
        """Should raise displacement metadata multiplicity error."""
        zarr_path = create_displacement_zarr(tmp_path)
        store = zarr.open_group(zarr_path.parent, mode="a")
        ome = store["displacements"].attrs["ome"]
        ome["coordinateSystems"] = [
            ome["coordinateSystems"][0],
            ome["coordinateSystems"][0],
        ]
        store["displacements"].attrs["ome"] = ome

        with pytest.raises(
            _image_io_errors.MultipleDisplacementMetadataEntriesError,
            match="coordinateSystems",
        ):
            read_image(zarr_path)

    def test_raise_missing_transform_when_transform_missing_output(
        self, tmp_path
    ):
        """Should include transform context when output/input is missing."""
        test_store = create_ome_zarr(tmp_path)
        root = zarr.open_group(test_store, mode="a")
        ome = root.attrs["ome"]
        ome["multiscales"][0]["coordinateTransformations"] = [
            {"type": "scale", "scale": [2.0, 2.0]},
            {"type": "scale", "scale": [2.0, 2.0]},
        ]
        root.attrs["ome"] = ome

        with pytest.raises(
            _image_io_errors.MissingTransformCoordinateSystemsError,
            match="must define both 'input' and 'output'",
        ):
            read_image(test_store)
