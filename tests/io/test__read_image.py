"""
Test methods for reading image data.
"""

import numpy as np
from multiscale_spatial_image import to_multiscale
import pytest
from spatial_image import to_spatial_image
from xarray import DataTree

from sidus.io._read_image import infer_image_type, read_image
from sidus.tools.synthetic_data import SyntheticTissueImageGenerator


def create_dataarray_zarr(tmp_path, transpose_dims=False, multiscale=False):
    """
    Create a synthetic image and save it as an xarray DataArray in Zarr format.
    """
    img_gen = SyntheticTissueImageGenerator(
        n_regions=3, channel_regions=[0, [1], [1, 3], 2]
    )
    #
    if transpose_dims:
        img = np.moveaxis(img_gen.image, 0, -1)
        img = to_spatial_image(img, dims=["y", "x", "c"])
    else:
        img = to_spatial_image(img_gen.image, dims=["c", "y", "x"])
    #
    test_store = tmp_path / "test_image.zarr"
    #
    if multiscale:
        img = to_multiscale(img, [2, 2])
    #
    img.to_zarr(test_store, mode="w", consolidated=False)
    #
    return test_store


@pytest.mark.parametrize("image_type", ["dataarray", "datatree"])
def test_infer_image_type(tmp_path, image_type):
    """
    Test inferring image type from xarray DataArray.
    """
    multiscale = image_type == "datatree"
    #
    test_store = create_dataarray_zarr(tmp_path, multiscale=multiscale)
    img_type = infer_image_type(test_store)
    #
    assert img_type == image_type


def test_read_dataarray_image(tmp_path):
    """
    Test reading an xarray DataArray image.
    """
    test_store = create_dataarray_zarr(tmp_path)
    image = read_image(test_store)
    assert image.dims == ("c", "y", "x")
    assert image.shape == (4, 512, 512)
    #
    test_store_transposed = create_dataarray_zarr(tmp_path, transpose_dims=True)
    image_transposed = read_image(test_store_transposed)
    assert image_transposed.dims == ("c", "y", "x")
    assert image_transposed.shape == (4, 512, 512)


def test_read_multiscale_dataarray_image(tmp_path):
    """
    Test reading a multiscale xarray DataArray image.
    """
    test_store = create_dataarray_zarr(tmp_path, multiscale=True)
    image = read_image(test_store)
    #
    assert isinstance(image, DataTree)
    assert image["scale0"].image.shape == (4, 512, 512)
    assert image["scale1"].image.shape == (4, 256, 256)
    assert image["scale2"].image.shape == (4, 128, 128)
    # check the y and x coordinates at index 0 are .5 * spacing
    for i, scale in enumerate(image):
        y_coord = image[scale].image.coords["y"].values[0]
        x_coord = image[scale].image.coords["x"].values[0]
        assert np.isclose(y_coord, 0.5 * (2**i))
        assert np.isclose(x_coord, 0.5 * (2**i))
    #
    test_store_transposed = create_dataarray_zarr(
        tmp_path / "transposed", transpose_dims=True, multiscale=True
    )
    image_transposed = read_image(test_store_transposed)
    #
    assert isinstance(image_transposed, DataTree)
    assert image_transposed["scale0"].image.shape == (4, 512, 512)
    assert image_transposed["scale1"].image.shape == (4, 256, 256)
    assert image_transposed["scale2"].image.shape == (4, 128, 128)
