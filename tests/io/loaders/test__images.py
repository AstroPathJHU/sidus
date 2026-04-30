"""
Test methods for reading image data.
"""

import numpy as np
import pytest
from xarray import DataTree

from sidus.io.loaders._images import ImageReader, read_image

from ..._helpers_tests import create_ome_zarr, create_xarray_zarr


@pytest.mark.parametrize("image_type", ["dataarray", "datatree", "ome_zarr"])
def test_infer_image_type(tmp_path, image_type):
    """
    Test inferring image type from xarray DataArray.
    """
    test_store = None
    #
    if image_type == "ome_zarr":
        test_store = create_ome_zarr(tmp_path)
    elif image_type == "dataarray":
        test_store = create_xarray_zarr(tmp_path, multiscale=False)
    elif image_type == "datatree":
        test_store = create_xarray_zarr(tmp_path, multiscale=True)
    #
    assert ImageReader.create(test_store).type == image_type


def _coordinate_system_assertions(image, sf):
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


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("scale", [None, {"y": [0.49], "x": [0.49]}])
def test_read_dataarray_image(tmp_path, transpose, scale):
    """
    Test reading an xarray DataArray image.
    """
    test_store = create_xarray_zarr(
        tmp_path, transpose_dims=transpose, scale=scale
    )
    image = read_image(test_store)
    assert image.dims == ("c", "y", "x")
    assert image.shape == (4, 512, 512)
    #
    if scale:
        sf = [scale["y"][0], scale["x"][0]]
    else:
        sf = None
    _coordinate_system_assertions(image, sf)


def _datatree_assertions(image: DataTree):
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
def test_read_datatree_image(tmp_path, transpose, scale):
    """
    Test reading a multiscale xarray DataArray image.
    """
    #
    test_store = create_xarray_zarr(
        tmp_path, transpose_dims=transpose, multiscale=True, scale=scale
    )
    image = read_image(test_store)
    _datatree_assertions(image)
    #
    if scale:
        sf = [scale["y"][0], scale["x"][0]]
    else:
        sf = None
    _coordinate_system_assertions(image["scale0"].image, sf)


def test_read_ome_zarr_image(tmp_path):
    """
    Test reading an OME-ZARR image.
    """
    test_store = create_ome_zarr(tmp_path)
    image = read_image(test_store)
    _datatree_assertions(image)
    sf = [0.5, 0.5]
    _coordinate_system_assertions(image["scale0"].image, sf)
