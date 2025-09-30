"""
tests for dask utilities
"""

import numpy as np
import pytest

from sidus.tools import image_utils as iu
from sidus.tools import _dask as dt


def test_delayed_output_tiles():
    """
    Test DelayedOutputTiles
    """
    s = (2048, 2048)
    mesh = iu.Overlap2DMesh(s)
    # pylint: disable=protected-access
    dims = dt.DelayedOutputTileData(
        (mesh._core_stops, mesh._core_starts),
        (mesh._local_stops, mesh._local_starts),
        (mesh.ny, mesh.nx),
        sizes=((1, 7), (2, 200), "downsampled_core"),
        dtypes=(float, float, float),
        background=(0, 0, 1),
    )
    #
    assert dims.ndouts == 3
    assert dims.get_size(0, 0, 0) == (1, 7)
    assert dims.get_size(1, 1, 1) == (2, 200)
    assert dims.get_size(2, 0, 0) == (256, 256)
    #
    assert dims.get_size_type(0) == "concatenate"
    assert dims.get_size_type(1) == "stack"
    assert dims.get_size_type(2) == "image"
    #
    assert dims.get_dtype(0) == float
    assert dims.get_dtype(1) == float
    assert dims.get_dtype(2) == float
    #
    assert dims.get_background(0) is None
    assert dims.get_background(1) is None
    assert dims.get_background(2) == 1


# pylint: disable=unused-argument
def dummy_func(img, tile, **kwargs):
    """Returns a tuple of arrays for multi-output."""
    return np.ones((1, 7)), np.zeros((2, 200)), np.full((256, 256), 5)


def test_delayedtiles_basic_init():
    """Test DelayedTiles basic initialization with default dims."""
    s = (512, 512)
    image = np.random.rand(*s)
    dtile = dt.DelayedTiles(
        func=dummy_func,
        image=image,
        sizes=((1, 7), (2, 200), "downsampled_core"),
        dtypes=(float, float, float),
        default_background=(0, 0, 1),
    )
    assert isinstance(dtile.dims, dt.DelayedOutputTileData)
    assert dtile.dims.ndouts == 3
    #
    assert dtile.dims.get_size(0, 0, 0) == (1, 7)
    assert dtile.dims.get_size(1, 0, 0) == (2, 200)
    assert dtile.dims.get_size(2, 0, 0) == (128, 128)
    #
    assert dtile.dims.get_size_type(0) == "concatenate"
    assert dtile.dims.get_size_type(1) == "stack"
    assert dtile.dims.get_size_type(2) == "image"
    #
    assert dtile.dims.get_background(0) is None
    assert dtile.dims.get_background(1) is None
    assert dtile.dims.get_background(2) == 1


def test_delayedtiles_with_mask_overlap_and_blocksize():
    """Test DelayedTiles with mask, overlap, and blocksize."""
    s = (256, 256)
    image = np.random.rand(*s)
    mask = np.ones(s, dtype=bool)
    dtile = dt.DelayedTiles(
        func=dummy_func,
        image=image,
        mask=mask,
        overlap=0.1,
        blocksize=(64, 64),
        sizes=("core", "overlap"),
        dtypes=(np.float32, np.float32),
    )
    #
    assert dtile.dims.ndouts == 2
    assert dtile.image.shape == s
    #
    assert dtile.dims.get_size(0, 0, 0) == (64, 64)
    assert dtile.dims.get_size(1, 0, 0) == (70, 70)
    #
    assert dtile.dims.get_size_type(0) == "image"
    assert dtile.dims.get_size_type(1) == "list"


def test_delayedtiles_set_dims_updates():
    """Test set_dims updates DelayedTiles dims."""
    s = (128, 128)
    image = np.random.rand(*s)
    dtile = dt.DelayedTiles(
        func=dummy_func,
        image=image,
        sizes="core",
        dtypes=float,
        default_background=0,
    )
    #
    dtile.set_dims(
        sizes=("core", "downsampled_core"),
        dtypes=(float, float),
        background=(0, 1),
    )
    #
    assert dtile.dims.ndouts == 2
    #
    assert dtile.dims.get_size_type(0) == "image"
    assert dtile.dims.get_size_type(1) == "image"
    #
    assert dtile.dims.get_size(0, 0, 0) == (128, 128)
    assert dtile.dims.get_size(1, 0, 0) == (32, 32)
    #
    assert dtile.dims.get_background(0) == 0
    assert dtile.dims.get_background(1) == 1


def test_delayedtiles_invalid_dtypes_background():
    """Test DelayedTiles raises error on None dtypes/background."""
    s = (64, 64)
    image = np.random.rand(*s)
    with pytest.raises(ValueError):
        dt.DelayedTiles(
            func=dummy_func,
            image=image,
            sizes="core",
            dtypes=None,
            default_background=0,
        )
    with pytest.raises(ValueError):
        dt.DelayedTiles(
            func=dummy_func,
            image=image,
            sizes="core",
            dtypes=float,
            default_background=None,
        )


def test_delayedtiles_with_multiple_images():
    """Test DelayedTiles with multiple images input."""
    s = (64, 64)
    image1 = np.random.rand(*s)
    image2 = np.random.rand(*s)
    dtile = dt.DelayedTiles(
        func=dummy_func,
        image=[image1, image2],
        sizes=("core", "downsampled_core"),
        dtypes=(float, float),
        default_background=(0, 1),
    )
    assert dtile.image.shape == s
    # pylint: disable=protected-access
    assert isinstance(dtile._images, (list, tuple))
    assert len(dtile._images) == 1
    #
    assert dtile.dims.ndouts == 2


# pylint: disable=protected-access


def test_tile_data_single_image_no_auxiliary():
    """Test _tile_data with a single image and no auxiliary images."""
    s = (32, 32)
    image = np.arange(s[0] * s[1]).reshape(s)
    dtile = dt.DelayedTiles(
        func=dummy_func,
        image=image,
        sizes="core",
        dtypes=float,
        default_background=0,
    )
    iy, ix = 0, 0
    img, tile = dtile._tile_data(iy, ix)
    # Should return the image slice and a Tile object
    assert isinstance(img, np.ndarray)
    assert hasattr(tile, "get_slice")
    # The returned image should match the tile slice
    assert np.array_equal(img, image[tile.get_slice()])


def test_tile_data_multiple_images_no_alt_coordinates():
    """Test _tile_data with multiple images and no alt_coordinates."""
    s = (32, 32)
    image1 = np.ones(s)
    image2 = np.zeros(s)
    dtile = dt.DelayedTiles(
        func=dummy_func,
        image=[image1, image2],
        sizes="core",
        dtypes=float,
        default_background=0,
    )
    iy, ix = 0, 0
    img, tile = dtile._tile_data(iy, ix)
    # Should return lists of images and tiles
    assert isinstance(img, list)
    assert isinstance(tile, list)
    assert len(img) == 2
    assert len(tile) == 2
    # Both images should match the tile slice
    for i, im in enumerate([image1, image2]):
        assert np.array_equal(img[i], im[tile[i].get_slice()])


def test_tile_data_multiple_images_with_alt_coordinates():
    """Test _tile_data with multiple images and alt_coordinates."""
    s = (16, 16)
    image1 = np.ones(s)
    image2 = np.zeros(s)
    dtile = dt.DelayedTiles(
        func=dummy_func,
        image=[image1, image2],
        sizes="core",
        dtypes=float,
        default_background=0,
    )
    # Create alt_coordinates: for each tile, a window (slice)
    alt_coords = np.empty((dtile.ny, dtile.nx), dtype=object)
    for iy in range(dtile.ny):
        for ix in range(dtile.nx):
            # Use a smaller window for alt image
            alt_coords[iy, ix] = (iy * 2, iy * 2 + 4, ix * 2, ix * 2 + 4)
    # Assign alt_coordinates to the second image
    dtile.alt_coordinates = [alt_coords]
    # Test tile (0,0)
    iy, ix = 0, 0
    img, tile = dtile._tile_data(iy, ix)
    # Should return lists of images and tiles
    assert isinstance(img, list)
    assert isinstance(tile, list)
    assert len(img) == 2
    assert len(tile) == 2
    # First image uses default tile window, second uses alt_coordinates
    assert np.array_equal(img[0], image1[tile[0].get_slice()])
    #
    y0, y1, x0, x1 = alt_coords[iy, ix]
    assert np.array_equal(img[1], image2[y0:y1, x0:x1])
