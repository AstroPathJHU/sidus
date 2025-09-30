"""
tests for dask utilities
"""

from sidus.tools import image_utils as iu
from sidus.tools import _dask as dt


def test_delayed_output_tiles():
    """
    Test DelayedOutputTiles
    """
    s = (2048, 2048)
    mesh = iu.Overlap2DMesh(s)
    # pylint: disable=protected-access
    sizes = dt.DelayedOutputTiles(
        (mesh._core_stops, mesh._core_starts),
        (mesh._local_stops, mesh._local_starts),
        (mesh.ny, mesh.nx),
        sizes=((1, 7), (2, 200), "downsampled_core"),
        dtypes=(float, float, float),
        background=(0, 0, 1),
    )
    #
    assert sizes.ndouts == 3
    assert sizes.get_size(0, 0, 0) == (1, 7)
    assert sizes.get_size(1, 1, 1) == (2, 200)
    assert sizes.get_size(2, 0, 0) == (256, 256)
    #
    assert sizes.get_size_type(0) == "concatenate"
    assert sizes.get_size_type(1) == "stack"
    assert sizes.get_size_type(2) == "image"
    #
    assert sizes.get_dtype(0) == float
    assert sizes.get_dtype(1) == float
    assert sizes.get_dtype(2) == float
    #
    assert sizes.get_background(0) is None
    assert sizes.get_background(1) is None
    assert sizes.get_background(2) == 1
