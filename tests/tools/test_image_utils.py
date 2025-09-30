"""
tests for image utilities
"""

import pytest

from sidus.tools import image_utils as iu


def test_overlap2dmesh():
    """
    Test Overlap2DMesh
    """
    s = (2048, 2048)
    mesh = iu.Overlap2DMesh(s)
    #
    assert mesh.ny == 2
    assert mesh.nx == 2
    assert mesh.tiles.shape == (2, 2)
    #
    assert mesh.tiles[0, 0].win == (0, 1126, 0, 1126)
    assert mesh.tiles[0, 0].core == (0, 1024, 0, 1024)
    #
    assert mesh.tiles[1, 1].win == (922, 2048, 922, 2048)
    assert mesh.tiles[1, 1].core == (102, 1126, 102, 1126)


def test_cosine_weights():
    """
    Test cosineweights
    """
    # uniform shape and no border input
    s = (2048, 2048)
    #
    wt = iu.raised_cosine_weights(s)
    assert wt.shape == s
    assert wt.max() == 1.0
    # Test with non-uniform shape
    s = (16, 1024)
    wt = iu.raised_cosine_weights(s)
    assert wt.shape == s
    # Test with non-uniform shape and border
    wt = iu.raised_cosine_weights(s, (8, 128))
    assert wt.shape == s
    # Test with non-uniform shape and scalar border
    with pytest.raises(ValueError):
        wt = iu.raised_cosine_weights(s, 10)
    # test with float border
    wt = iu.raised_cosine_weights(s, 0.1)
    assert wt.shape == s


def test_distance_weights():
    """
    Test distance weights
    """
    # uniform shape and no border input
    s = (2048, 2048)
    #
    wt = iu.distance_weights(s)
    assert wt.shape == s
    assert wt.max() <= 1.0
    # Test with non-uniform shape
    s = (16, 1024)
    wt = iu.distance_weights(s)
    assert wt.shape == s
    # Test with non-uniform shape and border
    wt = iu.distance_weights(s, (8, 128))
    assert wt.shape == s
    # Test with non-uniform shape and scalar border
    with pytest.raises(ValueError):
        wt = iu.distance_weights(s, 10)
    # test with float border
    wt = iu.distance_weights(s, 0.1)
    assert wt.shape == s
