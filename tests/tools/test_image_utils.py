"""
tests for image utilities
"""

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
    assert mesh.tiles[1, 1].core == (102, 1026, 102, 1026)
