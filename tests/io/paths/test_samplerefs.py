"""irrefs tests"""

from pathlib import Path

import pytest

from sidus.io.paths import SampleSpatialPaths
from sidus.logging.exceptions import InvalidInputPathError


# pylint: disable=protected-access

SAMPLE_PATH_PT19 = "X:/pt19"
SAMPLE_PATH_PT15 = "X:/pt15"


def test_init(sampleid_pt15, sampleid_pt19):
    """
    Test sample paths init, check with alternative sampleids and paths.
    """
    s = SampleSpatialPaths(sampleid_pt15, SAMPLE_PATH_PT15)
    assert s.sampleid == sampleid_pt15
    assert s.sample == Path(SAMPLE_PATH_PT15)
    #
    s = SampleSpatialPaths(sampleid_pt15, SAMPLE_PATH_PT19)
    assert s.sampleid == sampleid_pt15
    assert s.sample == Path(SAMPLE_PATH_PT19)
    #
    s = SampleSpatialPaths(sampleid_pt19, SAMPLE_PATH_PT15)
    assert s.sampleid == sampleid_pt19
    assert s.sample == Path(SAMPLE_PATH_PT15)
    #
    s = SampleSpatialPaths(sampleid_pt19, SAMPLE_PATH_PT19)
    assert s.sampleid == sampleid_pt19
    assert s.sample == Path(SAMPLE_PATH_PT19)


def test_samplerefs_append(sampleid_pt15):
    """
    Test sample append paths.
    """
    s = SampleSpatialPaths(sampleid_pt15, SAMPLE_PATH_PT15)
    new_path = s._append_sample_path("thing")
    assert Path(SAMPLE_PATH_PT15).joinpath("thing") == new_path


def test_validate_element_args(sampleid_pt15, datafiles):
    """
    Test validate element args method.
    """
    sample_path = datafiles / sampleid_pt15
    s = SampleSpatialPaths(sampleid_pt15, sample_path)
    spatial_rna_path = Path.joinpath(sample_path, "spatial_rna")
    # None input, should find default
    new_path = s._validate_element_args(None, "spatial_rna")
    assert spatial_rna_path == new_path
    # boolean True input, should find default
    new_path = s._validate_element_args(True, "spatial_rna")
    assert spatial_rna_path == new_path
    # boolean False input, should return None
    new_path = s._validate_element_args(False, "spatial_rna")
    assert new_path is None
    # string input, should return Path of string
    new_path = s._validate_element_args("a/b/c", "spatial_rna")
    assert Path("a/b/c") == new_path
    # Path input, should return Path input
    new_path = s._validate_element_args(Path("a/b/c"), "spatial_rna")
    assert Path("a/b/c") == new_path
    # None input, with 2 defaults, should find first default
    new_path = s._validate_element_args(None, "spatial_rna", "other_path")
    assert spatial_rna_path == new_path
    # None input, 2 defaults, first default does not exist, find second
    new_path = s._validate_element_args(None, "other_path2", "spatial_rna")
    assert spatial_rna_path == new_path
    # None input, with 2 defaults, neither default exists, should return None
    new_path = s._validate_element_args(None, "other_path2", "other_path3")
    assert new_path is None
    # error input, should raise TypeError
    with pytest.raises(InvalidInputPathError):
        s._validate_element_args(3.4, "spatial_rna")
