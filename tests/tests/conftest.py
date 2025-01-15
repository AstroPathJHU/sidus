# pylint: skip-file

""" my conftest """

import pytest


@pytest.fixture
def sampleid_pt15():
    """A visium sampleid to test.
    has rna data
    """
    return "pt15"


@pytest.fixture
def sampleid_pt19():
    """A second visium sampleid to test.
    has rna data
    """
    return "pt19"


@pytest.fixture
def sampleid_astropath():
    """An astropath sampleid to test.
    has mIF data
    """
    return "test_astrosample"
