# pylint: skip-file

""" my conftest """

import pytest


@pytest.fixture
def sampleid_pt15():
    """A second sampleid to test.
    has rna and spatial airr data
    """
    return "pt15"
