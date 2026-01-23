"""tests for spatial data accessor utilities"""

from sidus.tools.sdata_utils import accessors as acs

from ..._helpers_tests import preprocessed_sample


def test_basic_shape_accessor(sampleid_pt15, datafiles):
    """Test basic shape accessor"""
    sample = preprocessed_sample(sampleid_pt15, datafiles)
    shape_handler = acs.ShapesHandler(sample, sampleid_pt15)
    shape = shape_handler.get_shapes()
    #
    assert shape.shape == (2112, 4)
    # check that geometry column can be added from table
    shape_handler = acs.ShapesHandler(
        sample, sampleid_pt15, column="total_counts"
    )
    shape = shape_handler.get_shapes()
    #
    assert shape.shape == (2112, 4)
    assert "total_counts" in shape.columns
