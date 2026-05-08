"""tests for spatial data shapes accessor utilities"""

import pytest

from sidus.tools.sdata_utils._shapes import ShapesHandler

from ..._helpers_tests import preprocessed_sample


class TestShapesHandler:
    """Tests for `ShapesHandler`."""

    @pytest.mark.parametrize(
        "column,expected_cols",
        [(None, 3), ("total_counts", 4)],
    )
    def test_basic_shape_accessor(
        self, sampleid_pt15, datafiles, column, expected_cols
    ):
        """Test basic shape accessor."""
        sample = preprocessed_sample(sampleid_pt15, datafiles)
        shape_handler = ShapesHandler(sample, sampleid_pt15, column=column)
        shape = shape_handler.get_shapes()

        assert isinstance(shape, dict)
        assert len(shape) == 1
        assert "pt15_spots" in shape
        assert shape["pt15_spots"].shape == (2112, expected_cols)

        # check that geometry column can be added from table
        if column is not None:
            assert column in shape["pt15_spots"].columns
