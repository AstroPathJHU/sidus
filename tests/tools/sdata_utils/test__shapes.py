"""tests for spatial data shapes accessor utilities"""

import pytest

from sidus.tools.sdata_utils._shapes import ShapesHandler

from ..._helpers_tests import _dummy_sdata


class TestShapesHandler:
    """Tests for `ShapesHandler`."""

    @pytest.mark.parametrize("column", [None, "total_counts", "phenotype"])
    def test_shape_output_when_column_is_specified(self, image_cyx, column):
        """Test basic shape accessor."""
        sdata = _dummy_sdata(image_cyx)
        shape_handler = ShapesHandler(sdata, "test", column=column)
        shape_handler.get_shapes()
        shape = shape_handler.get_element(
            element_id="test_shapes", include_specs=True
        )
        #
        assert isinstance(shape, dict)
        assert "shape" in shape
        #
        if column is not None:
            assert column in shape["shape"].columns
        #
        r, c = sdata["test_shapes"].shape
        # index column should always be added
        if column == "total_counts":
            # also add the column input from table to the shape
            # only instance keys in the updated joined table
            # should be added as rows in the shape
            assert shape["shape"].shape == (3, c + 2)
        else:
            assert shape["shape"].shape == (r, c + 1)
