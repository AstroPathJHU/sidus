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
        shape_handler = ShapesHandler.from_inputs(sdata, "test", column=column)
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

    def test_should_store_shape_outputs_when_multiple_shapes_are_selected(
        self, image_cyx
    ):
        """`get_shapes` stores resolved output for each selected shape."""
        sdata = _dummy_sdata(image_cyx)
        sdata["other_shapes"] = sdata["test_shapes"].copy()

        shape_handler = ShapesHandler.from_inputs(
            sdata,
            shapes_element_id=["test_shapes", "other_shapes"],
            column="phenotype",
        )
        shape_handler.get_shapes()

        for element_id in ["test_shapes", "other_shapes"]:
            shape = shape_handler.get_element(
                element_id=element_id, include_specs=True
            )
            assert "shape" in shape
            assert "phenotype" in shape["shape"].columns

    def test_should_store_shape_outputs_under_each_resolved_sample(
        self, image_cyx
    ):
        """`get_shapes` writes results back to the matching sample scope."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test2_shapes"] = sdata["test_shapes"].copy()

        shape_handler = ShapesHandler.from_inputs(
            sdata,
            sampleid={
                "test": {"shapes": "shapes"},
                "test2": {"shapes": "shapes"},
            },
            column="phenotype",
        )
        shape_handler.get_shapes()

        for sampleid in ["test", "test2"]:
            element_id = f"{sampleid}_shapes"
            shape = shape_handler.get_element(
                element_id=element_id,
                sampleid=sampleid,
                include_specs=True,
            )
            assert "shape" in shape
            assert "phenotype" in shape["shape"].columns

        assert "test2_shapes" not in shape_handler.element_ids(
            sampleid="test", element_type="shapes"
        )
