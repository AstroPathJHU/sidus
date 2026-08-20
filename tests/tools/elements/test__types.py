"""tests for the sidus.tools.elements._types module."""

import dask.array as da
import numpy as np
import pytest
from anndata import AnnData
from xarray import DataArray

from sidus.tools.elements._types import DataElementType


class TestDataElementType:
    """Coverage for supported element type normalization helpers."""

    def test_spatial_returns_non_table_element_types(self):
        """Spatial element types should exclude table elements."""
        assert DataElementType.spatial() == (
            DataElementType.IMAGES,
            DataElementType.LABELS,
            DataElementType.SHAPES,
            DataElementType.POINTS,
        )

    @pytest.mark.parametrize(
        ("element_type", "expected"),
        [
            (None, None),
            ("images", [DataElementType.IMAGES]),
            (DataElementType.TABLES, [DataElementType.TABLES]),
            (
                ["labels", DataElementType.SHAPES],
                [DataElementType.LABELS, DataElementType.SHAPES],
            ),
        ],
    )
    def test_parse_accepts_supported_inputs(self, element_type, expected):
        """Element type filters parse to enum lists or None."""
        assert DataElementType.parse(element_type) == expected

    def test_parse_raises_when_input_is_invalid(self):
        """Unsupported element type filters raise TypeError."""
        with pytest.raises(TypeError, match="Invalid input type for 'element_type'"):
            DataElementType.parse(100)

    @pytest.mark.parametrize(
        ("element_type", "expected"),
        [
            ("images", DataElementType.IMAGES),
            (["images"], DataElementType.IMAGES),
            (["images", "tables"], None),
        ],
    )
    def test_parse_returns_scalar_when_as_list_is_false(self, element_type, expected):
        """Scalar parsing returns one enum or None for multiple inputs."""
        assert DataElementType.parse(element_type, as_list=False) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (AnnData(np.zeros((1, 1))), "tables"),
            (DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x")), "images"),
            (DataArray(da.zeros((2, 2), dtype=int), dims=("y", "x")), "labels"),
            ("cells", None),
            (123, None),
        ],
    )
    def test_from_data_identifies_supported_values(self, value, expected):
        """from_data detects direct elements by element type."""
        out = DataElementType.from_data(value, expected)
        if expected is not None:
            assert out == DataElementType(expected)
        else:
            assert out is None

    def test_from_data_rejects_conflicting_element_type(self):
        """Direct elements must match method-level type constraints."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(
            TypeError,
            match="Direct element input does not match the provided element type",
        ):
            DataElementType.from_data(image, "labels", validate=True)
