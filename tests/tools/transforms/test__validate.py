"""tests for transform validation."""

from pathlib import Path

import pytest
from spatialdata._io._utils import _get_transformations_from_ngff_dict

from sidus.tools.transforms._validate import (
    _subset_matrix_to_spatial_axes,
    _normalize_transform_parameters,
    _normalize_transform,
    validate_transform_dict,
)


class TestSubsetMatrixToSpatialAxes:
    """Tests for _subset_matrix_to_spatial_axes function."""

    @pytest.mark.parametrize(
        "matrix,expected",
        [
            (
                [[1, 2], [3, 4]],
                [[1, 2], [3, 4]],
            ),
            (
                [[1, 2, 0.5], [3, 4, 0.5]],
                [[1, 2, 0.5], [3, 4, 0.5]],
            ),
        ],
    )
    def test_already_spatial_sized(self, matrix, expected, axes2d):
        """Test matrix already spatial-sized."""
        result = _subset_matrix_to_spatial_axes(matrix, axes2d)
        assert result == expected

    def test_full_axis_rotation(self, axes2d):
        """Test full-axis rotation matrix subset."""
        matrix = [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
        ]
        result = _subset_matrix_to_spatial_axes(matrix, axes2d)
        assert result == [
            [5, 6],
            [8, 9],
        ]

    def test_full_axis_affine(self, axes2d):
        """Test full-axis affine matrix subset."""
        matrix = [
            [1, 2, 3, 0.5],
            [4, 5, 6, 0.5],
            [7, 8, 9, 0.5],
        ]
        result = _subset_matrix_to_spatial_axes(matrix, axes2d)
        assert result == [
            [5, 6, 0.5],
            [8, 9, 0.5],
        ]

    @pytest.mark.parametrize(
        "matrix",
        [
            [[1, 2], [3, 4], [5, 6]],
            [],
        ],
    )
    def test_invalid_matrix_shape(self, matrix, axes2d):
        """Test invalid matrix shape raises ValueError."""
        matrix = [[1, 2], [3, 4], [5, 6]]
        with pytest.raises(
            ValueError, match="Could not resolve matrix-valued transformation"
        ):
            _subset_matrix_to_spatial_axes(matrix, axes2d)


class TestNormalizeTransformParameters:
    """Tests for _normalize_transform_parameters function."""

    @pytest.mark.parametrize(
        "transform,param_name,expected",
        [
            (
                [2.0, 1.0],
                "scale",
                [2.0, 1.0],
            ),
            (
                [1.0, 2.0, 3.0],
                "scale",
                [2.0, 3.0],
            ),
            (
                [1.5, 2.5],
                "translation",
                [1.5, 2.5],
            ),
        ],
    )
    def test_normalize_parameters(
        self, transform, param_name, axes2d, expected
    ):
        """Test normalization of transform parameters."""
        result = _normalize_transform_parameters(transform, param_name, axes2d)
        assert result == expected

    def test_scale_invalid_length(self, axes2d):
        """Test scale with invalid length raises ValueError."""
        transform = [1.0, 2.0, 3.0, 4.0]
        with pytest.raises(
            ValueError, match="Could not resolve vector-valued transformation"
        ):
            _normalize_transform_parameters(transform, "scale", axes2d)

    def test_rotation_matrix(self, axes2d):
        """Test rotation matrix transform."""
        transform = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        result = _normalize_transform_parameters(transform, "rotation", axes2d)
        assert result == [[1, 0], [0, 1]]

    def test_affine_matrix(self, axes2d):
        """Test affine matrix transform."""
        transform = [
            [0, 0, 0, 0],
            [0, 1, 0, 0.5],
            [0, 0, 1, 0.5],
        ]
        result = _normalize_transform_parameters(transform, "affine", axes2d)
        assert result == [[1, 0, 0.5], [0, 1, 0.5]]


class TestNormalizeTransform:
    """Tests for _normalize_transform function."""

    @pytest.mark.parametrize(
        "transform",
        [
            {"type": "identity"},
            {
                "type": "sequence",
                "transformations": [
                    {"type": "identity"},
                    {"type": "identity"},
                ],
            },
            {"type": "scale", "scale": [2.0, 1.0]},
        ],
    )
    def test_normalize_transform_types(self, transform, axes2d):
        """Test normalization of various transform types."""
        result = _normalize_transform(transform, axes2d)
        assert result["type"] == transform["type"]

    def test_inline_transform(self, axes2d):
        """Test inline transform with parameters."""
        transform = {"type": "scale", "scale": [2.0, 1.0]}
        result = _normalize_transform(transform, axes2d)
        assert result["type"] == "scale"
        assert result["scale"] == [2.0, 1.0]


class TestValidateTransformDict:
    """Tests for validate_transform_dict function."""

    def test_none_transform_uses_identity(self, axes2d):
        """Test None transform defaults to identity."""
        result = validate_transform_dict(axes=axes2d, transform=None)
        assert result["type"] == "identity"
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None

    def test_none_axes_requires_image(self):
        """Test None axes requires image."""
        with pytest.raises(
            ValueError, match="Must provide either `image` or `axes`"
        ):
            validate_transform_dict(axes=None, image=None)

    def test_with_image_infers_axes(
        self, image_cyx, mock_image_properties_axes
    ):
        """Test axes inferred from image."""
        axs = mock_image_properties_axes
        result = validate_transform_dict(
            image=image_cyx, transform={"type": "identity"}
        )
        assert result["input"]["name"] == "intrinsic"
        assert result["output"]["name"] == "global"
        #
        assert result["input"]["axes"] == axs[1:]
        assert result["output"]["axes"] == axs[1:]
        #
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None

    def test_with_displacement(self, image_cyx, mock_image_properties_axes):
        """Test axes inferred from image."""
        axs = mock_image_properties_axes
        transform = {
            "type": "displacements",
            "path": "transforms/field.zarr",
            "input": "intrinsic",
            "output": "deformed",
        }
        result = validate_transform_dict(
            image=image_cyx,
            transform=transform,
            reference_path="/tmp/test.zarr",
        )
        assert result["input"]["name"] == "intrinsic"
        assert result["output"]["name"] == "deformed"
        #
        assert result["input"]["axes"] == axs[1:]
        assert result["output"]["axes"] == axs[1:]
        #
        assert (
            Path(result["path"]).resolve()
            == Path("/tmp/test.zarr/transforms/field.zarr").resolve()
        )
        assert result["type"] == "displacements"
        #
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None

    @pytest.mark.parametrize(
        "input_name,output_name",
        [
            ("custom_input", "custom_output"),
            ("source", "target"),
            ("input", "output"),
        ],
    )
    def test_custom_input_output_names(self, input_name, output_name, axes2d):
        """Test custom input/output names."""
        transform = {
            "type": "identity",
            "input": input_name,
            "output": output_name,
        }
        result = validate_transform_dict(axes=axes2d, transform=transform)
        assert result["input"]["name"] == input_name
        assert result["output"]["name"] == output_name

    def test_spatial_axes_in_output(self, axes2d):
        """Test spatial axes included in output."""
        result = validate_transform_dict(
            axes=axes2d, transform={"type": "identity"}
        )
        assert list(result["input"]["axes"]) == axes2d[1:]
        assert list(result["output"]["axes"]) == axes2d[1:]
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None
