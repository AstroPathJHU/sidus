"""tests for transform validation."""

from pathlib import Path

import numpy as np
import pytest
from spatialdata._io._utils import _get_transformations_from_ngff_dict

from sidus.io.loaders._transforms import (
    _normalize_transform,
    _normalize_transform_parameters,
    validate_transform_dict,
)


class TestNormalizeTransformParameters:
    """Tests for _normalize_transform_parameters function."""

    @pytest.mark.parametrize(
        ("transform", "param_name", "expected"),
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
            (
                [[1, 2], [3, 4]],
                "rotation",
                [[1, 2], [3, 4]],
            ),
            (
                [[1, 2, 0.5], [3, 4, 0.5]],
                "affine",
                [[1, 2, 0.5], [3, 4, 0.5]],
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
            _normalize_transform_parameters(matrix, "rotation", axes2d)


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
        result = _normalize_transform(transform=transform, axes=axes2d)
        assert result["type"] == transform["type"]

    def test_inline_transform(self, axes2d):
        """Test inline transform with parameters."""
        transform = {"type": "scale", "scale": [2.0, 1.0]}
        result = _normalize_transform(transform=transform, axes=axes2d)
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
        ("input_name", "output_name"),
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


class TestBijectionValidation:
    """Tests for bijection transform validation."""

    def test_bijection_with_affine_transforms(self, axes2d):
        """Test bijection validation with affine forward and inverse."""
        transform = {
            "type": "bijection",
            "forward": {
                "type": "affine",
                "affine": [[2.0, 0.0, 1.0], [0.0, 2.0, -1.0]],
            },
            "inverse": {
                "type": "affine",
                "affine": [[0.5, 0.0, -0.5], [0.0, 0.5, 0.5]],
            },
            "input": "source",
            "output": "target",
        }
        result = validate_transform_dict(axes=axes2d, transform=transform)

        assert result["type"] == "bijection"
        assert result["input"]["name"] == "source"
        assert result["output"]["name"] == "target"
        assert result["forward"]["type"] == "affine"
        assert result["inverse"]["type"] == "affine"
        #
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None

    def test_bijection_with_identity_transforms(self, axes2d):
        """Test bijection validation with identity forward and inverse."""
        transform = {
            "type": "bijection",
            "forward": {"type": "identity"},
            "inverse": {"type": "identity"},
        }
        result = validate_transform_dict(axes=axes2d, transform=transform)

        assert result["type"] == "bijection"
        assert result["forward"]["type"] == "identity"
        assert result["inverse"]["type"] == "identity"
        #
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None

    def test_bijection_forward_sequence_inverse_affine(self, axes2d):
        """Test bijection with sequence forward and affine inverse."""
        transform = {
            "type": "bijection",
            "forward": {
                "type": "sequence",
                "transformations": [
                    {"type": "scale", "scale": [2.0, 2.0]},
                    {"type": "identity"},
                ],
            },
            "inverse": {
                "type": "affine",
                "affine": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
            },
        }
        result = validate_transform_dict(axes=axes2d, transform=transform)

        assert result["type"] == "bijection"
        assert result["forward"]["type"] == "sequence"
        assert len(result["forward"]["transformations"]) == 2
        assert result["inverse"]["type"] == "affine"
        #
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None

    def test_bijection_both_sequences(self, axes2d):
        """Test bijection with both forward and inverse as sequences."""
        transform = {
            "type": "bijection",
            "forward": {
                "type": "sequence",
                "transformations": [
                    {"type": "scale", "scale": [2.0, 2.0]},
                    {"type": "translation", "translation": [1.0, -1.0]},
                ],
            },
            "inverse": {
                "type": "sequence",
                "transformations": [
                    {"type": "translation", "translation": [-1.0, 1.0]},
                    {"type": "scale", "scale": [0.5, 0.5]},
                ],
            },
        }
        result = validate_transform_dict(axes=axes2d, transform=transform)

        assert result["type"] == "bijection"
        assert result["forward"]["type"] == "sequence"
        assert result["inverse"]["type"] == "sequence"
        #
        assert result["input"]["name"] == "intrinsic"
        assert result["output"]["name"] == "global"
        #
        assert len(result["forward"]["transformations"]) == 2
        assert len(result["inverse"]["transformations"]) == 2
        #
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None


class TestAffineTransformFromPath:
    """Tests for affine transform creation from path."""

    def write_minimal_itk_affine_mat(self, path: Path, affine) -> None:
        """Write a minimal ITK-style affine matrix file for testing."""
        # Identity + translation (tx(i)=3, ty(j)=-2), center (0,0)
        # a = affine[:2, :2]
        # t = affine[:2, 2]  # b = t when center = 0

        np.save(path, affine)

    def test_affine_transform_from_path(self, tmp_path: Path, axes2d):
        """Test affine transform creation from path."""
        p = tmp_path / "affine.npy"
        affine = np.array([[1, 0, 3], [0, 1, -2], [0, 0, 1]])
        self.write_minimal_itk_affine_mat(p, affine)
        #
        transform = {
            "type": "affine",
            "path": "affine.npy",
            "input": "intrinsic",
            "output": "global",
        }
        result = validate_transform_dict(
            axes=axes2d, transform=transform, reference_path=tmp_path
        )
        assert result["type"] == "affine"
        assert result["input"]["name"] == "intrinsic"
        assert result["output"]["name"] == "global"
        assert "path" not in result
        assert "affine" in result
        #
        assert result["affine"] == [[1, 0, 3], [0, 1, -2]]
        #
        ngff_result = _get_transformations_from_ngff_dict([result])
        assert ngff_result is not None
