"""Test normalizing transform dictionaries into SpatialData transforms."""

from pathlib import Path

import numpy as np
import pytest
from spatialdata._io._utils import _get_transformations_from_ngff_dict

from sidus.io.loaders._transforms import (
    _normalize_transform_parameters,
    validate_transform_dict,
)


class TestNormalizeTransformParameters:
    """Inline transform parameters keep only the image's spatial axes."""

    @pytest.mark.parametrize(
        ("value", "kind", "expected"),
        [
            ([2.0, 1.0], "scale", [2.0, 1.0]),
            ([1.0, 2.0, 3.0], "scale", [2.0, 3.0]),
            ([0.0, 1.5, 2.5], "translation", [1.5, 2.5]),
            ([[1, 2], [3, 4]], "rotation", [[1, 2], [3, 4]]),
            ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], "rotation", [[1, 0], [0, 1]]),
            ([[1, 2, 0.5], [3, 4, 0.5]], "affine", [[1, 2, 0.5], [3, 4, 0.5]]),
            ([[0, 0, 0, 0], [0, 1, 0, 5], [0, 0, 1, 5]], "affine", [[1, 0, 5], [0, 1, 5]]),
        ],
        ids=[
            "scale-spatial",
            "scale-full-axis",
            "translation-full-axis",
            "rotation-spatial",
            "rotation-full-axis",
            "affine-spatial",
            "affine-full-axis",
        ],
    )
    def test_keeps_spatial_parameters_when_given_any_axes(self, axes2d, value, kind, expected):
        """Spatial parameters pass through; full-axis ones drop the channel axis."""
        assert _normalize_transform_parameters(value, kind, axes2d) == expected

    @pytest.mark.parametrize(
        ("value", "kind", "match"),
        [
            ([1.0, 2.0, 3.0, 4.0], "scale", "vector-valued"),
            ([[1, 2], [3, 4], [5, 6]], "rotation", "matrix-valued"),
            ([], "rotation", "matrix-valued"),
        ],
        ids=["scale-length-4", "rotation-3x2", "rotation-empty"],
    )
    def test_raises_when_parameters_fit_no_axes(self, axes2d, value, kind, match):
        """Parameters shaped for neither the spatial nor the full axes are refused."""
        with pytest.raises(ValueError, match=match):
            _normalize_transform_parameters(value, kind, axes2d)


class TestValidateTransformDict:
    """A transform is normalized onto the image's spatial axes and named systems."""

    @pytest.mark.parametrize(
        ("transform", "names"),
        [
            pytest.param(None, ["intrinsic", "global"], id="none"),
            pytest.param(
                {"type": "identity", "input": "source", "output": "target"},
                ["source", "target"],
                id="named-identity",
            ),
        ],
    )
    def test_names_systems_when_given_and_defaults_otherwise(self, axes2d, transform, names):
        """An identity, or no transform, maps the spatial axes between the named systems."""
        result = validate_transform_dict(axes=axes2d, transform=transform)

        assert result["type"] == "identity"
        assert [result["input"]["name"], result["output"]["name"]] == names
        assert result["input"]["axes"] == result["output"]["axes"] == axes2d[1:]
        assert list(_get_transformations_from_ngff_dict([result])) == names[1:]

    def test_raises_when_neither_axes_nor_image(self):
        """Axes must come from the caller or from an image."""
        with pytest.raises(ValueError, match="Must provide either `image` or `axes`"):
            validate_transform_dict(axes=None, image=None)

    def test_displacement_takes_image_axes_and_reference_path_when_given(self, image, axes2d):
        """Axes come from the image and a relative path resolves against the reference."""
        transform = {"type": "displacements", "path": "field.zarr", "output": "deformed"}
        ref = "/test/test.zarr"
        result = validate_transform_dict(image=image, transform=transform, reference_path=ref)

        assert result["type"] == "displacements"
        assert [result["input"]["name"], result["output"]["name"]] == ["intrinsic", "deformed"]
        assert result["input"]["axes"] == result["output"]["axes"] == axes2d[1:]
        assert Path(result["path"]).resolve() == Path(ref, "field.zarr").resolve()
        assert list(_get_transformations_from_ngff_dict([result])) == ["deformed"]


class TestBijectionValidation:
    """A bijection normalizes both directions, its inverse between the swapped systems."""

    @pytest.mark.parametrize(
        ("forward", "inverse", "steps"),
        [
            ("affine", "affine", [0, 0]),
            ("identity", "identity", [0, 0]),
            ("sequence", "affine", [2, 0]),
            ("sequence", "sequence", [2, 2]),
        ],
        ids=["affine", "identity", "sequence-affine", "sequence"],
    )
    def test_inverse_swaps_systems_when_bijection_given(self, axes2d, forward, inverse, steps):
        """The forward maps input to output, the inverse output to input, each step kept."""
        flip = {"type": "affine", "affine": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}
        sequence = {"type": "sequence", "transformations": [{"type": "identity"}, flip]}
        kinds = {"affine": flip, "identity": {"type": "identity"}, "sequence": sequence}
        transform = {"type": "bijection", "input": "source", "output": "target"}
        transform |= {"forward": kinds[forward], "inverse": kinds[inverse]}
        result = validate_transform_dict(axes=axes2d, transform=transform)
        sides = [result, result["forward"], result["inverse"]]
        names = [[s["input"]["name"], s["output"]["name"]] for s in sides]

        assert [side["type"] for side in sides] == ["bijection", forward, inverse]
        assert names == [["source", "target"], ["source", "target"], ["target", "source"]]
        assert [len(side.get("transformations", [])) for side in sides[1:]] == steps
        assert list(_get_transformations_from_ngff_dict([result])) == ["target"]


class TestAffineStep:
    """An affine step takes its matrix from a file or inline, on declared or image axes."""

    @pytest.mark.parametrize("name", ["affine.npy", "affine.csv"], ids=["npy", "csv"])
    def test_path_affine_is_read_as_written_when_axes_undeclared(self, tmp_path, axes2d, name):
        """A path-valued step with no ``axes`` yields the file's matrix as written."""
        affine = np.array([[1, 0, 3], [0, 1, -2], [0, 0, 1]])
        np.save(tmp_path / "affine.npy", affine)
        np.savetxt(tmp_path / "affine.csv", affine, delimiter=",")
        transform = {"type": "affine", "path": name}
        result = validate_transform_dict(
            axes=axes2d, transform=transform, reference_path=tmp_path
        )

        assert result["type"] == "affine"
        assert "path" not in result
        assert result["affine"] == [[1, 0, 3], [0, 1, -2]]
        assert list(_get_transformations_from_ngff_dict([result])) == ["global"]

    @pytest.mark.parametrize(
        "source",
        [{"path": "affine.csv"}, {"affine": [[0, 2, -16], [2, 0, -8], [0, 0, 1]]}],
        ids=["path", "inline"],
    )
    def test_affine_moves_onto_image_axes_when_axes_declared(self, tmp_path, axes2d, source):
        """A matrix declared on ``(x, y)`` is stored on ``(y, x)`` as the same x-y map."""
        xy, matrix = ("x", "y"), [[0, 2, -16], [2, 0, -8], [0, 0, 1]]
        np.savetxt(tmp_path / "affine.csv", matrix, delimiter=",")
        transform = {"type": "affine", "axes": ["x", "y"], **source}
        result = validate_transform_dict(
            axes=axes2d, transform=transform, reference_path=tmp_path
        )
        affine = _get_transformations_from_ngff_dict([result])["global"]

        assert result["affine"] == [[0, 2, -8], [2, 0, -16]]
        np.testing.assert_array_equal(affine.to_affine_matrix(xy, xy), matrix)

    def test_raises_when_declared_axes_are_not_spatial_axes(self, axes2d):
        """Declared axes that are not a permutation of the image's spatial axes are refused."""
        transform = {"type": "affine", "affine": [[1, 0, 0], [0, 1, 0]], "axes": ["x", "z"]}
        with pytest.raises(ValueError, match="must be a permutation"):
            validate_transform_dict(axes=axes2d, transform=transform)
