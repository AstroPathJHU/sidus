"""tests for the spatialdata patch."""

from pathlib import Path

import numpy as np
import pytest
from spatialdata.transformations import BaseTransformation
from spatialdata.transformations.ngff.ngff_transformations import (
    NgffAffine,
    NgffBaseTransformation,
)
from spatialdata.transformations.transformations import Affine, Identity
from xarray import DataArray

from sidus.shared._spatialdata_patch import (
    Bijection,
    Displacements,
    NgffBijection,
    NgffDisplacements,
)
from sidus.testing.test_io import create_displacement_zarr


class TestNgffDisplacements:
    """Tests for NGFF-level NgffDisplacements transformation."""

    def test_dict_reads_back_path_and_interpolation_when_written(self):
        """The dict form carries the path as text and reads back through the registry."""
        transformation = NgffDisplacements(path="test_path", interpolation="linear")
        expected = {"type": "displacements", "path": "test_path", "interpolation": "linear"}
        text = repr(transformation)

        assert transformation.path == Path("test_path")
        assert transformation.to_dict() == expected
        assert NgffBaseTransformation.from_dict(expected).to_dict() == expected
        assert "path: test_path\n" in text
        assert "interpolation: linear\n" in text


class TestNgffBijection:
    """Tests for NGFF-level NgffBijection transformation."""

    def test_dict_reads_back_both_sides_when_written(self):
        """The dict form nests both sides and reads back through the registry."""
        forward = NgffAffine(np.array([[1, 0, 3], [0, 1, -2], [0, 0, 1]]))
        inverse = NgffAffine(np.array([[1, 0, -3], [0, 1, 2], [0, 0, 1]]))
        transformation = NgffBijection(forward=forward, inverse=inverse)
        text = repr(transformation)

        read = NgffBaseTransformation.from_dict(transformation.to_dict())

        assert isinstance(read, NgffBijection)
        assert [read.forward, read.inverse()] == [forward, inverse]
        assert "forward: \n" in text
        assert "inverse: \n" in text


class TestDisplacements:
    """Tests for runtime Displacements BaseTransformation."""

    def test_reads_field_and_axes_when_first_accessed(self, tmp_path):
        """The first ``displacements`` access reads the path and takes the axes from it."""
        zarr_path = create_displacement_zarr(tmp_path)
        t = Displacements(path=str(zarr_path), interpolation="linear")

        assert t.displacements.shape == (2, 512, 512)
        assert t.axes == ("c", "y", "x")
        assert t.path == zarr_path

    @pytest.mark.parametrize(
        ("shape", "match"),
        [((2, 5), "Displacement field must"), ((3, 4, 5), "first axis must be 2")],
        ids=["not-3d", "first-axis-not-2"],
    )
    def test_raises_when_field_shape_invalid(self, mocker, shape, match):
        """A field that is not 3-D, or whose first axis is not 2, raises on read."""
        dims = tuple(f"d{i}" for i in range(len(shape)))
        bad = DataArray(np.zeros(shape, dtype=np.float32), dims=dims, name="displacements")
        mocker.patch("sidus.shared._spatialdata_patch.read_image", return_value=bad)

        t = Displacements(path="fake_field.tif")
        with pytest.raises(ValueError, match=match):
            _ = t.displacements

    def test_round_trips_path_and_interpolation_when_converted_to_ngff(self):
        """Conversion to NGFF and back keeps the path and interpolation."""
        t = Displacements(path="field.zarr", interpolation="linear")

        ngff = t.to_ngff(input_axes=("x", "y"), output_axes=("x", "y"))
        rt = BaseTransformation.from_ngff(ngff)

        assert isinstance(ngff, NgffDisplacements)
        assert isinstance(rt, Displacements)
        assert rt.path == Path("field.zarr")
        assert rt.interpolation == "linear"


class TestBijection:
    """Tests for runtime Bijection BaseTransformation."""

    def test_round_trips_both_sides_when_converted_to_ngff(self):
        """Conversion to NGFF and back keeps each side; ``inverse`` returns the stored one."""
        m = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        forward = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))
        inverse = Identity()
        t = Bijection(forward=forward, inverse=inverse)

        ngff = t.to_ngff(input_axes=("x", "y"), output_axes=("x", "y"))
        rt = BaseTransformation.from_ngff(ngff)

        assert t.inverse() is inverse
        assert isinstance(ngff, NgffBijection)
        assert isinstance(rt, Bijection)
        assert isinstance(rt.forward, Affine)
        assert isinstance(rt.inverse(), Identity)
