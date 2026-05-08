"""tests for the spatialdata patch."""

import json

import numpy as np
import pytest
from spatialdata.transformations.ngff.ngff_transformations import (
    NgffBaseTransformation,
    NgffAffine,
    NgffSequence,
)
from spatialdata.transformations import BaseTransformation
from spatialdata.transformations.transformations import (
    Affine,
    Identity,
    Sequence,
)
from xarray import DataArray

from sidus.shared._spatialdata_patch import (
    NgffDisplacements,
    NgffBijection,
    Displacements,
    Bijection,
)


def _test_ngff_transformation(transformation):
    """
    test the ngff transformation.

    Code is from the spatialdata tests for transformations.
    """
    # test to_dict and from_dict
    assert (
        transformation.to_dict()
        == NgffBaseTransformation.from_dict(transformation.to_dict()).to_dict()
    )

    # test to_json roundtrip
    assert json.dumps(transformation.to_dict()) == json.dumps(
        NgffBaseTransformation.from_dict(
            json.loads(json.dumps(transformation.to_dict()))
        ).to_dict()
    )

    # test repr
    as_str = repr(transformation)
    assert type(transformation).__name__ in as_str


class TestNgffDisplacements:
    """Tests for NGFF-level NgffDisplacements transformation."""

    def test_displacements(self):
        """Test the ngff displacements class."""
        transformation = NgffDisplacements(
            path="test_path",
            interpolation="linear",
        )
        #
        assert str(transformation.path) == "test_path"
        assert transformation.interpolation == "linear"
        #
        _test_ngff_transformation(transformation)


class TestNgffBijection:
    """Tests for NGFF-level NgffBijection transformation."""

    def test_bijection(self):
        """Test the ngff bijection class."""
        test_forward_transform = NgffAffine(
            np.array([[1, 2, 3], [4, 5, 6], [0, 0, 1]])
        )
        test_inverse_transform = NgffAffine(
            np.array([[1, 2, 3], [4, 5, 6], [0, 0, 1]])
        )
        transformation = NgffBijection(
            forward=test_forward_transform,
            inverse=test_inverse_transform,
        )
        #
        assert transformation.forward == test_forward_transform
        assert transformation.inverse() == test_inverse_transform
        #
        _test_ngff_transformation(transformation)

    def test_bijection_sequence(self):
        """Test the ngff bijection class with sequence class."""
        test_forward_transform = NgffAffine(
            np.array([[1, 2, 3], [4, 5, 6], [0, 0, 1]])
        )
        #
        fwd_transforms = NgffSequence(
            transformations=[test_forward_transform, test_forward_transform]
        )
        test_inverse_transform = NgffAffine(
            np.array([[1, 2, 3], [4, 5, 6], [0, 0, 1]])
        )
        inv_transforms = NgffSequence(
            transformations=[test_inverse_transform, test_inverse_transform]
        )
        transformation = NgffBijection(
            forward=fwd_transforms, inverse=inv_transforms
        )
        #
        assert transformation.forward == fwd_transforms
        assert transformation.inverse() == inv_transforms
        #
        _test_ngff_transformation(transformation)


class TestDisplacements:
    """Tests for runtime Displacements BaseTransformation."""

    def test_reads_and_validates(self, monkeypatch):
        """Test that the displacement field is loaded and validated."""
        # pylint: disable=import-outside-toplevel
        from sidus.shared import _spatialdata_patch

        expected = DataArray(
            np.zeros((2, 4, 5), dtype=np.float32),
            dims=("d", "y", "x"),
            coords={"y": np.arange(4), "x": np.arange(5)},
            name="displacements",
        )

        def _fake_read_image(_path):
            return expected

        monkeypatch.setattr(_spatialdata_patch, "read_image", _fake_read_image)

        t = Displacements(path="fake_field.tif", interpolation="linear")
        disp = t.displacements

        assert disp is expected
        assert t.axes == ("d", "y", "x")
        assert str(t.path).endswith("fake_field.tif")

    @pytest.mark.parametrize(
        "shape, match",
        [
            ((2, 5), "must be 2D with components"),
            ((3, 4, 5), "first axis must be 2"),
        ],
    )
    def test_invalid_field_raises(self, monkeypatch, shape, match):
        """Test that invalid displacement field shapes raise helpful errors."""
        # pylint: disable=import-outside-toplevel
        from sidus.shared import _spatialdata_patch

        bad = DataArray(
            np.zeros(shape, dtype=np.float32),
            dims=tuple(f"d{i}" for i in range(len(shape))),
            name="displacements",
        )

        def _fake_read_image(_path):
            return bad

        monkeypatch.setattr(_spatialdata_patch, "read_image", _fake_read_image)

        t = Displacements(path="fake_field.tif")
        with pytest.raises(ValueError, match=match):
            _ = t.displacements

    def test_to_ngff_and_from_ngff_roundtrip(self, tmp_path):
        """Test displacements BaseTransformation <-> NGFF roundtrip."""
        t = Displacements(
            path=tmp_path / "fake_field.tif", interpolation="linear"
        )

        ngff = t.to_ngff(input_axes=("x", "y"), output_axes=("x", "y"))
        assert isinstance(ngff, NgffDisplacements)

        rt = BaseTransformation.from_ngff(ngff)
        assert isinstance(rt, Displacements)
        assert rt.path == ngff.path
        assert rt.interpolation == "linear"


class TestBijection:
    """Tests for runtime Bijection BaseTransformation."""

    def test_to_ngff_and_from_ngff_roundtrip(self):
        """Test bijection BaseTransformation <-> NGFF roundtrip."""
        m = np.array(
            [[1.0, 0.0, 3.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        forward = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))
        inverse = Identity()
        t = Bijection(forward=forward, inverse=inverse)

        # ensure we can retrieve the inverse transform
        assert t.inverse() is inverse

        ngff = t.to_ngff(input_axes=("x", "y"), output_axes=("x", "y"))
        assert isinstance(ngff, NgffBijection)

        rt = BaseTransformation.from_ngff(ngff)
        assert isinstance(rt, Bijection)
        assert isinstance(rt.forward, Affine)
        assert isinstance(rt.inverse(), Identity)

    def test_sequence_to_ngff_and_from_ngff_roundtrip(self):
        """Test bijection roundtrip when forward/inverse are sequences."""
        m0 = np.array(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        m1 = np.array(
            [[1.0, 0.0, -4.0], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        forward = Sequence(
            [
                Affine(m0, input_axes=("x", "y"), output_axes=("x", "y")),
                Identity(),
                Affine(m1, input_axes=("x", "y"), output_axes=("x", "y")),
            ]
        )
        inverse = Sequence([Identity(), Identity()])
        t = Bijection(forward=forward, inverse=inverse)

        ngff = t.to_ngff(input_axes=("x", "y"), output_axes=("x", "y"))
        assert isinstance(ngff, NgffBijection)
        assert isinstance(ngff.forward, NgffSequence)
        assert isinstance(ngff.inverse(), NgffSequence)

        rt = BaseTransformation.from_ngff(ngff)
        assert isinstance(rt, Bijection)
        assert isinstance(rt.forward, Sequence)
        assert isinstance(rt.inverse(), Sequence)
