"""Label image handler tests."""

import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.transformations import Affine, Translation, set_transformation

from sidus.testing import LabelsConfig, create_labels
from sidus.tools.handlers._labels import LabelsHandler


class TestLabelsHandler:
    """Tests for `LabelsHandler`."""

    def test_query_holds_only_source_ids_when_rotated(self, sdata_labels):
        """A rotation off the pixel grid leaves only the ids 1 and 9 and unlabeled pixels."""
        cos, sin = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
        rotation = Affine([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]], ("x", "y"), ("x", "y"))
        set_transformation(sdata_labels["test_labels"], rotation, "rotated")
        handler = LabelsHandler.from_inputs(
            sdata_labels, "test", labels="labels", coordinate_system="rotated"
        )

        out = handler.query("test_labels")

        np.testing.assert_array_equal(np.unique(out.values), [0, 1, 9])

    @pytest.mark.parametrize(
        ("bbox", "image_interp", "pad", "fill"),
        [
            ((0, 8, 0, 8), {}, 0, 0),
            ((-2, 10, -2, 10), {}, 2, 0),
            ((-2, 10, -2, 10), {"cval": 3}, 2, 3),
        ],
        ids=["footprint", "past-footprint", "cval-override"],
    )
    def test_query_keeps_edge_ids_and_fills_outside_when_shifted(
        self, bbox, image_interp, pad, fill
    ):
        """A quarter-pixel shift keeps each id to the raster's edge and fills outside with 0.

        A caller's ``cval`` replaces the fill and keeps the rest of the sampling default.
        """
        shift = {"shifted": Translation([0.25, 0.25], axes=("y", "x"))}
        raster = np.full((8, 8), 7, dtype=np.int32)
        sdata = create_labels(
            LabelsConfig(transform=shift, labels_data=raster, as_spatialdata=True)
        )
        handler = LabelsHandler.from_inputs(
            sdata, labels="test_labels", coordinate_system="shifted"
        )

        out = handler.query("test_labels", bbox=bbox, image_interp=image_interp)

        np.testing.assert_array_equal(out.values, np.pad(raster, pad, constant_values=fill))

    @pytest.mark.parametrize(
        ("level", "degrees", "zoom", "shift"),
        [
            ("scale0", 30, 1, 0),
            ("scale0", 0, 0.37, 0),
            ("scale0", 0, 1, 0.25),
            ("scale2", 30, 1, 0),
        ],
        ids=["rotation", "downscale", "subpixel-shift", "coarse-rotation"],
    )
    def test_query_tiles_match_one_tile_when_transformed(self, level, degrees, zoom, shift):
        """At each scale, a label image of distinct ids resampled in 8-pixel tiles matches one."""
        cos, sin = zoom * np.cos(np.deg2rad(degrees)), zoom * np.sin(np.deg2rad(degrees))
        affine = Affine(
            [[cos, -sin, shift], [sin, cos, shift], [0, 0, 1]], ("x", "y"), ("x", "y")
        )
        ids = np.arange(1, 64 * 64 + 1, dtype=np.int32).reshape(64, 64)
        labels = create_labels(LabelsConfig(labels_data=ids, multiscale=True))
        set_transformation(labels, affine, "moved")
        sdata = SpatialData(labels={"test_labels": labels})
        handler = LabelsHandler.from_inputs(
            sdata, labels="test_labels", coordinate_system="moved"
        )

        tiled = handler.query("test_labels", scale=level, output_chunks=(8, 8))
        whole = handler.query("test_labels", scale=level, output_chunks=(256, 256))

        assert tiled.data.numblocks != whole.data.numblocks == (1, 1)
        np.testing.assert_array_equal(tiled.values, whole.values)

    def test_query_transforms_every_scale_when_no_scale_given(self, labels_multiscale):
        """A multiscale label image queried with no scale returns each scale transformed."""
        set_transformation(labels_multiscale, Translation([8, 0], axes=("y", "x")), "shifted")
        sdata = SpatialData(labels={"test_labels": labels_multiscale})
        handler = LabelsHandler.from_inputs(
            sdata, labels="test_labels", coordinate_system="shifted"
        )

        out = handler.query("test_labels")

        assert list(out.children) == ["scale0", "scale1", "scale2"]
        for scale in out.children:
            source = labels_multiscale[scale].image
            np.testing.assert_array_equal(out[scale].image.values, source.values)
            np.testing.assert_array_equal(out[scale].image.y.values, source.y.values + 8)

    def test_query_refuses_scale_when_passed_positionally(self, sdata_labels):
        """Only the element id is positional, where the images ``query`` takes channels next."""
        handler = LabelsHandler.from_inputs(sdata_labels, "test", labels="labels")

        with pytest.raises(TypeError, match="positional argument"):
            handler.query("test_labels", "scale0")  # pylint: disable=too-many-function-args
