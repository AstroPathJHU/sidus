"""Tests for `sidus.tools.apply_transforms`."""

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely import Polygon
from spatialdata.transformations import set_transformation
from spatialdata.transformations.transformations import Affine, Identity, Scale, Sequence

from sidus.shared._spatialdata_patch import Bijection
from sidus.tools.apply_transforms import (
    ApplyTransforms,
    ApplyTransformsToImages,
    apply_transforms_to_dask_dataframe,
    apply_transforms_to_geodataframe,
    apply_transforms_to_geometry,
    apply_transforms_to_points,
    transform_bbox,
)
from sidus.utils._spatial import BBox


class TestApplyTransforms:
    """Tests for `ApplyTransforms`."""

    @pytest.mark.parametrize(
        ("inverse", "call_inverse", "expected"),
        [
            (False, None, ([10.0, 11.0], [20.0, 22.0])),
            (True, None, ([-10.0, -9.0], [-20.0, -18.0])),
            (True, False, ([10.0, 11.0], [20.0, 22.0])),
        ],
        ids=["forward", "inverse", "call-overrides-constructor"],
    )
    def test_direction_follows_inverse_when_set_on_constructor_or_call(
        self, translation, inverse, call_inverse, expected
    ):
        """The constructor's `inverse` picks the direction; one given at the call wins."""
        y, x = np.array([0.0, 1.0]), np.array([0.0, 2.0])
        transformer = ApplyTransforms(translation, inverse=inverse)

        moved = transformer.apply_transforms_to_points(y, x, inverse=call_inverse)

        np.testing.assert_allclose(moved, expected)

    def test_translation_is_doubled_when_sequence_translates_then_scales(self, translation):
        """A sequence applies its transforms in order, so a later scale doubles the shift."""
        y, x = np.array([0.0, 1.0]), np.array([0.0, 2.0])
        sequence = Sequence([translation, Scale([2.0, 2.0], axes=("y", "x"))])

        moved = ApplyTransforms(sequence).apply_transforms_to_points(y, x)

        np.testing.assert_allclose(moved, [[20.0, 22.0], [40.0, 44.0]])

    def test_bijection_applies_its_forward_branch_when_not_inverted(self, translation):
        """A bijection resolves to its forward branch rather than its stored inverse."""
        y, x = np.array([0.0]), np.array([0.0])
        bijection = Bijection(forward=translation, inverse=translation.inverse())

        moved = ApplyTransforms(bijection).apply_transforms_to_points(y, x)

        np.testing.assert_allclose(moved, [[10.0], [20.0]])

    def test_raises_when_displacement_is_inverted_alone_or_in_sequence(self, displacement):
        """A displacement field has no inverse, on its own or as a member of a sequence."""
        y, x = np.array([0.0]), np.array([0.0])
        sequence = Sequence([Identity(), displacement])

        with pytest.raises(TypeError, match="invert a displacement field"):
            ApplyTransforms(displacement, inverse=True).apply_transforms_to_points(y, x)

        with pytest.raises(TypeError, match="Cannot invert a sequence of transforms"):
            ApplyTransforms(sequence, inverse=True).apply_transforms_to_points(y, x)


class TestApplyTransformsToPoints:
    """Tests for `apply_transforms_to_points`."""

    def test_points_move_back_when_inverse_is_passed_and_forward_otherwise(self, translation):
        """The function forwards its transform and `inverse` through to `ApplyTransforms`."""
        y, x = np.array([0.0, 1.0]), np.array([0.0, 2.0])

        forward = apply_transforms_to_points(y, x, translation)
        inverted = apply_transforms_to_points(y, x, translation, inverse=True)

        np.testing.assert_allclose(forward, [[10.0, 11.0], [20.0, 22.0]])
        np.testing.assert_allclose(inverted, [[-10.0, -9.0], [-20.0, -18.0]])


class TestApplyTransformsToImages:
    """Tests for `ApplyTransformsToImages`."""

    @pytest.mark.parametrize(
        ("scale", "shift", "expected_shape", "expected_origin"),
        [(1.0, (2.0, 3.0), (64, 128), (2.5, 3.5)), (2.0, (0.0, 0.0), (128, 256), (0.5, 0.5))],
        ids=["forward-translation", "forward-scale"],
    )
    def test_output_domain_is_inferred_when_shape_and_origin_are_none(
        self, image, scale, shift, expected_shape, expected_origin
    ):
        """An unrequested output domain tracks the forward-transformed input bounds."""
        matrix = np.array([[scale, 0.0, shift[0]], [0.0, scale, shift[1]], [0.0, 0.0, 1.0]])
        transform = Affine(matrix, input_axes=("y", "x"), output_axes=("y", "x"))

        transformer = ApplyTransformsToImages(image, transforms=transform)

        assert transformer.output_shape == expected_shape
        np.testing.assert_allclose(transformer.output_origin, expected_origin)

    def test_interpolation_kwargs_override_the_defaults_when_given_per_target(self, image):
        """Each interpolation target merges its own kwargs over the package defaults."""
        transformer = ApplyTransformsToImages(
            image,
            transforms=Identity(),
            displacement_interp={"order": 0},
            image_interp={"cval": 2.0},
        )
        displacement = {"order": 0, "mode": "nearest", "cval": 0.0, "prefilter": True}
        image_interp = {"order": 1, "mode": "constant", "cval": 2.0, "prefilter": True}

        # pylint: disable=protected-access
        assert transformer._displacement_interp == displacement
        assert transformer._image_interp == image_interp

    def test_output_reads_window_at_origin_when_on_image_and_fills_cval_otherwise(self, image):
        """A window takes the values at its absolute origin; one off the image is all cval."""
        domain = {"output_shape": (20, 20), "output_chunks": (20, 20), "overlap": 0}
        inside = ApplyTransformsToImages(image, Identity(), output_origin=(5.0, 5.0), **domain)
        outside = ApplyTransformsToImages(
            image, Identity(), output_origin=(500.0, 500.0), image_interp={"cval": 7}, **domain
        )

        kept = inside.transformed_xarray().compute()
        filled = outside.transformed_xarray().compute()

        np.testing.assert_allclose(kept.values, image.values[:, 5:25, 5:25])
        assert (kept.y.values[0], kept.x.values[0]) == (5.0, 5.0)
        assert filled.shape == (3, 20, 20)
        np.testing.assert_array_equal(filled.values, 7.0)


class TestTransformBbox:
    """Tests for `transform_bbox`."""

    def test_bounds_envelope_moved_corners_when_not_identity_and_pass_through_otherwise(self):
        """Bounds enclose all four sheared corners and drop z; an identity returns the box."""
        bbox = BBox(ymin=0.0, ymax=10.0, xmin=0.0, xmax=20.0, zmin=1.0, zmax=2.0)
        matrix = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        shear = Affine(matrix, input_axes=("y", "x"), output_axes=("y", "x"))

        assert transform_bbox(bbox, Identity()) is bbox
        assert transform_bbox(bbox, shear) == BBox(ymin=-20.0, ymax=10.0, xmin=0.0, xmax=20.0)


class TestApplyTransformsToGeometry:
    """Tests for `apply_transforms_to_geometry`."""

    def test_vertices_move_on_matching_axis_when_coordinates_are_x_major(self, translation):
        """A y/x transform reaches shapely's x-major coordinates on the right axis."""
        square = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
        expected = [[20.0, 10.0], [22.0, 10.0], [22.0, 12.0], [20.0, 12.0], [20.0, 10.0]]

        moved = apply_transforms_to_geometry(square, translation)

        np.testing.assert_allclose(shapely.get_coordinates(moved), expected)

    @pytest.mark.parametrize(
        ("simplify_tolerance", "expected_vertices"),
        [(None, 9), (0.5, 5)],
        ids=["segmentized", "segmentized-then-simplified"],
    )
    def test_vertex_count_changes_when_segment_lengths_are_given(
        self, translation, simplify_tolerance, expected_vertices
    ):
        """Halving each 2-unit side doubles the vertices; simplifying drops the collinear."""
        square = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])

        moved = apply_transforms_to_geometry(
            square, translation, max_segment_length=1.0, simplify_tolerance=simplify_tolerance
        )

        assert len(shapely.get_coordinates(moved)) == expected_vertices


class TestApplyTransformsToGeodataframe:
    """Tests for `apply_transforms_to_geodataframe`."""

    @pytest.mark.parametrize(
        ("copy", "source_corner"),
        [(True, (0.0, 0.0)), (False, (20.0, 10.0))],
        ids=["copied", "in-place"],
    )
    def test_source_moves_when_copy_is_false_and_is_left_alone_otherwise(
        self, translation, copy, source_corner
    ):
        """Only present, non-empty rows move, in the caller's frame only without a copy."""
        geometry = [Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]), None, Polygon()]
        gdf = gpd.GeoDataFrame({"label": ["square", "missing", "empty"]}, geometry=geometry)
        expected = [[20.0, 10.0], [22.0, 10.0], [22.0, 12.0], [20.0, 12.0], [20.0, 10.0]]

        moved = apply_transforms_to_geodataframe(gdf, transforms=translation, copy=copy)
        unmoved = apply_transforms_to_geodataframe(gdf[1:], transforms=translation, copy=copy)

        np.testing.assert_allclose(shapely.get_coordinates(moved.geometry.iloc[0]), expected)
        np.testing.assert_allclose(gdf.geometry.iloc[0].exterior.coords[0], source_corner)
        assert moved.geometry.isna().tolist() == [False, True, False]
        assert moved.geometry.iloc[2].is_empty
        assert moved["label"].tolist() == ["square", "missing", "empty"]
        assert unmoved["label"].tolist() == ["missing", "empty"]

    def test_the_named_geometry_column_moves_when_geometry_col_is_given(self, translation):
        """A named geometry column is transformed and the active one is left alone."""
        gdf = gpd.GeoDataFrame(
            {"other": gpd.GeoSeries([Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])])},
            geometry=gpd.GeoSeries([Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]),
        )

        moved = apply_transforms_to_geodataframe(
            gdf, transforms=translation, geometry_col="other"
        )

        np.testing.assert_allclose(shapely.get_coordinates(moved["other"])[0], [20.0, 10.0])
        np.testing.assert_allclose(shapely.get_coordinates(moved.geometry)[0], [0.0, 0.0])

    def test_transform_is_read_from_frame_when_coordinate_system_given(
        self, cell_shapes, translation
    ):
        """A coordinate system name resolves the transform attached to the frame."""
        set_transformation(cell_shapes, translation, "global")
        before = shapely.get_coordinates(cell_shapes.geometry)

        moved = apply_transforms_to_geodataframe(cell_shapes, coordinate_system="global")

        np.testing.assert_allclose(
            shapely.get_coordinates(moved.geometry) - before, [[20.0, 10.0]] * len(before)
        )


class TestApplyTransformsToDaskDataframe:
    """Tests for `apply_transforms_to_dask_dataframe`."""

    def test_only_x_and_y_move_when_frame_is_partitioned(self, translation):
        """Partitions and dtypes survive the transform and only x and y move."""
        frame = pd.DataFrame({"x": [0.0, 2.0], "y": [0.0, 1.0], "gene": ["a", "b"]})
        points_frame = dd.from_pandas(frame, npartitions=2)

        moved = apply_transforms_to_dask_dataframe(points_frame, transforms=translation)

        assert moved.npartitions == 2
        assert moved.dtypes.equals(points_frame.dtypes)
        computed = moved.compute()
        np.testing.assert_allclose(computed["x"].to_numpy(), [20.0, 22.0])
        np.testing.assert_allclose(computed["y"].to_numpy(), [10.0, 11.0])
        assert computed["gene"].tolist() == ["a", "b"]

    def test_named_coordinate_columns_move_when_x_col_and_y_col_are_given(self, translation):
        """Coordinates are read from the named columns, leaving a decoy `x` column alone."""
        frame = pd.DataFrame({"col_x": [0.0, 2.0], "col_y": [0.0, 1.0], "x": [9.0, 9.0]})
        ddf = dd.from_pandas(frame, npartitions=2)

        moved = apply_transforms_to_dask_dataframe(
            ddf, transforms=translation, x_col="col_x", y_col="col_y"
        ).compute()

        np.testing.assert_allclose(moved["col_x"].to_numpy(), [20.0, 22.0])
        np.testing.assert_allclose(moved["col_y"].to_numpy(), [10.0, 11.0])
        np.testing.assert_allclose(moved["x"].to_numpy(), [9.0, 9.0])
