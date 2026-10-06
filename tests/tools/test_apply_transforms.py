"""Tests for `sidus.tools.apply_transforms`."""

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely import Polygon
from spatialdata.transformations import set_transformation
from spatialdata.transformations.transformations import (
    Affine,
    BaseTransformation,
    Identity,
    Sequence,
)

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
from tests._factories import ImageConfig, TransformConfig, create_image, create_transforms


@pytest.fixture
def translation() -> BaseTransformation:
    """An affine translating y by 10 and x by 20; asymmetric to expose axis swaps."""
    return create_transforms(TransformConfig(transform_type="translation"))["global"]


@pytest.fixture
def displacement() -> BaseTransformation:
    """A displacement field transform, which has no inverse."""
    return create_transforms(TransformConfig(transform_type="displacement"))["global"]


class TestApplyTransforms:
    """Tests for `ApplyTransforms`."""

    @pytest.mark.parametrize(
        ("inverse", "expected"),
        [
            pytest.param(False, ([10.0, 11.0], [20.0, 22.0]), id="forward"),
            pytest.param(True, ([-10.0, -9.0], [-20.0, -18.0]), id="inverse"),
        ],
    )
    def test_points_move_by_the_transform_when_applied(self, translation, inverse, expected):
        """A translation shifts y by 10 and x by 20; its inverse shifts back."""
        moved = ApplyTransforms(translation, inverse=inverse).apply_transforms_to_points(
            np.array([0.0, 1.0]), np.array([0.0, 2.0])
        )

        np.testing.assert_allclose(moved, expected)

    def test_call_inverse_overrides_the_constructor_default_when_given(self, translation):
        """An explicit `inverse` at the call site wins over the constructor default."""
        moved = ApplyTransforms(translation, inverse=True).apply_transforms_to_points(
            np.array([0.0]), np.array([0.0]), inverse=False
        )

        np.testing.assert_allclose(moved, [[10.0], [20.0]])

    def test_sequence_applies_each_transform_in_order(self, translation):
        """A sequence translates before it doubles, so the translation is doubled too."""
        doubled = Affine(
            np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]),
            input_axes=("y", "x"),
            output_axes=("y", "x"),
        )

        moved = ApplyTransforms(Sequence([translation, doubled])).apply_transforms_to_points(
            np.array([0.0, 1.0]), np.array([0.0, 2.0])
        )

        np.testing.assert_allclose(moved, [[20.0, 22.0], [40.0, 44.0]])

    def test_bijection_applies_its_forward_branch_when_not_inverted(self, translation):
        """A bijection resolves to its forward branch rather than its stored inverse."""
        bijection = Bijection(forward=translation, inverse=translation.inverse())

        moved = ApplyTransforms(bijection).apply_transforms_to_points(
            np.array([0.0]), np.array([0.0])
        )

        np.testing.assert_allclose(moved, [[10.0], [20.0]])

    def test_inverting_a_displacement_raises_alone_or_inside_a_sequence(self, displacement):
        """A displacement field has no inverse, on its own or as a member of a sequence."""
        y, x = np.array([0.0]), np.array([0.0])

        with pytest.raises(TypeError, match="Cannot invert a displacement field transform"):
            ApplyTransforms(displacement, inverse=True).apply_transforms_to_points(y, x)

        with pytest.raises(TypeError, match="Cannot invert a sequence of transforms"):
            ApplyTransforms(
                Sequence([Identity(), displacement]), inverse=True
            ).apply_transforms_to_points(y, x)


class TestApplyTransformsToPoints:
    """Tests for `apply_transforms_to_points`."""

    def test_wrapper_builds_the_transformer_from_its_arguments_when_called(self, translation):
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
        [
            pytest.param(1.0, (2.0, 3.0), (64, 128), (2.5, 3.5), id="forward-translation"),
            pytest.param(2.0, (0.0, 0.0), (128, 256), (0.5, 0.5), id="forward-scale"),
        ],
    )
    def test_output_domain_is_inferred_when_shape_and_origin_are_none(
        self, image, scale, shift, expected_shape, expected_origin
    ):
        """An unrequested output domain tracks the forward-transformed input bounds."""
        transform = Affine(
            np.array([[scale, 0.0, shift[0]], [0.0, scale, shift[1]], [0.0, 0.0, 1.0]]),
            input_axes=("y", "x"),
            output_axes=("y", "x"),
        )

        transformer = ApplyTransformsToImages(
            image, transforms=transform, output_shape=None, output_origin=None
        )

        assert transformer.output_shape == expected_shape
        np.testing.assert_allclose(transformer.output_origin, expected_origin)

    def test_input_window_shifts_when_the_output_origin_moves(self, image):
        """Input windows are cut from absolute output coordinates, not local tile offsets."""
        domain = {"output_shape": (20, 20), "output_chunks": (20, 20), "overlap": 0}

        first = ApplyTransformsToImages(
            image, transforms=Identity(), output_origin=(0.5, 0.5), **domain
        )
        shifted = ApplyTransformsToImages(
            image, transforms=Identity(), output_origin=(5.5, 5.5), **domain
        )

        # pylint: disable=protected-access
        np.testing.assert_allclose(first._input_grid.tile(0, 0).core_win, (0, 21, 0, 21))
        np.testing.assert_allclose(shifted._input_grid.tile(0, 0).core_win, (4, 26, 4, 26))

    def test_interpolation_kwargs_override_the_defaults_when_given_per_target(self, image):
        """Each interpolation target merges its own kwargs over the package defaults."""
        transformer = ApplyTransformsToImages(
            image,
            transforms=Identity(),
            displacement_interp={"order": 0},
            image_interp={"cval": 2.0},
        )

        # pylint: disable=protected-access
        assert transformer._displacement_interp == {
            "order": 0,
            "mode": "nearest",
            "cval": 0.0,
            "prefilter": True,
        }
        assert transformer._image_interp == {
            "order": 1,
            "mode": "constant",
            "cval": 2.0,
            "prefilter": True,
        }

    @pytest.mark.parametrize(
        ("output_origin", "cval", "expected_value"),
        [
            pytest.param((5.5, 5.5), 0, 1.0, id="window-inside-the-image"),
            pytest.param((500.5, 500.5), 7, 7.0, id="window-outside-the-image"),
        ],
    )
    def test_output_fills_with_cval_when_the_window_leaves_the_image(
        self, output_origin, cval, expected_value
    ):
        """A window over the image keeps its values; one off the image is all background."""
        ones = create_image(
            ImageConfig(
                shape=(64, 64),
                n_channels=1,
                channel_names=["signal"],
                image_data=np.ones((1, 64, 64)),
            )
        )
        transformer = ApplyTransformsToImages(
            ones,
            transforms=Identity(),
            output_shape=(20, 20),
            output_origin=output_origin,
            output_chunks=(20, 20),
            image_interp={"cval": cval},
            overlap=0,
        )

        transformed = transformer.transformed_xarray().compute()

        assert transformed.shape == (1, 20, 20)
        np.testing.assert_allclose(transformed.coords["y"].values[0], output_origin[0])
        np.testing.assert_allclose(transformed.coords["x"].values[0], output_origin[1])
        np.testing.assert_array_equal(transformed.values, expected_value)


class TestTransformBbox:
    """Tests for `transform_bbox`."""

    def test_bbox_is_returned_unchanged_when_the_transform_is_identity(self):
        """An identity transform short-circuits, so the z bounds survive."""
        bbox = BBox(ymin=0.0, ymax=10.0, xmin=0.0, xmax=20.0, zmin=1.0, zmax=2.0)

        assert transform_bbox(bbox, Identity()) is bbox

    @pytest.mark.parametrize(
        ("rows", "expected"),
        [
            pytest.param(
                [[1.0, 0.0, 10.0], [0.0, 1.0, 20.0]],
                (10.0, 20.0, 20.0, 40.0),
                id="translation",
            ),
            pytest.param(
                [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], (0.0, 30.0, 0.0, 20.0), id="shear"
            ),
        ],
    )
    def test_bounds_envelope_the_transformed_corners_and_drop_z(self, rows, expected):
        """Transformed bounds enclose the four moved corners and carry no z bounds."""
        bbox = BBox(ymin=0.0, ymax=10.0, xmin=0.0, xmax=20.0, zmin=1.0, zmax=2.0)
        transform = Affine(
            np.array([*rows, [0.0, 0.0, 1.0]]),
            input_axes=("y", "x"),
            output_axes=("y", "x"),
        )

        moved = transform_bbox(bbox, transform)

        assert moved == BBox(*expected)


class TestApplyTransformsToGeometry:
    """Tests for `apply_transforms_to_geometry`."""

    def test_vertices_move_on_the_axis_the_transform_names(self, translation):
        """A y/x transform reaches shapely's x-major coordinates on the right axis."""
        moved = apply_transforms_to_geometry(
            Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]), translation
        )

        np.testing.assert_allclose(
            shapely.get_coordinates(moved),
            [[20.0, 10.0], [22.0, 10.0], [22.0, 12.0], [20.0, 12.0], [20.0, 10.0]],
        )

    @pytest.mark.parametrize(
        ("max_segment_length", "simplify_tolerance", "expected_vertices"),
        [
            pytest.param(None, None, 5, id="as-given"),
            pytest.param(1.0, None, 9, id="segmentized"),
            pytest.param(1.0, 0.5, 5, id="segmentized-then-simplified"),
        ],
    )
    def test_vertex_count_changes_when_segment_lengths_are_given(
        self, translation, max_segment_length, simplify_tolerance, expected_vertices
    ):
        """Halving each 2-unit side doubles the vertices; simplifying drops the collinear."""
        moved = apply_transforms_to_geometry(
            Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]),
            translation,
            max_segment_length=max_segment_length,
            simplify_tolerance=simplify_tolerance,
        )

        assert len(shapely.get_coordinates(moved)) == expected_vertices


class TestApplyTransformsToGeodataframe:
    """Tests for `apply_transforms_to_geodataframe`."""

    def test_missing_and_empty_geometries_are_preserved_when_transformed(self, translation):
        """Only present, non-empty geometries move; the rest come back as they were."""
        gdf = gpd.GeoDataFrame(
            {"label": ["square", "missing", "empty"]},
            geometry=[Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]), None, Polygon()],
        )

        moved = apply_transforms_to_geodataframe(gdf, transforms=translation)

        np.testing.assert_allclose(
            shapely.get_coordinates(moved.geometry.iloc[0]),
            [[20.0, 10.0], [22.0, 10.0], [22.0, 12.0], [20.0, 12.0], [20.0, 10.0]],
        )
        assert moved.geometry.isna().tolist() == [False, True, False]
        assert moved.geometry.iloc[2].is_empty
        assert moved["label"].tolist() == ["square", "missing", "empty"]

    @pytest.mark.parametrize(
        ("copy", "expected_source_corner"),
        [
            pytest.param(True, (0.0, 0.0), id="copied"),
            pytest.param(False, (20.0, 10.0), id="in-place"),
        ],
    )
    def test_source_frame_is_left_alone_when_a_copy_is_requested(
        self, translation, copy, expected_source_corner
    ):
        """`copy=True` leaves the caller's frame untouched; `copy=False` moves it in place."""
        square_gdf = gpd.GeoDataFrame(
            {"label": ["square"]}, geometry=[Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])]
        )
        moved = apply_transforms_to_geodataframe(square_gdf, transforms=translation, copy=copy)

        np.testing.assert_allclose(
            shapely.get_coordinates(square_gdf.geometry.iloc[0])[0], expected_source_corner
        )
        np.testing.assert_allclose(
            shapely.get_coordinates(moved.geometry.iloc[0])[0], [20.0, 10.0]
        )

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

    def test_the_transform_is_read_from_the_frame_when_a_coordinate_system_is_given(
        self, cell_shapes, translation
    ):
        """A coordinate system name resolves the transform attached to the frame."""
        set_transformation(cell_shapes, translation, "global")
        before = shapely.get_coordinates(cell_shapes.geometry)

        moved = apply_transforms_to_geodataframe(cell_shapes, coordinate_system="global")

        np.testing.assert_allclose(
            shapely.get_coordinates(moved.geometry) - before, [[20.0, 10.0]] * len(before)
        )

    def test_frame_is_returned_unchanged_when_every_geometry_is_missing(self, translation):
        """A frame with nothing to transform comes back as it was."""
        gdf = gpd.GeoDataFrame({"label": ["missing"]}, geometry=[None])

        moved = apply_transforms_to_geodataframe(gdf, transforms=translation)

        assert moved.geometry.isna().tolist() == [True]
        assert moved["label"].tolist() == ["missing"]


class TestApplyTransformsToDaskDataframe:
    """Tests for `apply_transforms_to_dask_dataframe`."""

    def test_coordinates_move_and_the_frame_keeps_its_meta_when_transformed(self, translation):
        """Partitions and dtypes survive the transform and only x and y move."""
        points_frame = dd.from_pandas(
            pd.DataFrame({"x": [0.0, 2.0], "y": [0.0, 1.0], "gene": ["a", "b"]}), npartitions=2
        )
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
