"""tests for spatial data shapes accessor utilities."""

import pytest
from spatialdata import get_extent
from spatialdata.transformations import Scale, get_transformation, set_transformation

from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from tests._helpers_tests import _test_polygons


class TestShapesHandler:
    """Tests for `ShapesHandler`."""

    @pytest.mark.parametrize("column", [None, "total_counts", "phenotype"])
    def test_shape_output_when_column_is_specified(self, mock_sdata, column):
        """Test basic shape accessor."""
        shape_handler = ShapesHandler.from_inputs(mock_sdata, "test", column=column)
        shapes = shape_handler.get_shapes()
        shape = shapes["test_shapes"]
        #
        bounds = shape_handler.get_bounds()
        bbox = [int(a) for a in tuple(bounds) if a is not None]
        assert bbox == [0, 3, 0, 6]
        #
        if column is not None:
            assert column in shape.columns
        #
        r, c = mock_sdata["test_shapes"].shape
        # index column should always be added
        if column == "total_counts":
            # also add the column input from table to the shape
            # only instance keys in the updated joined table
            # should be added as rows in the shape
            assert shape.shape == (4, c + 2)
        else:
            assert shape.shape == (r, c + 1)

    def test_should_return_shape_outputs_when_multiple_shapes_are_selected(self, mock_sdata):
        """`get_shapes` returns output for each selected shape."""
        mock_sdata["other_shapes"] = mock_sdata["test_shapes"].copy()

        shape_handler = ShapesHandler.from_inputs(
            mock_sdata,
            shapes=["test_shapes", "other_shapes"],
            column="phenotype",
        )
        shapes = shape_handler.get_shapes()

        for element_id in ["test_shapes", "other_shapes"]:
            assert element_id in shapes
            assert "phenotype" in shapes[element_id].columns

    def test_should_return_shape_outputs_under_each_resolved_sample(self, mock_sdata):
        """`get_shapes` returns results for each resolved sample scope."""
        mock_sdata["test2_shapes"] = _test_polygons(sampleid="test2", offset=5.0)

        shape_handler = ShapesHandler.from_inputs(
            mock_sdata,
            sampleid={
                "test": {"shapes": "shapes"},
                "test2": {"shapes": "shapes"},
            },
            column="phenotype",
        )
        shapes = shape_handler.get_shapes()
        extents = []
        #
        for sampleid in ["test", "test2"]:
            #
            element_id = f"{sampleid}_shapes"
            assert element_id in shapes
            assert "phenotype" in shapes[element_id].columns
            #
            extent_dict = get_extent(shapes[element_id], shape_handler.get_coordinate_system())
            #
            xs = extent_dict["x"]
            ys = extent_dict["y"]
            #
            bbox = [int(ys[0]), int(ys[1]), int(xs[0]), int(xs[1])]
            bounds = shape_handler.get_attr("bounds", element_id=element_id)
            bounds = [int(a) for a in tuple(bounds) if a is not None]
            assert bbox == bounds
            #
            extents.append([int(ys[0]), int(ys[1]), int(xs[0]), int(xs[1])])
        #
        extents = [
            min(e[0] for e in extents),
            max(e[1] for e in extents),
            min(e[2] for e in extents),
            max(e[3] for e in extents),
        ]
        #
        bounds = shape_handler.get_bounds()
        bbox = [int(a) for a in tuple(bounds) if a is not None]
        #
        assert bbox == extents
        assert bbox == [0, 13, 0, 13]
        #
        assert "test2_shapes" not in shape_handler.element_ids(sampleid="test")

    def test_should_use_explicit_bbox_if_provided(self, mock_sdata):
        """`get_shapes` uses explicit bounding box if provided."""
        bbox = (1, 3, 1, 4)
        shape_handler = ShapesHandler.from_inputs(
            mock_sdata,
            sampleid="test",
            shapes="test_shapes",
            column="phenotype",
            bbox=bbox,
        )
        shapes = shape_handler.get_shapes()
        shape = shapes["test_shapes"]
        #
        bbox_out = shape_handler.get_bbox("test_shapes", scope="both")
        bbox_out = tuple(a for a in tuple(bbox_out) if a is not None)
        assert bbox_out == bbox
        #
        assert shape.shape == (7, 6)
        bounds = shape_handler.get_attr("bounds", element_id="test_shapes")
        bounds = tuple(a for a in tuple(bounds) if a is not None)
        assert bounds == bbox


class TestPointsHandler:
    """Tests for `PointsHandler`."""

    def test_points_table_keeps_columns_and_transform_attrs(self, mock_sdata):
        """`get_points_tables` returns the points model with attrs and columns intact."""
        points_handler = PointsHandler.from_inputs(mock_sdata, points="test_points")
        points = points_handler.get_points_tables()["test_points"]
        #
        assert set(points.columns) >= {"x", "y", "genes", "instance_id"}
        assert "global" in get_transformation(points, get_all=True)
        assert len(points.index) == 100

    def test_filters_rows_by_bbox_when_bbox_is_provided(self, mock_sdata):
        """Only points inside the ``(ymin, ymax, xmin, xmax)`` bbox are returned."""
        points_handler = PointsHandler.from_inputs(
            mock_sdata, points="test_points", bbox=(-1, 1, -1, 1)
        )
        points = points_handler.get_points_tables()["test_points"].compute()
        #
        assert 0 < len(points.index) < 100
        assert points["x"].between(-1, 1).all()
        assert points["y"].between(-1, 1).all()

    def test_filters_rows_in_element_coordinates_when_transform_is_scaled(self, mock_sdata):
        """A bbox given in a scaled coordinate system is inverted before filtering."""
        set_transformation(
            mock_sdata["test_points"], Scale([10, 10], axes=("x", "y")), "scaled"
        )
        points_handler = PointsHandler.from_inputs(
            mock_sdata,
            points="test_points",
            coordinate_system="scaled",
            bbox=(-10, 10, -10, 10),
        )
        points = points_handler.get_points_tables()["test_points"].compute()
        #
        assert 0 < len(points.index) < 100
        assert points["x"].between(-1, 1).all()
        assert points["y"].between(-1, 1).all()

    def test_filters_rows_by_column_value_when_where_is_provided(self, mock_sdata):
        """A ``where`` filter on a points column restricts the returned rows."""
        points_handler = PointsHandler.from_inputs(
            mock_sdata, points="test_points", where={"genes": "CD8"}
        )
        points = points_handler.get_points_tables()["test_points"].compute()
        #
        assert 0 < len(points.index) < 100
        assert (points["genes"] == "CD8").all()
