"""tests for spatial data shapes accessor utilities."""

import anndata as ad
import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from spatialdata import get_extent
from spatialdata.transformations import Scale, get_transformation, set_transformation

from sidus.logging.exceptions import MergeKeyTypeError, QueryCoordinationError
from sidus.testing import (
    AnnDataConfig,
    CellPolygonConfig,
    PointsConfig,
    SpatialDataConfig,
    copy_and_update_anndata,
    create_polygons,
    create_sdata,
    key_values,
    label_values,
    refuse_compute,
)
from sidus.tools import agg, where
from sidus.tools.handlers import PointsHandler, ShapesHandler


class TestShapesHandler:
    """Tests for `ShapesHandler`."""

    @pytest.mark.parametrize("column", [None, "total_counts", "phenotype"])
    def test_shape_output_when_column_is_specified(self, sdata, column):
        """Test basic shape accessor."""
        shape_handler = ShapesHandler.from_inputs(sdata, "test", column=column)
        shapes = shape_handler.query()
        shape = shapes["test_shapes"]
        #
        bounds = shape_handler.get_bounds()
        bbox = [int(a) for a in tuple(bounds) if a is not None]
        assert bbox == [0, 1, 0, 4]
        #
        if column is not None:
            assert column in shape.columns
        #
        r, c = sdata["test_shapes"].shape
        # the source index is kept, never promoted to a column
        assert shape.index.name == "cell_id"
        if column == "total_counts":
            # also add the column input from table to the shape
            # only instance keys in the updated joined table
            # should be added as rows in the shape
            assert shape.shape == (4, c + 1)
        else:
            assert shape.shape == (r, c)

    def test_should_return_shape_outputs_when_multiple_shapes_are_selected(self, sdata):
        """`query` returns each selected shape by id, smallest first, as one id returns it."""
        sdata["other_shapes"] = sdata["test_shapes"].iloc[:2].copy()

        shape_handler = ShapesHandler.from_inputs(
            sdata,
            shapes=["test_shapes", "other_shapes"],
            column="phenotype",
        )
        shapes = shape_handler.query()

        assert list(shapes) == ["other_shapes", "test_shapes"]
        for element_id in ["test_shapes", "other_shapes"]:
            assert "phenotype" in shapes[element_id].columns
            pd.testing.assert_frame_equal(shapes[element_id], shape_handler.query(element_id))

    def test_should_return_shape_outputs_under_each_resolved_sample(self, sdata):
        """`query` returns results for each resolved sample scope."""
        sdata["test2_shapes"] = create_polygons(
            CellPolygonConfig(sampleid="test2", offset=5.0)
        )

        shape_handler = ShapesHandler.from_inputs(
            sdata,
            sampleid={
                "test": "shapes",
                "test2": {"elements": "shapes"},
            },
            column="phenotype",
        )
        shapes = shape_handler.query()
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
        assert bbox == [0, 12, 0, 13]
        #
        assert "test2_shapes" not in shape_handler.element_ids(sampleid="test")

    def test_should_use_explicit_bbox_if_provided(self, sdata):
        """`query` uses explicit bounding box if provided."""
        bbox = (1, 3, 1, 3)
        shape_handler = ShapesHandler.from_inputs(
            sdata,
            sampleid="test",
            shapes="test_shapes",
            column="score",
            bbox=bbox,
        )
        shapes = shape_handler.query()
        shape = shapes["test_shapes"]
        #
        bbox_out = shape_handler.get_bbox("test_shapes", scope="both")
        bbox_out = tuple(a for a in tuple(bbox_out) if a is not None)
        assert bbox_out == bbox
        #
        assert shape.shape == (3, 6)
        bounds = shape_handler.get_attr("bounds", element_id="test_shapes")
        bounds = tuple(a for a in tuple(bounds) if a is not None)
        assert bounds == bbox
        assert sdata["test_shapes"].shape == (4, 6)


class TestPointsHandler:
    """Tests for `PointsHandler`."""

    def test_points_table_keeps_columns_and_transform_attrs(self, sdata):
        """`query` returns the points model with attrs and columns intact."""
        points_handler = PointsHandler.from_inputs(sdata, points="test_points")
        points = points_handler.query()["test_points"]
        #
        assert set(points.columns) >= {"x", "y", "genes", "instance_id"}
        assert "global" in get_transformation(points, get_all=True)
        assert len(points.index) == 100

    def test_filters_rows_by_bbox_when_bbox_is_provided(self, sdata):
        """Only points inside the ``(ymin, ymax, xmin, xmax)`` bbox are returned."""
        points_handler = PointsHandler.from_inputs(
            sdata, points="test_points", bbox=(-1, 1, -1, 1)
        )
        points = points_handler.query()["test_points"].compute()
        #
        assert 0 < len(points.index) < 100
        assert points["x"].between(-1, 1).all()
        assert points["y"].between(-1, 1).all()

    def test_filters_rows_in_element_coordinates_when_transform_is_scaled(self, sdata):
        """A bbox given in a scaled coordinate system is inverted before filtering."""
        set_transformation(sdata["test_points"], Scale([10, 10], axes=("x", "y")), "scaled")
        points_handler = PointsHandler.from_inputs(
            sdata,
            points="test_points",
            coordinate_system="scaled",
            bbox=(-10, 10, -10, 10),
        )
        points = points_handler.query()["test_points"].compute()
        #
        assert 0 < len(points.index) < 100
        assert points["x"].between(-1, 1).all()
        assert points["y"].between(-1, 1).all()

    def test_filters_rows_by_column_value_when_where_is_provided(self, sdata):
        """A ``where`` filter on a points column restricts the returned rows."""
        points_handler = PointsHandler.from_inputs(
            sdata, points="test_points", where={"genes": "CD8"}
        )
        points = points_handler.query()["test_points"].compute()
        #
        assert 0 < len(points.index) < 100
        assert (points["genes"] == "CD8").all()


class TestShapesAnnotatedFrame:
    """The annotated frame ``query`` returns when the query projects table labels."""

    @pytest.fixture
    def obs(self, sdata) -> pd.DataFrame:
        """The primary table's obs, edited in place before a handler is built."""
        return sdata["test_rna"].obs

    def test_a_matched_row_is_kept_when_its_label_is_missing(self, sdata, obs):
        """A matched row with a missing label stays under the default ``inner`` policy."""
        obs["lab"] = [1.5, np.nan, 3.5, 4.5]
        handler = ShapesHandler.from_inputs(sdata, "test", column="lab")
        #
        out = handler.query("test_shapes")
        assert key_values(out, "cell_id") == [f"test_cell_{i}" for i in (1, 2, 3, 4)]
        assert label_values(out["lab"]) == [1.5, None, 3.5, 4.5]

    def test_labels_keep_their_dtypes_when_the_join_is_inner(self, sdata, obs):
        """Integer labels stay integer and categorical labels keep their categories."""
        obs["kind"] = pd.Categorical(["a", "b", "a", "c"])
        handler = ShapesHandler.from_inputs(sdata, "test", column=["total_counts", "kind"])
        #
        out = handler.query("test_shapes")
        assert out["total_counts"].dtype == np.int64
        assert isinstance(out["kind"].dtype, pd.CategoricalDtype)
        assert out["kind"].cat.categories.tolist() == ["a", "b", "c"]

    def test_the_transform_is_kept_when_the_frame_is_annotated(self, sdata):
        """The joined frame still carries the element's transformations for the renderer."""
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts")
        #
        out = handler.query("test_shapes")
        assert list(get_transformation(out, get_all=True)) == ["global"]

    def test_an_integer_label_becomes_float_when_a_row_is_unmatched_under_left(
        self, sdata, obs
    ):
        """``left`` leaves unmatched rows with missing labels, which only a float column holds."""
        obs["cell_id"] = pd.Categorical(
            [
                "test_cell_1",
                "test_cell_2",
                "test_cell_99",
                "test_cell_4",
            ]
        )
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts", how="left")
        #
        out = handler.query("test_shapes")
        assert out["total_counts"].dtype == np.float64

    def test_a_null_annotation_key_matches_nothing_when_the_frame_key_is_null(
        self, sdata, obs
    ):
        """A null annotation key is dropped before the merge, so a null frame key finds no label."""
        sdata["test_shapes"]["link"] = ["test_cell_1", None, "test_cell_3", "test_cell_4"]
        obs["cell_id"] = pd.Categorical(["test_cell_1", None, "test_cell_3", "test_cell_4"])
        handler = ShapesHandler.from_inputs(
            sdata,
            "test",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"left_on": "link", "right_on": "cell_id", "how": "left"},
        )
        #
        out = handler.query("test_shapes")
        assert label_values(out["total_counts"]) == [5, None, 15, 20]

    def test_the_keys_are_promoted_when_their_integer_widths_differ(self, sdata, obs):
        """An int32 frame key and an int64 annotation key meet at int64 and still match."""
        sdata["test_shapes"]["num"] = np.array([1, 2, 3, 4], dtype=np.int32)
        obs["num"] = np.array([1, 2, 3, 4], dtype=np.int64)
        handler = ShapesHandler.from_inputs(
            sdata,
            "test",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"left_on": "num", "right_on": "num"},
        )
        #
        out = handler.query("test_shapes")
        assert out["num"].dtype == np.int64
        assert out["total_counts"].tolist() == [5, 10, 15, 20]

    def test_the_keys_are_refused_when_their_kinds_differ(self, sdata, obs):
        """A string frame key cannot meet an integer annotation key: the merge is refused."""
        sdata["test_shapes"]["num"] = ["1", "2", "3", "4"]
        obs["num"] = np.array([1, 2, 3, 4], dtype=np.int64)
        handler = ShapesHandler.from_inputs(
            sdata,
            "test",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"left_on": "num", "right_on": "num"},
        )
        #
        with pytest.raises(MergeKeyTypeError, match="num"):
            handler.query("test_shapes")

    def test_the_index_key_stays_the_index_when_the_binding_names_match(self, sdata):
        """The frame keeps its index and columns, then the requested labels; no key column."""
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts")
        #
        out = handler.query("test_shapes")
        assert out.index.name == "cell_id"
        assert out.columns.tolist() == [*sdata["test_shapes"].columns, "total_counts"]

    def test_the_table_key_is_a_column_when_the_binding_names_differ(self, sdata, obs):
        """An explicit join across differing key names keeps the index key and adds the key."""
        obs["spot_id"] = obs["cell_id"].astype(str).to_numpy()
        handler = ShapesHandler.from_inputs(
            sdata,
            "test",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"left_on": "cell_id", "right_on": "spot_id"},
        )
        #
        out = handler.query("test_shapes")
        assert out.index.name == "cell_id"
        expected = [*sdata["test_shapes"].columns, "spot_id", "total_counts"]
        assert out.columns.tolist() == expected
        assert out["spot_id"].tolist() == out.index.tolist()

    def test_frame_row_order_is_kept_when_the_table_is_ordered_differently(self, sdata, obs):
        """Rows follow the frame, whatever order the table lists the instances in."""
        obs["cell_id"] = pd.Categorical([f"test_cell_{i}" for i in (4, 3, 2, 1)])
        obs["total_counts"] = [20, 15, 10, 5]
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts")
        #
        out = handler.query("test_shapes")
        assert key_values(out, "cell_id") == [f"test_cell_{i}" for i in (1, 2, 3, 4)]
        assert out["total_counts"].tolist() == [5, 10, 15, 20]

    @pytest.mark.parametrize(
        ("how", "links", "counts"),
        [
            pytest.param(
                "inner",
                ["test_cell_1", "test_cell_3", "test_cell_4"],
                [5, 15, 20],
                id="inner-drops",
            ),
            pytest.param(
                "left",
                ["test_cell_1", None, "test_cell_3", "test_cell_4"],
                [5, None, 15, 20],
                id="left-keeps-null-labels",
            ),
        ],
    )
    def test_a_null_frame_key_follows_the_policy_when_the_frame_key_has_a_gap(
        self, sdata, how, links, counts
    ):
        """A null frame key has no partner: ``inner`` drops the row, ``left`` nulls its labels."""
        sdata["test_shapes"]["link"] = ["test_cell_1", None, "test_cell_3", "test_cell_4"]
        handler = ShapesHandler.from_inputs(
            sdata,
            "test",
            column={"total_counts": {"table_name": "test_rna"}},
            join={"left_on": "link", "right_on": "cell_id", "how": how},
        )
        #
        out = handler.query("test_shapes")
        assert label_values(out["link"]) == links
        assert label_values(out["total_counts"]) == counts

    @pytest.mark.parametrize(
        ("how", "counts"),
        [
            pytest.param("inner", [5, 10, 20], id="inner-drops"),
            pytest.param("left", [5, 10, None, 20], id="left-keeps-every-row"),
        ],
    )
    def test_unannotated_rows_follow_the_policy_when_the_table_lacks_an_instance(
        self, sdata, obs, how, counts
    ):
        """``left`` keeps every spatial row, with missing labels; ``inner`` keeps the matched."""
        obs["cell_id"] = pd.Categorical(
            [
                "test_cell_1",
                "test_cell_2",
                "test_cell_99",
                "test_cell_4",
            ]
        )
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts", how=how)
        #
        out = handler.query("test_shapes")
        assert label_values(out["total_counts"]) == counts

    def test_labels_come_from_the_shared_key_table_when_only_the_index_key_matches(
        self, sdata
    ):
        """A table sharing only the element's key name annotates through that key."""
        table = copy_and_update_anndata(
            sdata["test_rna"],
            AnnDataConfig(
                sampleid="test_2",
                count=4,
                with_attrs=True,
                instance_prefix="test_2_spot_",
                instance_key="spot_id",
                regions="test_2_shapes",
            ),
        )
        shapes = sdata["test_shapes"].copy()
        shapes["spot_id"] = table.obs["spot_id"].to_numpy()
        sdata["test_2_rna"] = table
        sdata["test_2_shapes"] = shapes.set_index("spot_id")
        table.obs["cell_id"] = sdata["test_rna"].obs["cell_id"].to_numpy()
        table.obs["total_counts"] = [50, 60, 70, 80]
        handler = ShapesHandler.from_inputs(
            sdata, "test", column={"total_counts": {"table_name": "test_2_rna"}}
        )
        #
        out = handler.query("test_shapes")
        assert key_values(out, "cell_id") == [f"test_cell_{i}" for i in (1, 2, 3, 4)]
        assert out["total_counts"].tolist() == [50, 60, 70, 80]

    def test_the_grain_rule_raises_when_the_table_repeats_an_instance(self, sdata, obs):
        """A table with two rows for one instance refuses to annotate through the handler."""
        obs["cell_id"] = pd.Categorical(
            [
                "test_cell_1",
                "test_cell_1",
                "test_cell_3",
                "test_cell_4",
            ]
        )
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts")
        #
        with pytest.raises(QueryCoordinationError, match="test_cell_1"):
            handler.query("test_shapes")

    @pytest.fixture
    def two_regions(self, sdata):
        """Rebuild ``test_rna`` over ``test_shapes`` and ``other_shapes``.

        Returns a builder taking ``own``, the count of ``test_shapes`` cells kept (their
        ``total_counts`` 5, 10, ...), and ``other_ids``, the ``other_shapes`` cells, every
        one carrying ``total_counts`` 999.
        """

        def build(own: int, other_ids: list[str]) -> None:
            base = sdata["test_rna"]
            other = copy_and_update_anndata(
                base[: len(other_ids)],
                AnnDataConfig(
                    count=len(other_ids), instance_ids=other_ids, regions="other_shapes"
                ),
            )
            other.obs["total_counts"] = 999
            table = ad.concat(
                {"own": base[:own], "other": other}, index_unique="_", uns_merge="first"
            )
            table.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
            sdata["test_rna"] = table

        return build

    @pytest.mark.parametrize(
        ("how", "cells", "counts"),
        [
            pytest.param("inner", (1, 2), [5, 10], id="inner"),
            pytest.param("left", (1, 2, 3, 4), [5, 10, None, None], id="left"),
        ],
    )
    def test_cells_stay_unmatched_when_only_another_region_annotates_their_ids(
        self, sdata, two_regions, how, cells, counts
    ):
        """Another region's rows never annotate the element, even when their ids overlap."""
        two_regions(own=2, other_ids=["test_cell_3", "test_cell_4"])
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts", how=how)
        #
        out = handler.query("test_shapes")
        assert key_values(out, "cell_id") == [f"test_cell_{i}" for i in cells]
        assert label_values(out["total_counts"]) == counts

    def test_labels_come_from_the_element_region_when_ids_are_reused_across_regions(
        self, sdata, two_regions
    ):
        """Ids repeated by another region are no grain violation: only the element's rows bind."""
        two_regions(own=4, other_ids=[f"test_cell_{i}" for i in (1, 2, 3, 4)])
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts")
        #
        out = handler.query("test_shapes")
        assert label_values(out["total_counts"]) == [5, 10, 15, 20]

    def test_the_rows_above_the_threshold_are_returned_when_where_is_a_comparison(self, sdata):
        """A comparison on a frame column filters the frame to the rows satisfying it."""
        handler = ShapesHandler.from_inputs(sdata, "test", where=where("score", 0.5, ">"))
        #
        out = handler.query("test_shapes")
        assert key_values(out, "cell_id") == ["test_cell_2", "test_cell_3", "test_cell_4"]


class TestPointsAnnotatedFrame:
    """The annotated frame ``query`` returns on a multi-partition points element."""

    @pytest.fixture
    def points_sdata(self):
        """Points in three partitions, annotated by a table over instance ids 0 to 3."""
        return create_sdata(
            SpatialDataConfig(
                points_table=True, points_config=PointsConfig(count=100, npartitions=3)
            )
        )

    def test_the_frame_stays_lazy_when_points_resolve_a_table_or_none(self, points_sdata):
        """With no bbox a dask frame comes back uncomputed, one label per matched point."""
        annotated = PointsHandler.from_inputs(
            points_sdata, points="test_points", column="total_counts"
        )
        plain = PointsHandler.from_inputs(points_sdata, points="test_points")
        #
        with dask.config.set(scheduler=refuse_compute):
            out = annotated.query("test_points")
            unannotated = plain.query("test_points")
        assert annotated.get_element("test_points", as_object=False).bounds is None
        assert isinstance(out, dd.DataFrame)
        assert isinstance(unannotated, dd.DataFrame)
        assert (out.npartitions, unannotated.npartitions) == (3, 3)
        #
        raw = points_sdata["test_points"].compute()
        result = out.compute()
        assert len(raw.index) == 100
        assert len(result.index) == 38
        assert result["instance_id"].nunique() == 4
        assert (result["total_counts"] == (result["instance_id"] + 1) * 5).all()

    def test_the_rows_without_a_bbox_equal_the_rows_clipped_to_the_points_extent(
        self, points_sdata
    ):
        """Reading the frame whole selects the rows its own extent as the bbox selects."""
        extent = get_extent(points_sdata["test_points"], "global")
        bbox = (*extent["y"], *extent["x"])
        #
        whole = PointsHandler.from_inputs(
            points_sdata, points="test_points", column="total_counts"
        ).query("test_points")
        clipped = PointsHandler.from_inputs(
            points_sdata, points="test_points", column="total_counts", bbox=bbox
        ).query("test_points")
        #
        pd.testing.assert_frame_equal(whole.compute(), clipped.compute())


class TestShapesGroupedRelation:
    """A grouped shapes query returns its grouped relation in place of the frame."""

    def test_the_relation_carries_no_geometry_or_instance_index(self, sdata):
        """Only the key and the reduced column remain, over a positional index."""
        shapes = sdata["test_shapes"]
        shapes["kind"] = pd.Categorical(["b", "a", "b", "a"], categories=["a", "b", "c"])
        shapes["size"] = [1, 2, 3, 4]
        handler = ShapesHandler.from_inputs(
            sdata, "test", shapes="test_shapes", column=agg("size", "sum"), groupby="kind"
        )
        #
        out = handler.query("test_shapes")
        assert isinstance(out, pd.DataFrame)
        assert (list(out.columns), out.index.tolist(), out.index.name, out.attrs) == (
            ["kind", "size"],
            [0, 1],
            None,
            {},
        )
        assert list(out.itertuples(index=False, name=None)) == [("a", 6), ("b", 4)]


class TestPointsGroupedRelation:
    """A grouped points query returns a computed grouped relation."""

    def test_the_relation_is_computed_when_the_points_span_partitions(self):
        """Three partitions reduce to one computed row per key."""
        cols = {"kind": ["a"] * 30 + ["b"] * 70, "weight": list(range(100))}
        points_sdata = create_sdata(
            SpatialDataConfig(
                points_table=True,
                points_config=PointsConfig(count=100, npartitions=3, cols=cols),
            )
        )
        handler = PointsHandler.from_inputs(
            points_sdata,
            points="test_points",
            column=[agg("weight", "sum"), agg("x", "count")],
            groupby="kind",
        )
        #
        out = handler.query("test_points")
        assert isinstance(out, pd.DataFrame)
        assert list(out.itertuples(index=False, name=None)) == [
            ("a", 435, 30),
            ("b", 4515, 70),
        ]
