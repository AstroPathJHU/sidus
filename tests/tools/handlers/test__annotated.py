"""tests for spatial data shapes accessor utilities."""

import anndata as ad
import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
from spatialdata import get_extent
from spatialdata.transformations import Scale, set_transformation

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
from sidus.tools.handlers import PointsHandler, ShapesHandler
from sidus.utils._spatial import BBox


class TestShapesHandler:
    """``ShapesHandler.query`` serves each element's frame, bounded and clipped."""

    def test_query_returns_frames_smallest_first_when_no_id_is_given(self, sdata):
        """No id returns each frame by id, smallest first; bounds span each and their union."""
        sdata["test2_shapes"] = create_polygons(
            CellPolygonConfig(sampleid="test2", offset=5.0, count=2)
        )
        handler = ShapesHandler.from_inputs(sdata, shapes=["test_shapes", "test2_shapes"])

        out = handler.query()

        assert list(out) == ["test2_shapes", "test_shapes"]
        for element_id, frame in out.items():
            pd.testing.assert_frame_equal(frame, handler.query(element_id))
        elements = [tuple(handler.get_attr("bounds", element_id=e))[:4] for e in out]
        expected = [[7.4822, 9.8263, 9.2246, 11.6647], [0.3597, 1.4939, 0.4435, 4.4403]]
        np.testing.assert_allclose(elements, expected, atol=1e-4)
        union = tuple(handler.get_bounds())[:4]
        np.testing.assert_allclose(union, [0.3597, 9.8263, 0.4435, 11.6647], atol=1e-4)

    def test_query_keeps_intersecting_rows_when_bbox_is_given(self, sdata):
        """The rows intersecting the box are kept, and the box bounds the element."""
        handler = ShapesHandler.from_inputs(
            sdata, sampleid="test", shapes="test_shapes", bbox=(1, 3, 1, 3)
        )

        out = handler.query("test_shapes")

        assert out.shape == (3, 6)
        assert sdata["test_shapes"].shape == (4, 6)
        assert handler.get_bbox("test_shapes", scope="both") == BBox(1, 3, 1, 3)
        assert handler.get_attr("bounds", element_id="test_shapes") == BBox(1, 3, 1, 3)


class TestPointsHandler:
    """``PointsHandler.query`` clips points to the bbox in element coordinates."""

    def test_query_clips_in_element_coordinates_when_transform_is_scaled(self, sdata):
        """A scaled bbox is inverted before clipping, and the clip keeps its edges."""
        points = sdata["test_points"]
        set_transformation(points, Scale([10, 10], axes=("x", "y")), "scaled")
        extent = get_extent(points, "global")
        scaled = PointsHandler.from_inputs(
            sdata, points="test_points", coordinate_system="scaled", bbox=(-10, 10, -10, 10)
        )
        edges = PointsHandler.from_inputs(
            sdata, points="test_points", bbox=(*extent["y"], *extent["x"])
        )

        clipped = scaled.query("test_points").compute()

        assert len(clipped.index) == 59
        assert clipped["x"].between(-1, 1).all()
        assert clipped["y"].between(-1, 1).all()
        pd.testing.assert_frame_equal(edges.query("test_points").compute(), points.compute())


class TestShapesAnnotatedFrame:
    """The annotated frame ``query`` returns when the query projects table labels."""

    def test_query_appends_labels_in_frame_order_when_column_is_a_label(self, sdata):
        """Labels follow the frame's rows and index, a matched missing label kept."""
        obs = sdata["test_rna"].obs
        obs["cell_id"] = pd.Categorical([f"test_cell_{i}" for i in (4, 3, 2, 1)])
        obs["total_counts"] = [20, 15, 10, 5]
        obs["lab"] = [4.5, 3.5, np.nan, 1.5]
        handler = ShapesHandler.from_inputs(sdata, "test", column=["total_counts", "lab"])

        out = handler.query("test_shapes")

        assert out.index.name == "cell_id"
        assert key_values(out, "cell_id") == [f"test_cell_{i}" for i in (1, 2, 3, 4)]
        assert out.columns.tolist() == [*sdata["test_shapes"].columns, "total_counts", "lab"]
        assert out["total_counts"].tolist() == [5, 10, 15, 20]
        assert label_values(out["lab"]) == [1.5, None, 3.5, 4.5]

    def test_null_table_key_matches_nothing_when_frame_key_is_null(self, sdata):
        """A null table key is dropped before the merge, so a null frame key binds no label."""
        sdata["test_shapes"]["link"] = ["test_cell_1", None, "test_cell_3", "test_cell_4"]
        obs = sdata["test_rna"].obs
        obs["cell_id"] = pd.Categorical(["test_cell_1", None, "test_cell_3", "test_cell_4"])
        column = {"total_counts": {"table_name": "test_rna"}}
        join = {"left_on": "link", "right_on": "cell_id", "how": "left"}
        handler = ShapesHandler.from_inputs(sdata, "test", column=column, join=join)

        out = handler.query("test_shapes")

        assert label_values(out["total_counts"]) == [5, None, 15, 20]

    def test_labels_come_from_named_table_when_it_is_not_the_sample_table(self, sdata):
        """The table the query names annotates the frame, not the sample's own table."""
        sdata["dummy"].obs["total_counts"] = [50, 60, 70, 80]
        column = {"total_counts": {"table_name": "dummy"}}
        handler = ShapesHandler.from_inputs(sdata, "test", column=column)

        out = handler.query("test_shapes")

        assert key_values(out, "cell_id") == [f"test_cell_{i}" for i in (1, 2, 3, 4)]
        assert out["total_counts"].tolist() == [50, 60, 70, 80]

    def test_labels_come_from_element_region_when_ids_repeat_across_regions(self, sdata):
        """Ids repeated by another region are no grain violation: only the element's bind."""
        base = sdata["test_rna"]
        ids = [f"test_cell_{i}" for i in (1, 2, 3, 4)]
        config = AnnDataConfig(count=4, instance_ids=ids, regions="other_shapes")
        other = copy_and_update_anndata(base, config)
        other.obs["total_counts"] = 999
        table = ad.concat({"own": base, "other": other}, index_unique="_", uns_merge="first")
        table.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
        sdata["test_rna"] = table
        handler = ShapesHandler.from_inputs(sdata, "test", column="total_counts")

        out = handler.query("test_shapes")

        assert label_values(out["total_counts"]) == [5, 10, 15, 20]


class TestPointsAnnotatedFrame:
    """The annotated frame ``query`` returns on a multi-partition points element."""

    def test_query_stays_lazy_when_points_are_annotated_or_plain(self):
        """With no bbox an annotated frame stays uncomputed dask; a plain one is the source."""
        config = PointsConfig(count=100, npartitions=3)
        points_sdata = create_sdata(SpatialDataConfig(points_table=True, points_config=config))
        annotated = PointsHandler.from_inputs(
            points_sdata, points="test_points", column="total_counts"
        )
        plain = PointsHandler.from_inputs(points_sdata, points="test_points")

        with dask.config.set(scheduler=refuse_compute):
            out = annotated.query("test_points")
            unannotated = plain.query("test_points")

        assert unannotated is points_sdata["test_points"]
        assert annotated.get_element("test_points", as_object=False).bounds is None
        assert isinstance(out, dd.DataFrame)
        assert out.npartitions == 3
        result = out.compute()
        assert len(result.index) == 38
        assert result["instance_id"].nunique() == 4
        assert (result["total_counts"] == (result["instance_id"] + 1) * 5).all()
