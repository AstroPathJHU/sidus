"""Tests for ElementHandler resolved-scope behavior."""

import dask
import dask.dataframe as dd
import pandas as pd
import pytest
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import PointsModel, TableModel
from spatialdata.transformations import Scale, get_transformation, set_transformation
from xarray import DataArray

from sidus.logging.exceptions import CompileError, QueryFormRefusalError
from sidus.testing import (
    LabelsConfig,
    PointsConfig,
    SpatialDataConfig,
    create_labels,
    create_sdata,
    refuse_compute,
)
from sidus.tools import agg, groupby
from sidus.tools.elements._elements import SpatialContext
from sidus.tools.elements._resolver import resolve_elements
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler import ElementHandler
from sidus.tools.handlers._labels import LabelsHandler
from sidus.utils._spatial import BBox


class TestElementHandler:
    """``ElementHandler`` construction, global bounds, and added elements."""

    def test_typed_handlers_hold_their_elements_when_constructed(self, sdata_image):
        """Each typed handler holds the resolved elements of its type, stored as a list.

        The labels type's handler, spatial or not, is the labels accessor.
        """
        sdata_image.labels["test_labels"] = create_labels(LabelsConfig())
        sdata, elements, context = resolve_elements(
            sdata_image, "test", images="hires_image", labels="labels", shapes="shapes"
        )

        handler = ElementHandler(sdata, tuple(elements), context)

        assert handler.elements == elements
        assert [e.element_id for e in handler.images] == ["test_hires_image"]
        assert [e.element_id for e in handler.labels] == ["test_labels"]
        assert [e.element_id for e in handler.shapes] == ["test_shapes"]
        assert [e.element_id for e in handler.points] == ["test_points"]
        assert [e.element_id for e in handler.tables] == ["test_rna"]
        assert isinstance(handler.labels, LabelsHandler)
        for spatial in (False, True):
            labels = handler.handler_for_element_type(DataElementType.LABELS, spatial=spatial)
            assert labels is handler.labels

    def test_global_bounds_prefer_explicit_box_then_cache_when_given(self, sdata_image):
        """An explicit bbox wins without touching the context; cached bounds come next."""
        handler = ElementHandler.from_inputs(data=sdata_image, sampleid="test")

        out = handler.get_global_bounds(bbox=(1, 2, 3, 4))

        assert out == BBox(ymin=1, ymax=2, xmin=3, xmax=4)
        assert handler.context.bounds is None
        handler.context.bounds = (0, 10, 0, 20)
        assert handler.get_global_bounds() == BBox(ymin=0, ymax=10, xmin=0, xmax=20)

    def test_set_global_bounds_raises_when_handler_is_empty(self):
        """An empty handler constructs but has no elements to bound."""
        handler = ElementHandler(SpatialData(), [], SpatialContext())

        assert not handler.elements
        with pytest.raises(ValueError, match="No elements found for provided inputs"):
            handler.set_global_bounds()

    def test_add_elements_appends_or_replaces_when_id_is_new_or_held(self, sdata_image):
        """A new id is appended, a held id replaced, and the cached bounds cleared."""
        handler = ElementHandler.from_inputs(
            data=sdata_image, element_type="images", images="hires_image"
        )
        handler.context.bounds = (0, 10, 0, 10)
        selector = {"element_type": "shapes", "shapes": "test_shapes"}
        _, first, _ = resolve_elements(handler.sdata, **selector)
        _, second, _ = resolve_elements(handler.sdata, **selector)

        handler.add_elements(first)

        assert handler.element_ids == ["test_hires_image", "test_shapes"]
        assert handler.shapes.elements == first
        assert handler.context.bounds is None

        handler.add_elements(second)

        assert handler.element_ids == ["test_hires_image", "test_shapes"]
        assert handler.elements[1] is second[0]
        assert handler.shapes.elements == second

    def test_bounds_union_recomputes_when_coordinate_system_changes(self, sdata_image):
        """Bounds span the spatial boxes, skipping tables, and recompute in a new system."""
        handler = ElementHandler.from_inputs(data=sdata_image, sampleid="test")
        spatial = [e for e in handler.elements if e.element_type != DataElementType.TABLES]
        shapes = handler.shapes.elements[0]
        for element in spatial:
            element.bbox = BBox(ymin=0, ymax=10, xmin=0, xmax=10)
        shapes.bbox = BBox(ymin=-5, ymax=20, xmin=3, xmax=30)

        handler.set_global_bounds()

        assert handler.context.bounds == BBox(ymin=-5, ymax=20, xmin=0, xmax=30)

        handler.coordinate_system = "scale0"

        assert handler.context.bounds is None
        assert [element.bbox for element in spatial] == [None] * 4
        for element in spatial:
            element.bbox = BBox(ymin=1, ymax=6, xmin=2, xmax=7)
        shapes.bbox = BBox(ymin=-2, ymax=8, xmin=-3, xmax=9)
        assert handler.get_global_bounds() == BBox(ymin=-2, ymax=8, xmin=-3, xmax=9)


class TestElementHandlerQuery:
    """Tests for `ElementHandler.query` dispatch and its `SpatialData` form."""

    def test_results_keyed_in_element_order_when_no_element_is_named(self, sdata_image):
        """Results are keyed lazily in element order; a named element returns only its own."""
        handler = ElementHandler.from_inputs(sdata_image, "test", column="total_counts")
        #
        with dask.config.set(scheduler=refuse_compute):
            out = handler.query()
        #
        assert list(out) == handler.element_ids
        assert isinstance(out["test_hires_image"], DataArray)
        assert dict(out["test_hires_image"].sizes) == {"c": 3, "y": 64, "x": 128}
        assert isinstance(out["test_shapes"], GeoDataFrame)
        assert out["test_shapes"]["total_counts"].tolist() == [5, 10, 15, 20]
        assert isinstance(out["test_points"], dd.DataFrame)
        assert list(out["test_rna"]) == [5, 10, 15, 20]
        assert list(handler.query("test_rna")) == [5, 10, 15, 20]

    def test_as_sdata_keeps_transforms_and_attrs_when_filtered(self, sdata_image):
        """The `SpatialData` form holds every result with its spatial metadata intact."""
        scale = Scale([2, 2], axes=("x", "y"))
        set_transformation(sdata_image["test_shapes"], scale, "scaled")
        points_attrs = dict(sdata_image["test_points"].attrs)
        handler = ElementHandler.from_inputs(
            sdata_image, "test", where={"total_counts": [5, 10]}
        )
        #
        out = handler.query(as_sdata=True)
        #
        assert isinstance(out, SpatialData)
        assert sorted(out.images) == ["test_hires_image", "test_lowres_image"]
        assert get_transformation(out["test_shapes"], "scaled") == scale
        assert out["test_shapes"].index.name == "cell_id"
        assert out["test_shapes"].index.tolist() == ["test_cell_1", "test_cell_2"]
        assert dict(out["test_points"].attrs) == points_attrs
        assert isinstance(out["test_rna"], AnnData)
        assert out["test_rna"].obs["total_counts"].tolist() == [5, 10]
        source_attrs = sdata_image["test_rna"].uns["spatialdata_attrs"]
        assert out["test_rna"].uns["spatialdata_attrs"] == source_attrs

    def test_table_keeps_instances_left_in_shapes_when_box_drops_some(self, sdata_image):
        """A bbox that drops shapes drops their rows from the table annotating them."""
        handler = ElementHandler.from_inputs(
            sdata_image,
            "test",
            shapes="shapes",
            tables="rna",
            where={"total_counts": [5, 10, 15]},
            bbox=(0, 2, 0, 2),
        )
        #
        out = handler.query(as_sdata=True)
        #
        assert out["test_shapes"].index.tolist() == ["test_cell_1", "test_cell_2"]
        assert out["test_rna"].obs["cell_id"].tolist() == ["test_cell_1", "test_cell_2"]
        assert out["test_rna"].obs["total_counts"].tolist() == [5, 10]

    def test_as_sdata_holds_lone_table_when_table_is_named(self, sdata_image):
        """A named table alone forms a `SpatialData`, keeping its annotation keys and attrs."""
        handler = ElementHandler.from_inputs(sdata_image, "test")
        #
        out = handler.query("test_rna", as_sdata=True)
        #
        assert list(out.tables) == ["test_rna"]
        assert not out.shapes
        assert not out.images
        table = out["test_rna"]
        assert {"regions", "cell_id", "sampleid"} <= set(table.obs.columns)
        source_attrs = sdata_image["test_rna"].uns["spatialdata_attrs"]
        assert table.uns["spatialdata_attrs"] == source_attrs

    @pytest.mark.parametrize(
        "sdata_labels", [False, True], indirect=True, ids=["single-scale", "multiscale"]
    )
    def test_table_keeps_ids_inside_crop_when_box_crops_labels(self, sdata_labels):
        """A box that crops labels drops the rows of the ids outside the crop."""
        region = pd.Categorical(["test_labels"] * 2)
        cells = {"cell": [1, 9], "region": region, "sampleid": "test"}
        obs = pd.DataFrame(cells, index=["0", "1"])
        sdata_labels.tables["test_labels_table"] = TableModel.parse(
            AnnData(obs=obs), region="test_labels", region_key="region", instance_key="cell"
        )
        handler = ElementHandler.from_inputs(
            sdata_labels, "test", labels="labels", tables="labels_table", bbox=(0, 16, 0, 16)
        )
        #
        out = handler.query(as_sdata=True)
        #
        assert out["test_labels_table"].obs["cell"].tolist() == [1]

    def test_as_sdata_leaves_points_lazy_when_no_clause_or_box(self):
        """An element with no clauses and no box keeps its table whole, computing nothing."""
        sdata = create_sdata(
            SpatialDataConfig(points_config=PointsConfig(npartitions=3), points_table=True)
        )
        handler = ElementHandler.from_inputs(sdata, "test")
        #
        with dask.config.set(scheduler=refuse_compute):
            out = handler.query(as_sdata=True)
        #
        assert isinstance(out["test_points"], dd.DataFrame)
        assert out["test_points"].npartitions == 3
        assert out["test_points_table"].obs["instance_id"].tolist() == [0, 1, 2, 3]

    def test_points_restrict_table_computing_key_once_when_filtered(self, mocker):
        """A filtered points frame restricts its table, computing its key column once."""
        sdata = create_sdata(SpatialDataConfig(points_table=True))
        xy = [0.5, 1.5, 5.0, 6.0]
        status = ["kept", "kept", "dropped", "dropped"]
        frame = pd.DataFrame({"x": xy, "y": xy, "instance_id": [0, 1, 2, 3], "status": status})
        sdata["test_points"] = PointsModel.parse(
            dd.from_pandas(frame, npartitions=2), instance_key="instance_id"
        )
        handler = ElementHandler.from_inputs(
            sdata, "test", points="points", tables="points_table", where={"status": "kept"}
        )
        spy = mocker.spy(dd.Series, "compute")
        #
        out = handler.query(as_sdata=True)
        #
        assert spy.call_count == 1
        assert out["test_points_table"].obs["instance_id"].tolist() == [0, 1]

    @pytest.mark.parametrize(
        ("order", "element_ids"),
        [("sorted", ["test_rna", "test_shapes"]), ("first_seen", ["test_shapes", "test_rna"])],
        ids=["sorted", "first_seen"],
    )
    def test_relations_concatenate_in_plan_order_when_grouped(self, sdata, order, element_ids):
        """Shapes and table relations concatenate outer; a named element's stands bare."""
        region, sample = groupby("region", order=order), groupby("sampleid", order=order)
        shapes = {
            "shapes": {"groupby": region, "column": ["region", agg("phenotype", "count")]}
        }
        tables = {"rna": {"groupby": sample, "column": ["sampleid", agg("var1", "sum")]}}
        handler = ElementHandler.from_inputs(
            sdata, "test", element_type=["shapes", "tables"], shapes=shapes, tables=tables
        )
        rows = {
            "test_shapes": [("stroma", 1, None, None), ("tumor", 3, None, None)],
            "test_rna": [(None, None, "test", 18)],
        }
        #
        out = handler.query()
        bare = handler.query("test_shapes")
        #
        expected = [[eid, *row] for eid in element_ids for row in rows[eid]]
        assert list(out.columns) == ["element_id", "region", "phenotype", "sampleid", "var1"]
        assert out["element_id"].cat.categories.tolist() == element_ids
        assert out.astype(object).where(out.notna(), None).to_numpy().tolist() == expected
        assert list(bare.itertuples(index=False, name=None)) == [("stroma", 1), ("tumor", 3)]

    def test_categorical_keys_keep_their_dtype_when_their_categories_differ(self, sdata):
        """Grouped tables concatenate under the union of their key's categories."""
        grouped = {"groupby": "sampleid", "column": ["sampleid", agg("var1", "sum")]}
        handler = ElementHandler.from_inputs(
            sdata, "test", element_type=["tables"], tables={"rna": grouped, "dummy": grouped}
        )
        #
        out = handler.query()
        #
        assert out["sampleid"].cat.categories.tolist() == ["test", "dummy"]
        assert list(out.itertuples(index=False, name=None)) == [
            ("dummy", "dummy", 18),
            ("test_rna", "test", 18),
        ]

    def test_grouped_selection_refuses_element_when_it_has_no_grouping(self, sdata_image):
        """The image carries no plan, so it cannot join the grouped relation."""
        handler = ElementHandler.from_inputs(
            sdata_image,
            "test",
            element_type=["images", "shapes"],
            shapes={"shapes": {"groupby": "region", "column": agg("phenotype", "count")}},
        )
        with pytest.raises(QueryFormRefusalError, match="cannot hold the images element"):
            handler.query()

    def test_as_sdata_form_refused_before_read_when_plan_is_grouped(self, sdata):
        """A grouped plan is refused for its form before its read can refuse its float key."""
        grouped = {"column": "another_column", "groupby": "another_column"}
        handler = ElementHandler.from_inputs(sdata, tables="dummy", **grouped)
        #
        with pytest.raises(CompileError, match="a grouping key is a column"):
            handler.query()
        with pytest.raises(QueryFormRefusalError, match="The as_sdata form"):
            handler.query(as_sdata=True)
