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
from sidus.tools.elements._resolver import (
    _elements_from_requests,
    build_element_requests,
    resolve_elements,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler import ElementHandler
from sidus.tools.handlers._labels import LabelsHandler
from sidus.utils._spatial import BBox


class TestElementHandler:
    """Tests for local-scope construction and convenience input path."""

    def test_should_construct_handler_from_resolved_local_scope(self, sdata_image):
        """Resolved constructor should preserve scoped typed handlers."""
        sdata, request_set, context_request = build_element_requests(
            data=sdata_image,
            sampleid="test",
            element_type=None,
            images="hires_image",
            shapes="shapes",
        )
        sdata, elements, context = _elements_from_requests(
            data=sdata,
            element_type=None,
            context=context_request,
            request_set=request_set,
        )

        handler = ElementHandler(sdata, elements, context)
        assert len(handler.elements) == 4

        assert all(e.element_type == DataElementType.IMAGES for e in handler.images)
        assert all(e.element_type == DataElementType.SHAPES for e in handler.shapes)
        assert all(e.element_type == DataElementType.POINTS for e in handler.points)

    def test_constructor_should_copy_element_sequence_to_list(self, sdata_image):
        """Constructor should accept a sequence and store a list copy."""
        sdata, request_set, context_request = build_element_requests(
            data=sdata_image,
            sampleid="test",
            element_type="images",
            images="hires_image",
        )
        sdata, elements, context = _elements_from_requests(
            data=sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )

        handler = ElementHandler(sdata, tuple(elements), context)
        assert len(handler.elements) == 1
        assert isinstance(handler.elements, list)
        assert [e.element_id for e in handler.elements] == [e.element_id for e in elements]

    def test_from_inputs_should_remain_explicit_convenience_resolution_path(self, sdata_image):
        """from_inputs should resolve and construct equivalent local scope."""
        from_inputs_handler = ElementHandler.from_inputs(
            data=sdata_image,
            sampleid="test",
            element_type="images",
            images="hires_image",
        )
        assert len(from_inputs_handler.elements) == 1
        #
        sdata, request_set, context_request = build_element_requests(
            data=sdata_image,
            sampleid="test",
            element_type="images",
            images="hires_image",
        )
        sdata, elements, context = _elements_from_requests(
            data=sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )
        manual_handler = ElementHandler(sdata, elements, context)
        #
        assert from_inputs_handler.element_ids == manual_handler.element_ids
        assert from_inputs_handler.samples == manual_handler.samples
        assert from_inputs_handler.coordinate_system == manual_handler.coordinate_system

    def test_should_allow_empty_local_scope(self):
        """Empty local scope should be allowed for optional element groups."""
        handler = ElementHandler(SpatialData(), [], SpatialContext())
        assert not handler.elements

    def test_labels_handler_is_typed_when_labels_selected(self, sdata_labels):
        """The labels accessor and the labels type's typed handler, spatial or not, are one."""
        handler = ElementHandler.from_inputs(sdata_labels, "test", labels="labels")
        spatial = handler.handler_for_element_type(DataElementType.LABELS, spatial=True)

        assert isinstance(handler.labels, LabelsHandler)
        assert handler.handler_for_element_type(DataElementType.LABELS) is handler.labels
        assert spatial is handler.labels

    def test_get_global_bounds_should_return_input_bbox(self, sdata_image):
        """Explicit input bbox should be returned without mutating context."""
        handler = ElementHandler.from_inputs(data=sdata_image, sampleid="test")

        out = handler.get_global_bounds(bbox=(1, 2, 3, 4))

        assert out == BBox.from_input((1, 2, 3, 4))
        assert handler.context.bounds is None

    def test_get_global_bounds_should_return_cached_context_bounds(self, sdata_image):
        """Cached context bounds should be preferred before recomputation."""
        handler = ElementHandler.from_inputs(data=sdata_image, sampleid="test")
        handler.context.bounds = (0, 10, 0, 20)

        out = handler.get_global_bounds()

        assert out == BBox.from_input((0, 10, 0, 20))

    def test_set_global_bounds_should_aggregate_spatial_elements(self, sdata_image):
        """Spatial extent should aggregate bbox/bounds across spatial types."""
        handler = ElementHandler.from_inputs(data=sdata_image, sampleid="test")
        for element in handler.elements:
            if element.element_type == DataElementType.TABLES:
                continue
            element.bbox = BBox.from_input((0, 10, 0, 10))
            element.bounds = None

        shape_element = next(
            e for e in handler.elements if e.element_type == DataElementType.SHAPES
        )
        shape_element.bbox = BBox.from_input((-5, 20, 3, 30))

        handler.set_global_bounds()

        assert handler.context.bounds == BBox.from_input((-5, 20, 0, 30))

    def test_set_global_bounds_should_ignore_tables(self, sdata_image):
        """Tables should not be considered when aggregating spatial extent."""
        handler = ElementHandler.from_inputs(data=sdata_image, sampleid="test")

        spatial = [e for e in handler.elements if e.element_type != DataElementType.TABLES]
        assert spatial
        for element in spatial:
            element.bbox = BBox.from_input((0, 5, 0, 5))
            element.bounds = None

        handler.set_global_bounds()

        assert handler.context.bounds == BBox.from_input((0, 5, 0, 5))

    def test_set_global_bounds_should_raise_without_spatial_elements(self):
        """Table-only or empty element selections should raise clear errors."""
        handler = ElementHandler(SpatialData(), [], SpatialContext())

        with pytest.raises(ValueError, match=r"No elements found for provided inputs.*"):
            handler.set_global_bounds()

    def test_add_elements_appends_new_elements_and_invalidates_bounds(self, sdata_image):
        """New element ids extend the handler and clear cached global bounds."""
        handler = ElementHandler.from_inputs(
            data=sdata_image, element_type="images", images="hires_image"
        )
        handler.context.bounds = (0, 10, 0, 10)
        _, new_elements, _ = resolve_elements(
            handler.sdata, element_type="shapes", shapes="shapes", sampleid="test"
        )

        handler.add_elements(new_elements)

        assert handler.element_ids == ["test_hires_image", "test_shapes"]
        assert [e.element_id for e in handler.shapes.elements] == ["test_shapes"]
        assert handler.context.bounds is None

    def test_add_elements_replaces_an_existing_element_by_id(self, sdata_image):
        """An element with a held id replaces the original in both element lists."""
        handler = ElementHandler.from_inputs(
            data=sdata_image, element_type="shapes", shapes="shapes", sampleid="test"
        )
        _, new_elements, _ = resolve_elements(
            handler.sdata,
            element_type="shapes",
            shapes={"shapes": {"bbox": (0, 5, 0, 5)}},
            sampleid="test",
        )

        handler.add_elements(new_elements)

        assert handler.element_ids == ["test_shapes"]
        assert handler.elements[0] is new_elements[0]
        assert handler.shapes.elements == [new_elements[0]]
        assert handler.elements[0].bbox == BBox.from_input((0, 5, 0, 5))

    def test_coordinate_system_change_should_reset_and_recompute_extent(self, sdata_image):
        """Coordinate-system changes should clear and allow extent recompute."""
        handler = ElementHandler.from_inputs(data=sdata_image, sampleid="test")

        spatial = [e for e in handler.elements if e.element_type != DataElementType.TABLES]
        for element in spatial:
            element.bbox = BBox.from_input((0, 10, 0, 10))
            element.bounds = None

        shape_element = next(e for e in spatial if e.element_type == DataElementType.SHAPES)
        shape_element.bbox = BBox.from_input((0, 20, 0, 20))

        handler.set_global_bounds()
        assert handler.context.bounds == BBox.from_input((0, 20, 0, 20))

        new_coordinate_system = "scale0" if handler.coordinate_system != "scale0" else "global"
        handler.coordinate_system = new_coordinate_system

        assert handler.context.bounds is None
        assert all(element.bbox is None for element in spatial)

        for element in spatial:
            element.bbox = BBox.from_input((1, 6, 2, 7))
            element.bounds = None
        shape_element.bbox = BBox.from_input((-2, 8, -3, 9))

        out = handler.get_global_bounds()
        assert out == BBox.from_input((-2, 8, -3, 9))


class TestElementHandlerQuery:
    """Tests for `ElementHandler.query` dispatch and its `SpatialData` form."""

    def test_returns_each_elements_result_keyed_in_element_order(self, sdata_image):
        """Every resolved element maps to its kind's result, in element order, lazily."""
        handler = ElementHandler.from_inputs(sdata_image, "test", column="total_counts")
        #
        with dask.config.set(scheduler=refuse_compute):
            out = handler.query()
        #
        assert list(out) == [
            "test_hires_image",
            "test_lowres_image",
            "test_shapes",
            "test_points",
            "test_rna",
        ]
        assert isinstance(out["test_hires_image"], DataArray)
        assert dict(out["test_hires_image"].sizes) == {"c": 3, "y": 64, "x": 128}
        assert isinstance(out["test_shapes"], GeoDataFrame)
        assert out["test_shapes"]["total_counts"].tolist() == [5, 10, 15, 20]
        assert isinstance(out["test_points"], dd.DataFrame)
        assert list(out["test_rna"]) == [5, 10, 15, 20]

    def test_returns_one_elements_result_when_element_id_is_given(self, sdata_image):
        """A named element returns its result alone; an unresolved id raises."""
        handler = ElementHandler.from_inputs(sdata_image, "test", column="total_counts")
        assert list(handler.query("test_rna")) == [5, 10, 15, 20]

    def test_as_sdata_keeps_transforms_attrs_and_subset_tables(self, sdata_image):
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

    def test_as_sdata_limits_a_table_to_the_instances_left_in_its_shapes(self, sdata_image):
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

    def test_as_sdata_holds_only_the_named_element(self, sdata_image):
        """A named element with ``as_sdata`` returns a `SpatialData` of that element."""
        handler = ElementHandler.from_inputs(sdata_image, "test")
        #
        out = handler.query("test_shapes", as_sdata=True)
        #
        assert isinstance(out, SpatialData)
        assert list(out.shapes) == ["test_shapes"]
        assert not out.tables
        assert not out.images

    def test_as_sdata_holds_a_lone_table_with_its_annotation_keys(self, sdata_image):
        """A table selected without its element still forms a `SpatialData` with its keys."""
        handler = ElementHandler.from_inputs(sdata_image, "test", element_type="tables")
        #
        out = handler.query("test_rna", as_sdata=True)
        #
        assert list(out.tables) == ["test_rna"]
        assert not out.shapes
        table = out["test_rna"]
        assert {"regions", "cell_id", "sampleid"} <= set(table.obs.columns)
        source_attrs = sdata_image["test_rna"].uns["spatialdata_attrs"]
        assert table.uns["spatialdata_attrs"] == source_attrs

    @pytest.mark.parametrize(
        ("config", "bbox", "expected"),
        [
            (LabelsConfig(shape=(32, 32)), (0, 16, 0, 16), [1]),
            (LabelsConfig(shape=(32, 32), multiscale=True), (0, 16, 0, 16), [1]),
            (LabelsConfig(shape=(32, 32)), None, [1, 2, 3]),
        ],
        ids=["cropped", "cropped-multiscale", "uncropped"],
    )
    def test_as_sdata_limits_a_table_to_the_ids_of_its_cropped_labels(
        self, config, bbox, expected
    ):
        """A box that crops labels drops the rows of the ids outside the crop."""
        sdata = create_sdata(SpatialDataConfig())
        sdata.labels["test_labels"] = create_labels(config)
        obs = pd.DataFrame(
            {
                "cell": [1, 2, 3],
                "region": pd.Categorical(["test_labels"] * 3),
                "sampleid": "test",
            },
            index=["0", "1", "2"],
        )
        sdata.tables["test_labels_table"] = TableModel.parse(
            AnnData(obs=obs), region="test_labels", region_key="region", instance_key="cell"
        )
        handler = ElementHandler.from_inputs(
            sdata, "test", labels="labels", tables="labels_table", bbox=bbox
        )
        #
        out = handler.query(as_sdata=True)
        #
        assert out["test_labels_table"].obs["cell"].tolist() == expected

    def test_as_sdata_without_clauses_or_box_leaves_the_points_lazy(self):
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

    @pytest.mark.parametrize(
        "restriction",
        [{"where": {"status": "kept"}}, {"bbox": (0, 2, 0, 2)}],
        ids=["filter", "bbox"],
    )
    def test_as_sdata_restricts_a_table_through_points_computing_only_the_key(
        self, mocker, restriction
    ):
        """A points frame restricting its table computes its key column and nothing else."""
        sdata = create_sdata(SpatialDataConfig(points_table=True))
        frame = pd.DataFrame(
            {
                "x": [0.5, 1.5, 5.0, 6.0],
                "y": [0.5, 1.5, 5.0, 6.0],
                "instance_id": [0, 1, 2, 3],
                "status": ["kept", "kept", "dropped", "dropped"],
            }
        )
        sdata["test_points"] = PointsModel.parse(
            dd.from_pandas(frame, npartitions=2), instance_key="instance_id"
        )
        handler = ElementHandler.from_inputs(
            sdata, "test", points="points", tables="points_table", **restriction
        )
        series_spy = mocker.spy(dd.Series, "compute")
        frame_spy = mocker.spy(dd.DataFrame, "compute")
        #
        out = handler.query(as_sdata=True)
        #
        assert series_spy.call_count == 1
        assert series_spy.call_args.args[0].name == "instance_id"
        assert frame_spy.call_count == 0
        assert out["test_points_table"].obs["instance_id"].tolist() == [0, 1]

    @pytest.mark.parametrize(
        ("order", "element_ids"),
        [("sorted", ["test_rna", "test_shapes"]), ("first_seen", ["test_shapes", "test_rna"])],
        ids=["sorted", "first_seen"],
    )
    def test_a_grouped_plan_returns_one_relation_led_by_the_element_id(
        self, sdata, order, element_ids
    ):
        """Shapes and table relations concatenate outer; a named element's stands bare."""
        handler = ElementHandler.from_inputs(
            sdata,
            "test",
            element_type=["shapes", "tables"],
            shapes={
                "shapes": {
                    "groupby": groupby("region", order=order),
                    "column": agg("phenotype", "count"),
                }
            },
            tables={
                "rna": {
                    "groupby": groupby("sampleid", order=order),
                    "column": agg("var1", "sum"),
                }
            },
        )
        rows = {
            "test_shapes": [
                ["test_shapes", "stroma", 1, None, None],
                ["test_shapes", "tumor", 3, None, None],
            ],
            "test_rna": [["test_rna", None, None, "test", 18]],
        }
        #
        out = handler.query()
        bare = handler.query("test_shapes")
        #
        assert list(out.columns) == ["element_id", "region", "phenotype", "sampleid", "var1"]
        assert out["element_id"].cat.categories.tolist() == element_ids
        assert out.astype(object).where(out.notna(), None).to_numpy().tolist() == [
            row for element_id in element_ids for row in rows[element_id]
        ]
        assert list(bare.itertuples(index=False, name=None)) == [("stroma", 1), ("tumor", 3)]

    def test_categorical_keys_keep_their_dtype_when_their_categories_differ(self, sdata):
        """``sampleid`` is ``test`` on one table and ``dummy`` on the other."""
        grouped = {"groupby": "sampleid", "column": agg("var1", "sum")}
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

    def test_a_grouped_selection_refuses_an_element_without_a_grouping(self, sdata_image):
        """The image carries no plan, so it cannot join the grouped relation."""
        handler = ElementHandler.from_inputs(
            sdata_image,
            "test",
            element_type=["images", "shapes"],
            shapes={"shapes": {"groupby": "region", "column": agg("phenotype", "count")}},
        )
        with pytest.raises(QueryFormRefusalError, match="cannot hold the images element"):
            handler.query()

    def test_as_sdata_refuses_a_grouped_plan_before_any_read(self, sdata):
        """A grouped plan whose read would refuse its float key is refused for its form first."""
        handler = ElementHandler.from_inputs(sdata, tables="dummy", groupby="another_column")
        #
        with pytest.raises(CompileError, match="a grouping key is a column"):
            handler.query()
        with pytest.raises(QueryFormRefusalError, match="The as_sdata form"):
            handler.query(as_sdata=True)
