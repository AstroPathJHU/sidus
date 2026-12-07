"""tests for tools.elements._resolver."""

import dask.array as da
import pytest
from spatialdata.transformations import Identity, set_transformation
from xarray import DataArray

from sidus.logging.exceptions import TableAnalysisSelectionError
from sidus.tools._query._query import Query
from sidus.tools.elements._elements import (
    BaseElement,
    ElementRequest,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._input_parsers import build_element_requests
from sidus.tools.elements._resolver import (
    ElementResolver,
    _elements_from_requests,
    resolve_elements,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.elements.dsl import image, shape, table


class TestElementResolver:
    """Representative public table-resolution orchestration coverage."""

    def test_table_resolves_selected_column(self, sdata):
        """A selected table carries its resolved table filter through the wrapper."""
        elements, _ = ElementResolver.from_inputs(
            data=sdata,
            element_type="tables",
            sampleid="test",
            tables="test_rna",
            column="total_counts",
        ).resolve()

        assert elements == [
            TablesElement(
                element_id="test_rna",
                sampleid="test",
                query=Query(column="total_counts"),
            )
        ]

    def test_raises_when_effective_table_query_attaches_nowhere(self, sdata):
        """Effective query sources must attach to a final resolved element."""
        resolver = ElementResolver.from_inputs(
            data=sdata,
            element_type="tables",
            sampleid="test",
            tables="test_rna",
            column="missing",
        )

        with pytest.raises(ValueError, match=r"column.*missing"):
            resolver.resolve()

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"layer_name": "normalized"}, [Query(layer_name="normalized")] * 2),
            (
                {"tables": {"test_rna": {"layer_name": "normalized"}, "dummy": {}}},
                [Query(layer_name="normalized"), Query()],
            ),
        ],
        ids=["global", "table-mapping"],
    )
    def test_layer_name_is_a_table_query_when_global_or_mapped(self, sdata, kwargs, expected):
        """A global ``layer_name`` is the query of every table and a mapped one of its table."""
        resolver = ElementResolver.from_inputs(
            data=sdata, element_type="tables", strict=False, **kwargs
        )

        elements, _ = resolver.resolve()

        assert [element.element_id for element in elements] == ["test_rna", "dummy"]
        assert [element.query for element in elements] == expected

    @pytest.mark.parametrize(
        ("element_type", "key", "column"),
        [
            ("shapes", "test_shapes", "phenotype"),
            ("points", "test_points", "genes"),
        ],
        ids=["shapes", "points"],
    )
    def test_resolve_requested_ids(self, sdata_image, element_type, key, column):
        """Requested element ids resolve to the corresponding typed elements."""
        other_key = f"other_{element_type}"
        sdata_image[other_key] = sdata_image[key].copy()
        keys_to_request = [key, other_key]
        resolver = ElementResolver.from_inputs(
            data=sdata_image,
            element_type=element_type,
            column=column,
            **{element_type: keys_to_request},
        )

        elements, _ = resolver.resolve()

        assert {e.element_id for e in elements} == set(keys_to_request)
        assert all(
            resolver.sdata[element.element_id] is sdata_image[element.element_id]
            for element in elements
        )
        assert all(e.query.fields == (column,) for e in elements)

    def test_shapes_raise_when_requested_coordinate_system_excludes_one(self, sdata_image):
        """Resolution raises when a requested shape lacks the coordinate system."""
        sdata_image["other_shapes"] = sdata_image["test_shapes"].copy()
        set_transformation(
            sdata_image["other_shapes"],
            transformation=Identity(),
            to_coordinate_system="test",
        )
        shapes = ["test_shapes", "other_shapes"]
        resolver = ElementResolver.from_inputs(
            data=sdata_image,
            shapes=shapes,
            element_type="shapes",
            coordinate_system="test",
        )
        with pytest.raises(ValueError, match="The coordinate system was not found in "):
            resolver.resolve()

    def test_resolve_keeps_partial_sample_coverage_when_not_strict(self, sdata):
        """A selector missing from one of several samples resolves where present."""
        elements, _ = ElementResolver.from_inputs(
            data=sdata,
            sampleid=["test", "other"],
            element_type="shapes",
            shapes={"shapes": {}},
            strict=False,
        ).resolve()

        assert [e.element_id for e in elements] == ["test_shapes"]

    def test_untyped_scalar_element_ids_keep_types_separate(self, sdata_image):
        """Explicit scalar selectors for different types all resolve."""
        es = ElementResolver.from_inputs(
            data=sdata_image,
            element_type=None,
            shapes="test_shapes",
            images="test_hires_image",
        )
        elements, _ = es.resolve()

        expected = {("images", "test_hires_image"), ("shapes", "test_shapes")}
        assert {(e.element_type, e.element_id) for e in elements} == expected

    def test_should_resolve_requests_added_after_init(self, sdata_image):
        """Incremental request additions should resolve across element types."""
        resolver = ElementResolver.from_inputs(data=sdata_image, element_type=None)
        resolver.add_request(image(element_id="hires_image", sampleid="test"))
        resolver.add_request(shape(element_id="shapes", sampleid="test"))
        # test with a direct input
        resolver.add_request(
            table(
                element_id=sdata_image["test_rna"],
                sampleid="test",
                name="new",
            )
        )
        first, _ = resolver.resolve()
        assert {
            (e.element_type, e.element_id)
            for e in first
            if e.element_type
            in (DataElementType.IMAGES, DataElementType.SHAPES, DataElementType.TABLES)
        } == {
            (DataElementType.IMAGES, "test_hires_image"),
            (DataElementType.SHAPES, "test_shapes"),
            (DataElementType.TABLES, "test_new"),
        }
        second, _ = resolver.resolve()
        assert len(first) == len(second) == 3
        assert [e.element_id for e in first] == [e.element_id for e in second]

    def test_add_request_rejects_unsupported_properties(self, sdata_image):
        """add_request validates built request configs with the resolver setting."""
        resolver = ElementResolver.from_inputs(data=sdata_image, element_type=None)
        with pytest.raises(
            ValueError, match="Invalid element properties: foo for element type 'images'"
        ):
            resolver.add_request(image(element_id="hires_image", sampleid="test", foo=1))

    def test_add_request_rejects_direct_request_before_registration(self):
        """Invalid direct-request kwargs raise before the element is registered."""
        resolver = ElementResolver()
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(ValueError, match="Invalid element properties: foo"):
            resolver.add_request(image(element_id=data, foo=1))
        assert not dict(resolver.sdata.images)

    def test_add_request_rejects_request_without_an_element_type(self, sdata):
        """Added requests must carry an element type."""
        resolver = ElementResolver(data=sdata, element_type="tables")
        with pytest.raises(ValueError, match="without an element type"):
            resolver.add_request(ElementRequest(element_id="test_rna"))

    def test_add_request_accepts_extras_when_allowed(self, sdata_image):
        """A resolver built with allow_extras reuses the setting for added requests."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type=None, allow_extras=True
        )
        resolver.add_request(image(element_id="hires_image", sampleid="test", foo=1))

        elements, _ = resolver.resolve()

        assert [e.element_id for e in elements] == ["test_hires_image"]
        assert elements[0].kwargs == {"foo": 1}

    def test_resolve_accepts_a_context_override(self, sdata):
        """A context passed to resolve becomes the resolver's active context."""
        resolver = ElementResolver.from_inputs(
            data=sdata, element_type="shapes", shapes="shapes", sampleid="test"
        )
        context = SpatialContext(coordinate_system="global")

        _, resolved_context = resolver.resolve(context=context)

        assert resolver.context is context
        assert resolved_context.coordinate_system == "global"


class TestResolveRequest:
    """Tests for single-request resolution on the resolver."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"column": "total_counts"}, id="base-config"),
            pytest.param({"sampleid": {"test": {"column": "total_counts"}}}, id="sample-base"),
        ],
    )
    def test_resolve_request_matches_a_full_resolve_of_the_same_request(self, sdata, kwargs):
        """A single-request resolve inherits merged config like a full resolve."""
        full = ElementResolver.from_inputs(data=sdata, element_type="tables", **kwargs)
        full.add_request(table(element_id="test_rna", sampleid="test"))
        expected, expected_context = full.resolve()

        resolver = ElementResolver.from_inputs(data=sdata, element_type="tables", **kwargs)
        elements, context = resolver.resolve_request(
            table(element_id="test_rna", sampleid="test")
        )

        assert elements == [e for e in expected if e.element_id == "test_rna"]
        assert context.coordinate_system == expected_context.coordinate_system

    def test_resolve_request_registers_and_resolves_a_direct_element(self):
        """A direct element registers into the resolver's data and resolves."""
        resolver = ElementResolver()
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        elements, context = resolver.resolve_request(image(element_id=data))

        assert [e.element_id for e in elements] == ["input_0_images"]
        assert resolver.sdata["input_0_images"] is data
        assert isinstance(context, SpatialContext)

    @pytest.mark.parametrize(
        ("strict", "expected"),
        [
            (True, "Could not find any"),
            (False, "No elements were resolved for the requested element"),
        ],
        ids=["strict", "not-strict"],
    )
    def test_resolve_request_raises_when_nothing_resolves(self, sdata, strict, expected):
        """A request that matches no element raises whether strict or not."""
        resolver = ElementResolver(data=sdata, element_type="shapes", strict=strict)
        with pytest.raises(ValueError, match=expected):
            resolver.resolve_request(shape(element_id="absent", sampleid="test"))

    def test_resolve_request_excludes_missing_type_defaults(self, sdata_image):
        """Only the added request resolves, not defaults for other active types."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type=["images", "shapes"], sampleid="test"
        )

        elements, _ = resolver.resolve_request(shape(element_id="shapes", sampleid="test"))

        assert [e.element_id for e in elements] == ["test_shapes"]

    def test_resolve_request_resolves_only_the_new_request_when_others_pending(
        self, sdata_image
    ):
        """Other requests stay unresolved by a single-request resolve."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type=None, images="hires_image"
        )

        elements, _ = resolver.resolve_request(shape(element_id="shapes", sampleid="test"))

        assert [e.element_id for e in elements] == ["test_shapes"]
        resolved, _ = resolver.resolve()
        assert {e.element_id for e in resolved} == {"test_hires_image", "test_shapes"}

    @pytest.mark.parametrize(
        "sampleid",
        [
            pytest.param("test", id="sampleid-scalar"),
            pytest.param({"test": {}}, id="sampleid-mapping"),
        ],
    )
    def test_resolve_request_widens_the_resolver_element_types(self, sdata_image, sampleid):
        """A request of a new element type resolves and joins the resolver's types."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type="images", sampleid=sampleid
        )

        elements, _ = resolver.resolve_request(shape(element_id="shapes", sampleid="test"))

        assert [e.element_id for e in elements] == ["test_shapes"]
        resolved, _ = resolver.resolve()
        assert {e.element_id for e in resolved} == {
            "test_hires_image",
            "test_lowres_image",
            "test_shapes",
        }

    def test_resolve_request_carries_the_request_query_when_it_attaches(self, sdata):
        """The request's own query resolves onto the returned element."""
        resolver = ElementResolver(data=sdata, element_type="tables")

        elements, _ = resolver.resolve_request(
            table(element_id="test_rna", sampleid="test", column="total_counts")
        )

        assert elements == [
            TablesElement(
                element_id="test_rna",
                sampleid="test",
                query=Query(column="total_counts"),
            )
        ]

    def test_resolve_request_raises_when_the_request_query_attaches_nowhere(self, sdata):
        """A query on the added request must resolve onto a final element."""
        resolver = ElementResolver(data=sdata, element_type="tables")
        with pytest.raises(
            ValueError, match="query for the added element could not be resolved"
        ):
            resolver.resolve_request(
                table(element_id="test_rna", sampleid="test", column="missing")
            )

    @pytest.mark.parametrize(
        ("strict", "expected"),
        [
            (True, "Could not find any"),
            (False, "No elements were resolved for the requested element"),
        ],
        ids=["strict", "not-strict"],
    )
    def test_failed_resolve_request_rolls_back_the_resolver(
        self, sdata_image, strict, expected
    ):
        """A failed single-request resolve leaves no trace on the resolver."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type="images", images="hires_image", strict=strict
        )
        element_types = list(resolver.element_type)
        request_count = len(resolver.request_set.element)

        with pytest.raises(ValueError, match=expected):
            resolver.resolve_request(shape(element_id="absent", sampleid="test"))

        assert resolver.element_type == element_types
        assert len(resolver.request_set.element) == request_count
        elements, _ = resolver.resolve()
        assert [e.element_id for e in elements] == ["test_hires_image"]


class TestResolverRequestWorkflow:
    """Tests for request-first resolver workflow functions."""

    def test_raises_explicit_error_when_no_elements_selected_for_query(self, sdata):
        """No sample/element selectors gives a no-selection error, not an unresolved-query."""
        with pytest.raises(ValueError, match="No elements were selected"):
            resolve_elements(sdata, element_type=["shapes"], column="phenotype")

    def test_resolve_elements_accepts_prebuilt_direct_request_with_coordinate_system(self):
        """A prebuilt direct request resolves like its raw-element spelling."""
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        _, elements, context = resolve_elements(
            None, images=image(element_id=data), coordinate_system="mycs", strict=False
        )

        assert [element.element_id for element in elements] == ["input_0_images"]
        assert context.coordinate_system == "mycs"

    def test_resolve_elements_accepts_extras_when_allowed(self, sdata_image):
        """allow_extras threads through the functional wrapper to validation."""
        _, elements, _ = resolve_elements(
            sdata_image,
            images="hires_image",
            element_type="images",
            allow_extras=True,
            foo=1,
        )

        assert elements[0].kwargs == {"foo": 1}

    def test_resolve_elements_refuses_a_table_query_when_table_queries_are_off(self, sdata):
        """``allow_table_queries`` off refuses a table query; shapes still read their table."""
        shapes = {"test_shapes": {"column": "total_counts"}}

        _, elements, _ = resolve_elements(
            sdata, "test", shapes=shapes, tables="test_rna", allow_table_queries=False
        )

        queries = {element.element_id: element.query for element in elements}
        assert queries["test_shapes"].join.table_name == "test_rna"
        assert not queries["test_rna"]
        with pytest.raises(TableAnalysisSelectionError, match="selected with a query"):
            resolve_elements(
                sdata,
                "test",
                tables="test_rna",
                column="total_counts",
                allow_table_queries=False,
            )

    def test_resolve_elements_should_return_resolved_tuple(self, sdata_image):
        """Public wrapper should return sdata, elements, and context."""
        out_sdata, elements, context = resolve_elements(
            data=sdata_image, sampleid="test", element_type="images", images="hires_image"
        )

        assert out_sdata is sdata_image
        assert isinstance(context, SpatialContext)
        assert [element.element_id for element in elements] == ["test_hires_image"]

    def test_should_resolve_prebuilt_request_set_to_resolved_tuple(self, sdata_image):
        """Request-set resolution should return resolver tuple output."""
        sdata, request_set, context_request = build_element_requests(
            data=sdata_image,
            sampleid="test",
            images="hires_image",
            shapes="shapes",
            element_type=None,
        )
        out_sdata, elements, context = _elements_from_requests(
            data=sdata_image,
            element_type=None,
            context=context_request,
            request_set=request_set,
        )

        assert out_sdata is sdata
        assert isinstance(context, SpatialContext)
        assert all(isinstance(e, BaseElement) for e in elements)
        assert {e.element_id for e in elements} >= {"test_hires_image", "test_shapes"}

    def test_elements_from_requests_should_not_mutate_request_lists(self, sdata_image):
        """Resolving should not mutate request counts on input request_set."""
        sdata, request_set, context_request = build_element_requests(
            data=sdata_image, sampleid="test", images="hires_image", element_type="images"
        )
        in_sample = len(request_set.sample)
        in_element = len(request_set.element)

        _ = _elements_from_requests(
            data=sdata, element_type="images", context=context_request, request_set=request_set
        )
        _ = _elements_from_requests(
            data=sdata, element_type="images", context=context_request, request_set=request_set
        )

        assert len(request_set.sample) == in_sample
        assert len(request_set.element) == in_element

    def test_elements_from_requests_should_return_same_sdata_object(self, sdata_image):
        """Resolution should return the shared normalized SpatialData object."""
        normalized_sdata, request_set, context_request = build_element_requests(
            data=sdata_image, sampleid="test", images="hires_image", element_type="images"
        )
        out_sdata, _, _ = _elements_from_requests(
            data=normalized_sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )
        assert out_sdata is normalized_sdata
