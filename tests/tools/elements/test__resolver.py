"""Tests for tools.elements._resolver."""

import dask.array as da
import pytest
from xarray import DataArray

from sidus.logging.exceptions import (
    CoordinateSystemError,
    ElementPropertyError,
    SidusValueError,
    TableAnalysisSelectionError,
)
from sidus.tools._query._query import Query
from sidus.tools.elements._elements import ElementRequest, SpatialContext, TablesElement
from sidus.tools.elements._resolver import ElementResolver, resolve_elements
from sidus.tools.elements.dsl import image, shape, table


class TestElementResolver:
    """``ElementResolver`` construction, added requests, and full resolution."""

    @pytest.mark.parametrize(
        ("kind", "element_id", "column"),
        [("tables", "test_rna", "total_counts"), ("shapes", "test_shapes", "phenotype")],
        ids=["table", "shapes"],
    )
    def test_element_carries_column_query_when_resolved(self, sdata, kind, element_id, column):
        """A global column becomes the query of the table or annotated element it reaches."""
        resolver = ElementResolver.from_inputs(
            sdata, "test", element_type=kind, column=column, **{kind: element_id}
        )

        elements, _ = resolver.resolve()

        assert [(e.element_id, e.query.fields) for e in elements] == [(element_id, (column,))]

    def test_raises_when_effective_table_query_attaches_nowhere(self, sdata):
        """A query that reaches no resolved element fails the full resolve."""
        resolver = ElementResolver.from_inputs(
            sdata, "test", element_type="tables", tables="test_rna", column="missing"
        )

        with pytest.raises(SidusValueError, match="were not resolved"):
            resolver.resolve()

    @pytest.mark.parametrize(
        ("kwargs", "queries"),
        [
            ({"layer_name": "normalized"}, [{"layer_name": "normalized"}] * 2),
            (
                {"tables": {"test_rna": {"layer_name": "normalized"}, "dummy": {}}},
                [{"layer_name": "normalized"}, {}],
            ),
        ],
        ids=["global", "table-mapping"],
    )
    def test_layer_name_is_table_query_when_global_or_mapped(self, sdata, kwargs, queries):
        """A global ``layer_name`` queries every table and a mapped one only its own table."""
        resolver = ElementResolver.from_inputs(
            data=sdata, element_type="tables", strict=False, **kwargs
        )

        elements, _ = resolver.resolve()

        assert [element.element_id for element in elements] == ["test_rna", "dummy"]
        assert [element.query for element in elements] == [Query(**q) for q in queries]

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

    def test_added_requests_resolve_across_types_when_added_after_init(self, sdata_image):
        """Requests added after init resolve across types under the resolver's extras."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type=None, allow_extras=True
        )
        resolver.add_request(image(element_id="hires_image", sampleid="test", foo=1))
        resolver.add_request(shape(element_id="shapes", sampleid="test"))
        direct = table(element_id=sdata_image["test_rna"], sampleid="test", name="new")
        resolver.add_request(direct)

        first, _ = resolver.resolve()
        second, _ = resolver.resolve()

        assert {e.element_id for e in first} == {"test_hires_image", "test_shapes", "test_new"}
        assert [e.element_id for e in second] == [e.element_id for e in first]
        assert [e.kwargs for e in first if e.element_id == "test_hires_image"] == [{"foo": 1}]

    def test_direct_element_registers_only_when_request_is_valid(self):
        """A bad key or missing type raises before registration; a valid request registers."""
        resolver = ElementResolver()
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        with pytest.raises(ValueError, match="Invalid element properties"):
            resolver.add_request(image(element_id=data, foo=1))
        with pytest.raises(ElementPropertyError, match="cannot carry the element"):
            resolver.add_request(image(element_id=data, dtype="rna"))
        with pytest.raises(SidusValueError, match="without an element type"):
            resolver.add_request(ElementRequest(element_id="test_rna"))
        assert not dict(resolver.sdata.images)

        elements, _ = resolver.resolve_request(image(element_id=data))

        assert [e.element_id for e in elements] == ["input_0_images"]
        assert resolver.sdata["input_0_images"] is data

    def test_context_override_becomes_active_when_passed_to_resolve(self, sdata):
        """A context passed to ``resolve`` is kept and its coordinate system is enforced."""
        resolver = ElementResolver.from_inputs(
            data=sdata, element_type="shapes", shapes="shapes", sampleid="test"
        )
        context = SpatialContext(coordinate_system="absent")

        with pytest.raises(CoordinateSystemError, match="All elements must have"):
            resolver.resolve(context=context)

        assert resolver.context is context


class TestResolveRequest:
    """Single-request resolution through ``resolve_request``."""

    @pytest.mark.parametrize(
        ("base", "own"),
        [({"column": "total_counts"}, {}), ({}, {"column": "total_counts"})],
        ids=["resolver-config", "request-config"],
    )
    def test_request_carries_effective_query_when_resolved_alone(self, sdata, base, own):
        """A single-request resolve carries the query set on the resolver or the request."""
        resolver = ElementResolver.from_inputs(data=sdata, element_type="tables", **base)
        request = table(element_id="test_rna", sampleid="test", **own)

        elements, _ = resolver.resolve_request(request)

        query = Query(column="total_counts")
        assert elements == [TablesElement(element_id="test_rna", sampleid="test", query=query)]

    def test_only_new_request_resolves_when_its_type_is_added(self, sdata_image):
        """A single-request resolve returns its own element and widens the resolver's types."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type="images", sampleid="test"
        )

        elements, _ = resolver.resolve_request(shape(element_id="shapes", sampleid="test"))
        resolved, _ = resolver.resolve()

        assert [e.element_id for e in elements] == ["test_shapes"]
        expected = {"test_hires_image", "test_lowres_image", "test_shapes"}
        assert {e.element_id for e in resolved} == expected

    def test_resolve_request_raises_when_the_request_query_attaches_nowhere(self, sdata):
        """A query on the added request must resolve onto a final element."""
        resolver = ElementResolver(data=sdata, element_type="tables")
        request = table(element_id="test_rna", sampleid="test", column="missing")

        with pytest.raises(SidusValueError, match="query for the added element"):
            resolver.resolve_request(request)

    @pytest.mark.parametrize(
        ("strict", "expected"),
        [(True, "Could not find any"), (False, "No elements were resolved")],
        ids=["strict", "not-strict"],
    )
    def test_resolver_rolls_back_when_request_resolves_nothing(
        self, sdata_image, strict, expected
    ):
        """A request matching no element raises and leaves no trace on the resolver."""
        resolver = ElementResolver.from_inputs(
            data=sdata_image, element_type="images", images="hires_image", strict=strict
        )
        element_types = list(resolver.element_type)
        request_count = len(resolver.request_set.element)

        with pytest.raises(SidusValueError, match=expected):
            resolver.resolve_request(shape(element_id="absent", sampleid="test"))

        assert resolver.element_type == element_types
        assert len(resolver.request_set.element) == request_count
        elements, _ = resolver.resolve()
        assert [e.element_id for e in elements] == ["test_hires_image"]


class TestResolverRequestWorkflow:
    """The ``resolve_elements`` entry point."""

    def test_raises_explicit_error_when_no_elements_selected_for_query(self, sdata):
        """No sample/element selectors gives a no-selection error, not an unresolved-query."""
        with pytest.raises(SidusValueError, match="No elements were selected"):
            resolve_elements(sdata, element_type=["shapes"], column="phenotype")

    def test_direct_element_joins_context_system_when_request_is_prebuilt(self):
        """A prebuilt direct request registers in the requested coordinate system."""
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        _, elements, context = resolve_elements(
            None, images=image(element_id=data), coordinate_system="mycs", strict=False
        )

        assert [element.element_id for element in elements] == ["input_0_images"]
        assert context.coordinate_system == "mycs"

    def test_resolve_elements_refuses_a_table_query_when_table_queries_are_off(self, sdata):
        """``allow_table_queries`` reaches resolution and refuses a table query."""
        with pytest.raises(TableAnalysisSelectionError, match="selected with a query"):
            resolve_elements(
                sdata, "test", tables="rna", column="total_counts", allow_table_queries=False
            )

    def test_returns_input_sdata_and_elements_when_resolved(self, sdata_image):
        """Returns the input ``sdata`` with the resolved elements and their context."""
        out_sdata, elements, context = resolve_elements(
            sdata_image, element_type="images", images="hires_image", allow_extras=True, foo=1
        )

        assert out_sdata is sdata_image
        assert [e.element_id for e in elements] == ["test_hires_image"]
        assert elements[0].kwargs == {"foo": 1}
        assert context.coordinate_system == "global"
