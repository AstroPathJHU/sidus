"""tests for tools.elements._resolver."""

import dask.array as da
import pytest
from spatialdata.transformations import Identity, set_transformation
from xarray import DataArray

from sidus.tools.elements._elements import (
    BaseElement,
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
from sidus.tools.query._query import Query


class TestElementResolver:
    """Representative public table-resolution orchestration coverage."""

    def test_table_resolves_selected_column(self, mock_sdata):
        """A selected table carries its resolved table filter through the wrapper."""
        elements, _ = ElementResolver.from_inputs(
            data=mock_sdata,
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

    def test_raises_when_effective_table_query_attaches_nowhere(self, mock_sdata):
        """Effective query sources must attach to a final resolved element."""
        resolver = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="tables",
            sampleid="test",
            tables="test_rna",
            column="missing",
        )

        with pytest.raises(ValueError, match=r"column.*missing"):
            resolver.resolve()

    @pytest.mark.parametrize(
        ("element_type", "key", "column"),
        [
            ("shapes", "test_shapes", "phenotype"),
            ("points", "test_points", "genes"),
        ],
        ids=["shapes", "points"],
    )
    def test_resolve_requested_ids(self, mock_sdata_image, element_type, key, column):
        """Requested element ids resolve to the corresponding typed elements."""
        other_key = f"other_{element_type}"
        mock_sdata_image[other_key] = mock_sdata_image[key].copy()
        keys_to_request = [key, other_key]
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=element_type,
            column=column,
            **{element_type: keys_to_request},
        )

        elements, _ = resolver.resolve()

        assert {e.element_id for e in elements} == set(keys_to_request)
        assert all(
            resolver.sdata[element.element_id] is mock_sdata_image[element.element_id]
            for element in elements
        )
        assert all(e.query.fields == (column,) for e in elements)

    def test_shapes_raise_when_requested_coordinate_system_excludes_one(
        self, mock_sdata_image
    ):
        """Resolution raises when a requested shape lacks the coordinate system."""
        mock_sdata_image["other_shapes"] = mock_sdata_image["test_shapes"].copy()
        set_transformation(
            mock_sdata_image["other_shapes"],
            transformation=Identity(),
            to_coordinate_system="test",
        )
        shapes = ["test_shapes", "other_shapes"]
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image,
            shapes=shapes,
            element_type="shapes",
            coordinate_system="test",
        )
        with pytest.raises(ValueError, match="Could not find any matching elements for"):
            resolver.resolve()

    def test_untyped_scalar_element_ids_keep_types_separate(self, mock_sdata_image):
        """Explicit scalar selectors for different types all resolve."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=None,
            shapes="test_shapes",
            images="test_hires_image",
        )
        elements, _ = es.resolve()

        expected = {("images", "test_hires_image"), ("shapes", "test_shapes")}
        assert {(e.element_type, e.element_id) for e in elements} == expected

    def test_should_resolve_requests_added_after_init(self, mock_sdata_image):
        """Incremental request additions should resolve across element types."""
        resolver = ElementResolver.from_inputs(data=mock_sdata_image, element_type=None)
        resolver.add_request(image(element_id="hires_image", sampleid="test"))
        resolver.add_request(shape(element_id="shapes", sampleid="test"))
        # test with a direct input
        resolver.add_request(
            table(
                element_id=mock_sdata_image["test_rna"],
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

    def test_add_request_rejects_unsupported_properties(self, mock_sdata_image):
        """add_request validates built request configs with the resolver setting."""
        resolver = ElementResolver.from_inputs(data=mock_sdata_image, element_type=None)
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

    def test_add_request_accepts_extras_when_allowed(self, mock_sdata_image):
        """A resolver built with allow_extras reuses the setting for added requests."""
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image, element_type=None, allow_extras=True
        )
        resolver.add_request(image(element_id="hires_image", sampleid="test", foo=1))

        elements, _ = resolver.resolve()

        assert [e.element_id for e in elements] == ["test_hires_image"]
        assert elements[0].kwargs == {"foo": 1}


class TestResolverRequestWorkflow:
    """Tests for request-first resolver workflow functions."""

    def test_raises_explicit_error_when_no_elements_selected_for_query(self, mock_sdata):
        """No sample/element selectors gives a no-selection error, not an unresolved-query."""
        with pytest.raises(ValueError, match="No elements were selected"):
            resolve_elements(mock_sdata, element_type=["shapes"], column="phenotype")

    def test_resolve_elements_accepts_prebuilt_direct_request_with_coordinate_system(self):
        """A prebuilt direct request resolves like its raw-element spelling."""
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        _, elements, context = resolve_elements(
            None, images=image(element_id=data), coordinate_system="mycs", strict=False
        )

        assert [element.element_id for element in elements] == ["input_0_images"]
        assert context.coordinate_system == "mycs"

    def test_resolve_elements_accepts_extras_when_allowed(self, mock_sdata_image):
        """allow_extras threads through the functional wrapper to validation."""
        _, elements, _ = resolve_elements(
            mock_sdata_image,
            images="hires_image",
            element_type="images",
            allow_extras=True,
            foo=1,
        )

        assert elements[0].kwargs == {"foo": 1}

    def test_resolve_elements_should_return_resolved_tuple(self, mock_sdata_image):
        """Public wrapper should return sdata, elements, and context."""
        out_sdata, elements, context = resolve_elements(
            data=mock_sdata_image, sampleid="test", element_type="images", images="hires_image"
        )

        assert out_sdata is mock_sdata_image
        assert isinstance(context, SpatialContext)
        assert [element.element_id for element in elements] == ["test_hires_image"]

    def test_should_resolve_prebuilt_request_set_to_resolved_tuple(self, mock_sdata_image):
        """Request-set resolution should return resolver tuple output."""
        sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image,
            sampleid="test",
            images="hires_image",
            shapes="shapes",
            element_type=None,
        )
        out_sdata, elements, context = _elements_from_requests(
            data=mock_sdata_image,
            element_type=None,
            context=context_request,
            request_set=request_set,
        )

        assert out_sdata is sdata
        assert isinstance(context, SpatialContext)
        assert all(isinstance(e, BaseElement) for e in elements)
        assert {e.element_id for e in elements} >= {"test_hires_image", "test_shapes"}

    def test_elements_from_requests_should_not_mutate_request_lists(self, mock_sdata_image):
        """Resolving should not mutate request counts on input request_set."""
        sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image, sampleid="test", images="hires_image", element_type="images"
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

    def test_elements_from_requests_should_return_same_sdata_object(self, mock_sdata_image):
        """Resolution should return the shared normalized SpatialData object."""
        normalized_sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image, sampleid="test", images="hires_image", element_type="images"
        )
        out_sdata, _, _ = _elements_from_requests(
            data=normalized_sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )
        assert out_sdata is normalized_sdata
