"""tests for tools.elements._resolver."""

import pytest
from spatialdata.transformations import Identity, set_transformation

from sidus.tools.elements._elements import (
    BaseElement,
    ImagesElement,
    SpatialContext,
    TablesElement,
    element_request,
)
from sidus.tools.elements._input_parsers import build_element_requests
from sidus.tools.elements._resolver import (
    ElementResolver,
    _elements_from_requests,
    resolve_elements,
)
from sidus.tools.elements._types import DataElementType

# pylint: disable=no-value-for-parameter


class TestElementResolverDirectElementInput:
    """Representative public direct-input orchestration coverage."""

    def test_direct_image_registers_and_resolves(self, mock_image):
        """A direct image is registered before resolving to its typed element."""
        resolver = ElementResolver.from_inputs(data=mock_image, element_type="images")

        assert resolver.sdata.images["input_0_images"] is mock_image
        elements, _ = resolver.resolve()

        assert elements == [
            ImagesElement(name="0_images", element_id="input_0_images", sampleid="input")
        ]


class TestElementResolverTables:
    """Representative public table-resolution orchestration coverage."""

    def test_table_resolves_selected_column(self, mock_sdata_image):
        """A selected table carries its resolved table filter through the wrapper."""
        elements, _ = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="tables",
            sampleid="test",
            tables="test_rna",
            column="total_counts",
        ).resolve()

        assert elements == [
            TablesElement(element_id="test_rna", sampleid="test", column="total_counts")
        ]

    def test_explicit_missing_table_raises_in_strict_mode(self, mock_sdata_image):
        """The resolver raises when an explicit table selector cannot resolve."""
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image, element_type="tables", tables="nonexistent"
        )

        with pytest.raises(ValueError, match="Could not find any matching elements for"):
            resolver.resolve()

    def test_raises_when_effective_table_query_attaches_nowhere(self, mock_sdata_image):
        """Effective query sources must attach to a final resolved element."""
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="tables",
            sampleid="test",
            tables="test_rna",
            column="missing_column",
        )

        with pytest.raises(ValueError, match=r"column.*missing_column"):
            resolver.resolve()


class TestElementResolverShapes:
    """Representative public spatial-resolution coverage."""

    def test_query_only_shapes_resolve_after_annotation_attachment(self, mock_sdata_image):
        """A direct shape query attaches before resolver validation runs."""
        elements, _ = ElementResolver.from_inputs(
            data=mock_sdata_image, element_type="shapes", shapes="shapes", column="phenotype"
        ).resolve()

        queried_shapes = {element.element_id: element for element in elements}
        assert "test_shapes" in queried_shapes
        assert queried_shapes["test_shapes"].column.fields == ["phenotype"]

    def test_shapes_resolve_requested_ids(self, mock_sdata_image):
        """Requested shape ids resolve to the corresponding typed elements."""
        mock_sdata_image["other_shapes"] = mock_sdata_image["test_shapes"].copy()
        keys_to_request = ["test_shapes", "other_shapes"]
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image, shapes=keys_to_request, element_type="shapes"
        )

        elements, _ = resolver.resolve()

        assert {e.element_id for e in elements} == set(keys_to_request)
        assert all(
            resolver.sdata[element.element_id] is mock_sdata_image[element.element_id]
            for element in elements
        )

    def test_shapes_raise_when_requested_coordinate_system_excludes_one(self, mock_sdata_image):
        """Resolution raises when a requested shape lacks the coordinate system."""
        mock_sdata_image["other_shapes"] = mock_sdata_image["test_shapes"].copy()
        set_transformation(
            mock_sdata_image["other_shapes"], transformation=Identity(), to_coordinate_system="test"
        )
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image,
            shapes=["test_shapes", "other_shapes"],
            element_type="shapes",
            coordinate_system="test",
        )

        with pytest.raises(ValueError, match="Could not find any matching elements for"):
            resolver.resolve()


class TestElementResolverSelectionViews:
    """Representative mixed-type public resolution coverage."""

    def test_untyped_scalar_element_ids_keep_types_separate(self, mock_sdata_image):
        """Explicit scalar selectors for different types all resolve."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=None,
            shapes="test_shapes",
            images="test_hires_image",
        )
        elements, _ = es.resolve()

        assert {(e.element_type, e.element_id) for e in elements} == {
            ("images", "test_hires_image"),
            ("shapes", "test_shapes"),
        }


class TestElementResolverIncrementalRequests:
    """Tests for incremental resolver request APIs."""

    def test_should_resolve_requests_added_after_init(self, mock_sdata_image):
        """Incremental request additions should resolve across element types."""
        resolver = ElementResolver.from_inputs(data=mock_sdata_image, element_type=None)
        resolver.add_request(
            element_request(
                element_type=DataElementType.IMAGES, element_id="hires_image", sampleid="test"
            )
        )
        resolver.add_request(
            element_request(
                element_type=DataElementType.SHAPES, element_id="shapes", sampleid="test"
            )
        )

        out, _ = resolver.resolve()

        assert {
            (e.element_type, e.element_id)
            for e in out
            if e.element_type in (DataElementType.IMAGES, DataElementType.SHAPES)
        } == {
            (DataElementType.IMAGES, "test_hires_image"),
            (DataElementType.SHAPES, "test_shapes"),
        }

    def test_resolve_should_be_idempotent(self, mock_sdata_image):
        """Repeated ``resolve`` calls should not duplicate resolved elements."""
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=DataElementType.IMAGES,
            sampleid="test",
            images="hires_image",
        )

        first, _ = resolver.resolve()
        second, _ = resolver.resolve()

        assert len(first) == len(second) == 1
        assert [e.element_id for e in first] == [e.element_id for e in second]


class TestResolverRequestWorkflow:
    """Tests for request-first resolver workflow functions."""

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
        assert {e.element_id for e in elements} >= {
            "test_hires_image",
            "test_shapes",
        }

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
