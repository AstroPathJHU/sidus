"""Tests for ElementHandler resolved-scope behavior."""

import pytest
from spatialdata import SpatialData

from sidus.tools.elements._elements import SpatialContext
from sidus.tools.elements._resolver import (
    _elements_from_requests,
    build_element_requests,
    resolve_elements,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler import ElementHandler
from sidus.utils._spatial import BBox


class TestElementHandler:
    """Tests for local-scope construction and convenience input path."""

    def test_should_construct_handler_from_resolved_local_scope(self, mock_sdata_image):
        """Resolved constructor should preserve scoped typed handlers."""
        sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image,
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

    def test_constructor_should_copy_element_sequence_to_list(self, mock_sdata_image):
        """Constructor should accept a sequence and store a list copy."""
        sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image,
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

    def test_from_inputs_should_remain_explicit_convenience_resolution_path(
        self, mock_sdata_image
    ):
        """from_inputs should resolve and construct equivalent local scope."""
        from_inputs_handler = ElementHandler.from_inputs(
            data=mock_sdata_image,
            sampleid="test",
            element_type="images",
            images="hires_image",
        )
        assert len(from_inputs_handler.elements) == 1
        #
        sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image,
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

    def test_get_global_bounds_should_return_input_bbox(self, mock_sdata_image):
        """Explicit input bbox should be returned without mutating context."""
        handler = ElementHandler.from_inputs(data=mock_sdata_image, sampleid="test")

        out = handler.get_global_bounds(bbox=(1, 2, 3, 4))

        assert out == BBox.from_input((1, 2, 3, 4))
        assert handler.context.bounds is None

    def test_get_global_bounds_should_return_cached_context_bounds(self, mock_sdata_image):
        """Cached context bounds should be preferred before recomputation."""
        handler = ElementHandler.from_inputs(data=mock_sdata_image, sampleid="test")
        handler.context.bounds = (0, 10, 0, 20)

        out = handler.get_global_bounds()

        assert out == BBox.from_input((0, 10, 0, 20))

    def test_set_global_bounds_should_aggregate_spatial_elements(self, mock_sdata_image):
        """Spatial extent should aggregate bbox/bounds across spatial types."""
        handler = ElementHandler.from_inputs(data=mock_sdata_image, sampleid="test")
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

    def test_set_global_bounds_should_ignore_tables(self, mock_sdata_image):
        """Tables should not be considered when aggregating spatial extent."""
        handler = ElementHandler.from_inputs(data=mock_sdata_image, sampleid="test")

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

    def test_add_elements_appends_new_elements_and_invalidates_bounds(self, mock_sdata_image):
        """New element ids extend the handler and clear cached global bounds."""
        handler = ElementHandler.from_inputs(
            data=mock_sdata_image, element_type="images", images="hires_image"
        )
        handler.context.bounds = (0, 10, 0, 10)
        _, new_elements, _ = resolve_elements(
            handler.sdata, element_type="shapes", shapes="shapes", sampleid="test"
        )

        handler.add_elements(new_elements)

        assert handler.element_ids == ["test_hires_image", "test_shapes"]
        assert [e.element_id for e in handler.shapes.elements] == ["test_shapes"]
        assert handler.context.bounds is None

    def test_add_elements_replaces_an_existing_element_by_id(self, mock_sdata_image):
        """An element with a held id replaces the original in both element lists."""
        handler = ElementHandler.from_inputs(
            data=mock_sdata_image, element_type="shapes", shapes="shapes", sampleid="test"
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

    def test_coordinate_system_change_should_reset_and_recompute_extent(
        self, mock_sdata_image
    ):
        """Coordinate-system changes should clear and allow extent recompute."""
        handler = ElementHandler.from_inputs(data=mock_sdata_image, sampleid="test")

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
