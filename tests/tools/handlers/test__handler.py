"""Tests for ElementHandler resolved-scope behavior."""

import pytest
from spatialdata import SpatialData

from sidus.shared.utils.sdata_utils import BBox
from sidus.tools.elements._elements import DataElementType, SpatialContext
from sidus.tools.elements._resolver import (
    build_element_requests,
    resolve_element_requests,
)
from sidus.tools.handlers._handler import ElementHandler
from tests._helpers_tests import _dummy_sdata


class TestElementHandler:
    """Tests for local-scope construction and convenience input path."""

    def test_should_construct_handler_from_resolved_local_scope(
        self, image_cyx
    ):
        """Resolved constructor should preserve scoped typed handlers."""
        sdata = _dummy_sdata(image_cyx)
        sdata, request_set, context_request = build_element_requests(
            data=sdata,
            sampleid="test",
            images="hires_image",
            shapes="shapes",
            element_type=None,
        )
        sdata, elements, context = resolve_element_requests(
            data=sdata,
            request_set=request_set,
            context=context_request,
            element_type=None,
        )

        handler = ElementHandler(sdata, elements, context)
        assert len(handler.elements) == 3

        assert all(
            e.element_type == DataElementType.IMAGES for e in handler.images
        )
        assert all(
            e.element_type == DataElementType.SHAPES for e in handler.shapes
        )

    def test_constructor_should_copy_element_sequence_to_list(self, image_cyx):
        """Constructor should accept a sequence and store a list copy."""
        sdata = _dummy_sdata(image_cyx)
        sdata, request_set, context_request = build_element_requests(
            data=sdata,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )
        sdata, elements, context = resolve_element_requests(
            data=sdata,
            request_set=request_set,
            context=context_request,
            element_type="images",
        )

        handler = ElementHandler(sdata, tuple(elements), context)
        assert len(handler.elements) == 1
        assert isinstance(handler.elements, list)
        assert [e.element_id for e in handler.elements] == [
            e.element_id for e in elements
        ]

    def test_from_inputs_should_remain_explicit_convenience_resolution_path(
        self, image_cyx
    ):
        """from_inputs should resolve and construct equivalent local scope."""
        sdata = _dummy_sdata(image_cyx)
        from_inputs_handler = ElementHandler.from_inputs(
            data=sdata,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )
        assert len(from_inputs_handler.elements) == 1
        #
        sdata, request_set, context_request = build_element_requests(
            data=sdata,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )
        sdata, elements, context = resolve_element_requests(
            data=sdata,
            request_set=request_set,
            context=context_request,
            element_type="images",
        )
        manual_handler = ElementHandler(sdata, elements, context)
        #
        assert from_inputs_handler.element_ids == manual_handler.element_ids
        assert from_inputs_handler.samples == manual_handler.samples
        assert (
            from_inputs_handler.coordinate_system
            == manual_handler.coordinate_system
        )

    def test_should_allow_empty_local_scope(self):
        """Empty local scope should be allowed for optional element groups."""
        handler = ElementHandler(SpatialData(), [], SpatialContext())
        assert not handler.elements

    def test_get_global_bounds_should_return_input_bbox(self, image_cyx):
        """Explicit input bbox should be returned without mutating context."""
        sdata = _dummy_sdata(image_cyx)
        handler = ElementHandler.from_inputs(data=sdata, sampleid="test")

        out = handler.get_global_bounds(bbox=(1, 2, 3, 4))

        assert out == BBox.from_input((1, 2, 3, 4))
        assert handler.context.bounds is None

    def test_get_global_bounds_should_return_cached_context_bounds(
        self, image_cyx
    ):
        """Cached context bounds should be preferred before recomputation."""
        sdata = _dummy_sdata(image_cyx)
        handler = ElementHandler.from_inputs(data=sdata, sampleid="test")
        handler.context.bounds = (0, 10, 0, 20)

        out = handler.get_global_bounds()

        assert out == BBox.from_input((0, 10, 0, 20))

    def test_set_global_bounds_should_aggregate_spatial_elements(
        self, image_cyx
    ):
        """Spatial extent should aggregate bbox/bounds across spatial types."""
        sdata = _dummy_sdata(image_cyx)
        handler = ElementHandler.from_inputs(data=sdata, sampleid="test")

        for element in handler.elements:
            if element.element_type == DataElementType.TABLES:
                continue
            element.bbox = BBox.from_input((0, 10, 0, 10))
            element.bounds = None

        shape_element = next(
            e
            for e in handler.elements
            if e.element_type == DataElementType.SHAPES
        )
        shape_element.bbox = BBox.from_input((-5, 20, 3, 30))

        handler.set_global_bounds()

        assert handler.context.bounds == BBox.from_input((-5, 20, 0, 30))

    def test_set_global_bounds_should_ignore_tables(self, image_cyx):
        """Tables should not be considered when aggregating spatial extent."""
        sdata = _dummy_sdata(image_cyx)
        handler = ElementHandler.from_inputs(data=sdata, sampleid="test")

        spatial = [
            e
            for e in handler.elements
            if e.element_type != DataElementType.TABLES
        ]
        assert spatial
        for element in spatial:
            element.bbox = BBox.from_input((0, 5, 0, 5))
            element.bounds = None

        handler.set_global_bounds()

        assert handler.context.bounds == BBox.from_input((0, 5, 0, 5))

    def test_set_global_bounds_should_raise_without_spatial_elements(self):
        """Table-only or empty element selections should raise clear errors."""
        handler = ElementHandler(SpatialData(), [], SpatialContext())

        with pytest.raises(
            ValueError, match=r"No elements found for provided inputs.*"
        ):
            handler.set_global_bounds()

    def test_coordinate_system_change_should_reset_and_recompute_extent(
        self, image_cyx
    ):
        """Coordinate-system changes should clear and allow extent recompute."""
        sdata = _dummy_sdata(image_cyx)
        handler = ElementHandler.from_inputs(data=sdata, sampleid="test")

        spatial = [
            e
            for e in handler.elements
            if e.element_type != DataElementType.TABLES
        ]
        for element in spatial:
            element.bbox = BBox.from_input((0, 10, 0, 10))
            element.bounds = None

        shape_element = next(
            e for e in spatial if e.element_type == DataElementType.SHAPES
        )
        shape_element.bbox = BBox.from_input((0, 20, 0, 20))

        handler.set_global_bounds()
        assert handler.context.bounds == BBox.from_input((0, 20, 0, 20))

        new_coordinate_system = (
            "scale0" if handler.coordinate_system != "scale0" else "global"
        )
        handler.coordinate_system = new_coordinate_system

        assert handler.context.bounds is None
        assert all(element.bbox is None for element in spatial)

        for element in spatial:
            element.bbox = BBox.from_input((1, 6, 2, 7))
            element.bounds = None
        shape_element.bbox = BBox.from_input((-2, 8, -3, 9))

        out = handler.get_global_bounds()
        assert out == BBox.from_input((-2, 8, -3, 9))
