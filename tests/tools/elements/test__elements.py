"""Tests for base elements in the resolver module."""

import pytest

from sidus.shared.utils._spatial import BBox
from sidus.tools.elements._elements import (
    DataElementType,
    ImagesElement,
    LabelsElement,
    SpatialContext,
    element,
    images,
    labels,
    points,
    shapes,
)

# pylint: disable=protected-access


class TestLayerHelpers:
    """Coverage for helper constructors returning ElementRequest objects."""

    def test_should_build_generic_layer_request_with_kwargs(self):
        """Layer helper should preserve selector fields and kwargs."""
        req = element(
            element_type=DataElementType.IMAGES,
            element_id="sampleid_test_hires_image",
            sampleid="pt15",
            name="main",
            alpha=0.5,
        )
        assert req.element_type == DataElementType.IMAGES
        assert req.element_id == "sampleid_test_hires_image"
        assert req.sampleid == "pt15"
        assert req.name == "main"
        assert req.kwargs["alpha"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("helper", "expected_type"),
        [
            (images, DataElementType.IMAGES),
            (shapes, DataElementType.SHAPES),
            (points, DataElementType.POINTS),
            (labels, DataElementType.LABELS),
        ],
    )
    def test_should_build_typed_layer_requests(self, helper, expected_type):
        """Typed helper wrappers should set the expected element type."""
        req = helper(element_id="x")
        assert req.element_type == expected_type


class _FakeSpatialData:
    """Small object exposing SpatialData-like element collections."""

    def __init__(self):
        self.images = {}
        self.labels = {}
        self.shapes = {}
        self.points = {}
        self.tables = {}

    def __getitem__(self, key):
        """Return a fake element by key from any element collection."""
        for element_type in ("images", "labels", "shapes", "points", "tables"):
            elements = getattr(self, element_type)
            if key in elements:
                return elements[key]
        raise KeyError(key)


class TestSpatialContext:
    """Tests for `SpatialContext` normalization and validation."""

    def test_create_spatial_context(self):
        """Spatial context is created and bbox is normalized."""
        context = SpatialContext(coordinate_system="test", bbox=[0, 0, 10, 10])
        assert context.coordinate_system == "test"
        assert context.bbox == BBox.from_input([0, 0, 10, 10])

    def test_create_spatial_context_without_coordinate_system(self):
        """Spatial context is created and bbox is normalized."""
        sdata = _FakeSpatialData()
        #
        sdata.images = {"z_image": object()}
        sdata.labels = {"z_labels": object()}
        #
        elements = [
            ImagesElement.from_inputs(name="y", element_id="z_image"),
            LabelsElement.from_inputs(name="y", element_id="z_labels"),
        ]
        context = SpatialContext.from_resolved_elements(
            sdata=sdata, elements=elements, coordinate_system=False
        )
        assert context.coordinate_system is None
