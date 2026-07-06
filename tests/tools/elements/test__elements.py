"""Tests for base elements in the resolver module."""

import pytest

from sidus.shared.utils._spatial import BBox
from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    ImagesElement,
    LabelsElement,
    SpatialContext,
    element,
    images,
    labels,
    points,
    shapes,
)
from sidus.tools.elements._target_config import TargetConfig

# pylint: disable=protected-access


class TestElementRequestParse:
    """Coverage for non-direct ElementRequest parsing."""

    def test_should_parse_none_without_key_as_empty_request(self):
        """None without key or sample scope creates an empty request."""
        assert ElementRequest.parse(None) == ElementRequest()

    def test_should_parse_none_mapping_value_with_key(self):
        """None mapping entries use their key as name and element id."""
        assert ElementRequest.parse(None, "tables", key="cells") == (
            ElementRequest(
                name="cells", element_id="cells", element_type="tables"
            )
        )

    def test_should_parse_none_mapping_value_under_sample(self):
        """Sample-scoped None entries create sample defaults."""
        assert ElementRequest.parse(
            None, "tables", sampleid="sampleA", key="cells"
        ) == ElementRequest(
            name="cells", element_type="tables", sampleid="sampleA"
        )

    @pytest.mark.parametrize(
        ("value", "expected_id"),
        [("cells", "cells"), (1, "1")],
    )
    def test_should_parse_scalar_selector(self, value, expected_id):
        """Scalar selectors become string element ids."""
        assert ElementRequest.parse(value, "tables") == ElementRequest(
            element_id=expected_id, element_type="tables"
        )

    def test_should_parse_sequence_style_scalar_name(self):
        """List-style scalar entries use the selector as the request name."""
        assert ElementRequest.parse(1, "tables", key=0, as_mapping=False) == (
            ElementRequest(name="1", element_id="1", element_type="tables")
        )

    def test_should_parse_mapping_fields(self):
        """Mapping inputs preserve selector fields and normalize kwargs."""
        out = ElementRequest.parse(
            {
                "name": "alias",
                "element_id": "cells",
                "element_type": "tables",
                "sampleid": "sampleA",
                "column": "phenotype",
                "groups": "response",
            },
            key="fallback",
        )

        assert out == ElementRequest(
            name="alias",
            element_id="cells",
            element_type="tables",
            sampleid="sampleA",
            kwargs={
                "column": {
                    "column_0": {"phenotype": TargetConfig(field="phenotype")}
                },
                "groups": {
                    "groups_0": {"response": TargetConfig(field="response")}
                },
            },
        )

    def test_should_parse_mapping_defaults_from_key(self):
        """Mapping inputs default name and element id to the mapping key."""
        assert ElementRequest.parse({}, "tables", key="cells") == (
            ElementRequest(
                name="cells", element_id="cells", element_type="tables"
            )
        )

    def test_should_parse_existing_request_with_fallbacks(self):
        """Existing requests preserve set fields and receive missing scope."""
        request = ElementRequest(name="cells", element_id="cell_table")

        assert ElementRequest.parse(
            request, "tables", sampleid="sampleA"
        ) == ElementRequest(
            name="cells",
            element_id="cell_table",
            element_type="tables",
            sampleid="sampleA",
        )

    def test_should_preserve_existing_request_type_and_sample(self):
        """Existing request type and sample values override fallbacks."""
        request = ElementRequest(
            element_type="shapes", sampleid="sampleB", direct=True
        )

        assert ElementRequest.parse(
            request, "tables", sampleid="sampleA"
        ) == ElementRequest(
            element_type="shapes", sampleid="sampleB", direct=True
        )

    def test_should_apply_default_element_type_when_missing(self):
        """Default element type applies only when no explicit type exists."""
        assert ElementRequest.parse(
            None, default_element_type=[DataElementType.IMAGES]
        ) == ElementRequest(element_type="images")

        assert ElementRequest.parse(
            {"element_type": "tables"}, default_element_type="images"
        ) == ElementRequest(element_type="tables")

        assert (
            ElementRequest.parse(
                None,
                default_element_type=[
                    DataElementType.IMAGES,
                    DataElementType.TABLES,
                ],
            )
            == ElementRequest()
        )

    def test_should_raise_when_value_is_invalid(self):
        """Invalid values raise TypeError with element type and key context."""
        with pytest.raises(TypeError, match=r"for key 'cells'"):
            ElementRequest.parse(object(), "tables", key="cells")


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
