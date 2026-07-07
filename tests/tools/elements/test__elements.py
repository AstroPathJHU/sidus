"""Tests for base elements in the resolver module."""

import pytest

from sidus.shared.utils._spatial import BBox
from sidus.tools.elements._elements import (
    BaseElement,
    DataElementType,
    ElementRequest,
    ImagesElement,
    LabelsElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
    element,
    images,
    labels,
    points,
    shapes,
    tables,
)
from sidus.tools.elements._query_config import (
    QueryConfigNormalizer,
)

# pylint: disable=protected-access


class TestDataElementType:
    """Coverage for supported element type normalization helpers."""

    def test_spatial_returns_non_table_element_types(self):
        """Spatial element types should exclude table elements."""
        assert DataElementType.spatial() == (
            DataElementType.IMAGES,
            DataElementType.LABELS,
            DataElementType.SHAPES,
            DataElementType.POINTS,
        )

    @pytest.mark.parametrize(
        ("element_type", "expected"),
        [
            (None, None),
            ("images", [DataElementType.IMAGES]),
            (DataElementType.TABLES, [DataElementType.TABLES]),
            (
                ["labels", DataElementType.SHAPES],
                [DataElementType.LABELS, DataElementType.SHAPES],
            ),
        ],
    )
    def test_normalize_to_list_accepts_supported_inputs(
        self, element_type, expected
    ):
        """Element type filters normalize to enum lists or None."""
        assert DataElementType.normalize_to_list(element_type) == expected

    def test_normalize_to_list_raises_when_input_is_invalid(self):
        """Unsupported element type filters raise TypeError."""
        with pytest.raises(TypeError, match="Invalid element_type"):
            DataElementType.normalize_to_list(("images",))


class TestElementRequestFromInputs:
    """Coverage for explicit ElementRequest construction."""

    def test_should_normalize_string_element_type(self):
        """String element types become DataElementType members."""
        request = ElementRequest.from_inputs(element_type="tables")

        assert request.element_type == DataElementType.TABLES

    def test_should_return_existing_request_unchanged(self):
        """Existing request inputs are returned without reconstruction."""
        request = ElementRequest(element_type="images")

        assert ElementRequest.from_inputs(request=request) is request

    def test_should_reject_nested_sample_mapping(self):
        """Direct request construction does not parse sample mappings."""
        with pytest.raises(TypeError, match="nested sample mappings"):
            ElementRequest.from_inputs(sampleid={"sampleA": {}})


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
        config = QueryConfigNormalizer.from_fields(
            {"column": "phenotype", "groups": "response"}
        )
        assert out == ElementRequest(
            name="alias",
            element_id="cells",
            element_type="tables",
            sampleid="sampleA",
            kwargs=config,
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


class TestElementRequestMerge:
    """Coverage for request merge precedence and validation."""

    def test_should_merge_requests_with_override_precedence(self):
        """Other request selector fields and kwargs override base values."""
        base = ElementRequest(
            name="base",
            element_id="base_image",
            element_type="images",
            kwargs={"scale": 1, "alpha": 0.5},
        )
        override = ElementRequest(
            name="override",
            element_id="override_image",
            kwargs={"scale": 2},
        )

        out = base.merge(override, sampleid="sampleA")

        assert out.name == "override"
        assert out.element_id == "override_image"
        assert out.element_type == DataElementType.IMAGES
        assert out.sampleid == "sampleA"
        assert out.kwargs.base_config == {"scale": 2, "alpha": 0.5}

    def test_should_raise_when_merge_sample_scope_conflicts(self):
        """Merged requests must match the active sample scope."""
        with pytest.raises(ValueError, match="requested sampleid"):
            ElementRequest(sampleid="sampleB").merge(
                None, name="cells", sampleid="sampleA"
            )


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
        assert req.kwargs.base_config["alpha"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("helper", "expected_type"),
        [
            (images, DataElementType.IMAGES),
            (shapes, DataElementType.SHAPES),
            (points, DataElementType.POINTS),
            (labels, DataElementType.LABELS),
            (tables, DataElementType.TABLES),
        ],
    )
    def test_should_build_typed_layer_requests(self, helper, expected_type):
        """Typed helper wrappers should set the expected element type."""
        req = helper(element_id="x")
        assert req.element_type == expected_type


class TestBaseElement:
    """Coverage for resolved element config helper methods."""

    def test_matches_should_normalize_string_element_type(self):
        """Concrete element classes match string element type inputs."""
        assert ImagesElement.matches("images")

    def test_from_inputs_should_dispatch_to_registered_element_class(self):
        """BaseElement.from_inputs creates the registered concrete class."""
        out = BaseElement.from_inputs(
            element_type="images",
            name="image",
            element_id="sample_image",
            channels="DAPI",
        )

        assert out == ImagesElement(
            name="image", element_id="sample_image", channels="DAPI"
        )

    def test_from_request_should_preserve_request_metadata(self):
        """Resolved elements retain request alias and sample scope."""
        request = ElementRequest(name="cells", sampleid="sampleA")

        out = BaseElement.from_request(
            "sampleA_cells", "shapes", request, instance_key="cell_id"
        )

        assert out == ShapesElement(
            name="cells",
            element_id="sampleA_cells",
            sampleid="sampleA",
            instance_key="cell_id",
        )

    def test_config_fields_should_exclude_identity_fields(self):
        """Config fields include typed properties but not identity keys."""
        fields = BaseElement.config_fields("images")

        assert {"channels", "scale", "bbox"}.issubset(fields)
        assert not {"name", "element_id", "sampleid"} & fields

    def test_alias_should_prefer_name_and_fallback_to_element_id(self):
        """Alias uses the logical name when available."""
        assert BaseElement("logical", "sample_shapes").alias == "logical"
        assert BaseElement(None, "sample_shapes").alias == "sample_shapes"

    def test_iter_fields_should_yield_configured_non_empty_fields(self):
        """iter_fields yields non-empty fields by default."""
        element_config = ImagesElement(
            name="image", element_id="sample_image", channels="DAPI"
        )

        assert list(element_config.iter_fields(["channels", "scale"])) == [
            ("channels", "DAPI")
        ]

    def test_iter_fields_should_yield_empty_fields_when_requested(self):
        """iter_fields can yield empty configured fields."""
        element_config = ImagesElement(name="image", element_id="sample_image")

        assert list(
            element_config.iter_fields(["channels", "scale"], return_empty=True)
        ) == [("channels", None), ("scale", None)]


class TestConcreteElements:
    """Coverage for concrete element normalization and validation."""

    def test_spatial_element_should_normalize_bbox_and_bounds(self):
        """Spatial element bbox and bounds inputs become BBox objects."""
        element_config = ShapesElement(
            name="cells",
            element_id="sample_cells",
            bbox=[0, 0, 10, 10],
            bounds=[1, 1, 9, 9],
        )

        assert element_config.bbox == BBox.from_input([0, 0, 10, 10])
        assert element_config.bounds == BBox.from_input([1, 1, 9, 9])

    def test_table_element_should_validate_when_dtype_filter_is_missing(self):
        """Tables without dtype filters accept any AnnData table."""
        assert TablesElement(name="table", element_id="cells").validate_dtype(
            object()
        )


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

    def test_bounds_should_prefer_bbox_when_both_are_set(self):
        """Bbox takes precedence over bounds for shared context extents."""
        context = SpatialContext(bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9])

        assert context.bounds == BBox.from_input([0, 0, 10, 10])

    def test_coordinate_system_update_should_clear_cached_extents(self):
        """Changing coordinate systems invalidates bbox and bounds state."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=[0, 0, 10, 10],
            bounds=[1, 1, 9, 9],
        )

        context.coordinate_system = "aligned"

        assert context.coordinate_system == "aligned"
        assert context.bbox is None
        assert context.bounds is None

    def test_from_resolved_elements_skips_coordinate_system_for_tables_only(
        self,
    ):
        """Table-only selections should not resolve spatial coordinates."""
        context_request = SpatialContext(
            coordinate_system="global", bbox=[0, 0, 10, 10]
        )
        elements = [TablesElement(name="table", element_id="sample_table")]

        context = SpatialContext.from_resolved_elements(
            sdata=_FakeSpatialData(), elements=elements, context=context_request
        )

        assert context.coordinate_system is None
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
