"""Tests for base elements in the resolver module."""

import pytest
from spatialdata import SpatialData
from spatialdata.transformations import get_transformation

from sidus.logging.exceptions import DirectElementAssignmentError, ElementInputTypeError
from sidus.testing import ImageConfig, create_image
from sidus.tools._query._query import QueryNormalizer
from sidus.tools.elements._elements import (
    BaseElement,
    DirectElementRequest,
    ElementRequest,
    ImagesElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.elements.dsl import (
    element_request,
    label,
    point,
    shape,
    table,
)
from sidus.tools.elements.dsl import (
    image as image_element,
)
from sidus.utils._spatial import BBox


class TestElementRequestParser:
    """Coverage for non-direct ElementRequest parsing."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"name": "cells"}, ("tables", "cells", None, "cells")),
            ({"sampleid": "sampleA", "name": "cells"}, ("tables", None, "sampleA", "cells")),
            ({"element_id": "cells"}, ("tables", "cells", None, None)),
            ({"element_id": 1, "name": 0, "use_keys": False}, ("tables", "1", None, "1")),
        ],
        ids=["name-only", "name-and-sampleid", "element-id-only", "numeric-without-keys"],
    )
    def test_request_keys_selector_when_given_scalar_fields(self, kwargs, expected):
        """Scalar selectors normalize to one key; a name alone also fills the element id."""
        assert ElementRequest(element_type="tables", **kwargs).resolution_key == expected

    def test_mapping_fields_win_when_element_id_is_a_mapping(self):
        """Mapping keys override the outer arguments, and query keys land in kwargs."""
        out = ElementRequest(
            element_id={
                "name": "alias",
                "element_id": "cells",
                "element_type": "tables",
                "sampleid": "sampleA",
                "column": "phenotype",
                "where": "response",
            },
            name="fallback",
        )
        config = QueryNormalizer(column="phenotype", where="response")
        assert out == ElementRequest(
            name="alias",
            element_id="cells",
            element_type="tables",
            sampleid="sampleA",
            kwargs=config,
        )

    def test_existing_request_keeps_fields_when_passed_as_element_id(self):
        """An existing request keeps its set fields and receives missing type and sampleid."""
        request = ElementRequest(name="cells", element_id="cell_table")

        assert ElementRequest(
            element_type="tables", element_id=request, sampleid="sampleA"
        ) == ElementRequest(
            name="cells", element_id="cell_table", element_type="tables", sampleid="sampleA"
        )

    def test_request_round_trips_when_serialized(self):
        """Extra keywords merge into the config; a dumped request validates back to itself."""
        request = ElementRequest(
            element_type="shapes",
            element_id="cells",
            sampleid="sampleA",
            where={"region": "CD8"},
            scale=0.5,
            kwargs={"column": "phenotype", "coordinate_system": "cells"},
        )

        assert request.kwargs.base_config == {"coordinate_system": "cells", "scale": 0.5}
        assert ElementRequest.model_validate(request.model_dump()) == request

    def test_request_raises_when_element_id_is_unsupported(self):
        """An element id that is not a key, mapping, request, or element is rejected."""
        with pytest.raises(ElementInputTypeError, match="Invalid input type for 'element'"):
            ElementRequest(element_type="tables", element_id=object(), name="cells")


class TestElementRequestDirectInput:
    """Coverage for direct ElementRequest parsing."""

    @pytest.mark.parametrize(
        ("fixture_name", "sampleid", "name", "expected"),
        [
            ("image", "sampleA", "0", "sampleA_0"),
            ("image", None, "0_images", "input_0_images"),
            ("image", 7, 1, "7_1_images"),
            ("image", None, None, "input_0_images"),
            ("adata", None, None, "input_0_table"),
        ],
        ids=["str-name-kept", "default-sampleid", "int-name-typed", "no-name", "table-suffix"],
    )
    def test_element_id_joins_sampleid_and_name_when_generated(
        self, request, fixture_name, sampleid, name, expected
    ):
        """A string name is kept whole; an int or missing name gains the type suffix."""
        element = request.getfixturevalue(fixture_name)

        out = DirectElementRequest(element=element, sampleid=sampleid, name=name)

        assert out.element_id == expected

    def test_register_stores_element_and_raises_when_key_holds_another(self, image):
        """Registers once; rejects a conflicting type or a different object at the key."""
        sdata = SpatialData()
        request = DirectElementRequest(element=image, sampleid="sampleA")

        request.register(sdata)
        request.register(sdata)

        assert sdata[request.element_id] is image
        with pytest.raises(DirectElementAssignmentError, match="already exists"):
            DirectElementRequest(element=image.copy(), sampleid="sampleA").register(sdata)
        with pytest.raises(TypeError, match="does not match the provided element type"):
            DirectElementRequest(element_type="labels", element=image)

    @pytest.mark.parametrize(
        ("own", "expected"), [("own_cs", "own_cs"), (None, "context_cs")], ids=["own", "fill"]
    )
    def test_register_stamps_own_system_when_set_and_fallback_otherwise(self, own, expected):
        """The request's own coordinate system wins over the register fallback."""
        sdata = SpatialData()
        image = create_image(ImageConfig(transform=None))
        out = DirectElementRequest(element=image, coordinate_system=own)

        out.register(sdata, coordinate_system="context_cs")

        assert set(get_transformation(sdata[out.element_id], get_all=True)) == {expected}

    def test_context_fills_fields_when_request_leaves_them_unset(self, image):
        """``with_context`` keeps own fields, fills unset ones, and merges kwargs."""
        named = DirectElementRequest(
            element=image,
            sampleid="own_sample",
            name="own_name",
            coordinate_system="own_cs",
            kwargs={"scale": 0},
        )
        kept = named.with_context(sampleid="ctx", name=2, coordinate_system="ctx_cs")
        filled = DirectElementRequest(element=image).with_context(
            sampleid="ctx", name=2, coordinate_system="ctx_cs", scale=1
        )

        assert kept.resolution_key == named.resolution_key
        assert kept.coordinate_system == "own_cs"
        assert filled.element_id == "ctx_2_images"
        assert filled.coordinate_system == "ctx_cs"
        assert filled.kwargs == {"scale": 1}


class TestLayerHelpers:
    """Coverage for helper constructors returning ElementRequest objects."""

    def test_element_request_keeps_options_in_config_when_not_direct(self):
        """A key-based request carries its selector and keeps options in its config."""
        req = element_request(
            "images", "x", sampleid="pt15", name="main", coordinate_system="cs", scale=0.5
        )

        assert req.resolution_key == ("images", "x", "pt15", "main")
        assert req.kwargs.base_config == {"coordinate_system": "cs", "scale": 0.5}

    @pytest.mark.parametrize(
        ("helper", "expected"),
        [
            (image_element, DataElementType.IMAGES),
            (shape, DataElementType.SHAPES),
            (point, DataElementType.POINTS),
            (label, DataElementType.LABELS),
            (table, DataElementType.TABLES),
        ],
        ids=["image", "shape", "point", "label", "table"],
    )
    def test_typed_helper_sets_its_type_when_called(self, helper, expected):
        """Each typed helper fixes its own element type."""
        assert helper(element_id="x").element_type == expected

    def test_helper_returns_direct_request_when_given_element(self, image):
        """A direct element object yields a direct request carrying its selector fields."""
        request = image_element(element_id=image, sampleid="sampleA", name="main")

        assert isinstance(request, DirectElementRequest)
        assert request.resolution_key == ("images", "sampleA_main", "sampleA", "main")


class TestBaseElement:
    """Coverage for resolved element config helper methods."""

    def test_from_inputs_builds_registered_class_when_type_given(self):
        """``from_inputs`` creates the concrete class registered for the element type."""
        out = BaseElement.from_inputs(
            element_type="images", name="image", element_id="sample_image", channels="DAPI"
        )

        assert out == ImagesElement(name="image", element_id="sample_image", channels="DAPI")

    def test_alias_is_name_when_set_and_element_id_otherwise(self):
        """The alias is the logical name, falling back to the element id."""
        assert BaseElement(name="logical", element_id="sample_shapes").alias == "logical"
        assert BaseElement(name=None, element_id="sample_shapes").alias == "sample_shapes"

    def test_representation_renders_when_context_attributes_are_missing(self):
        """An element lacking spatial context attributes renders, query section included."""
        out = str(TablesElement(element_id="sample_table"))

        assert out.startswith("TablesElement:")
        assert "Query" in out

    def test_spatial_element_parses_extents_when_given_sequences(self):
        """Spatial element bbox and bounds inputs become BBox objects."""
        element_config = ShapesElement(
            name="cells", element_id="sample_cells", bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9]
        )

        assert element_config.bbox == BBox.from_input([0, 0, 10, 10])
        assert element_config.bounds == BBox.from_input([1, 1, 9, 9])


class TestSpatialContext:
    """Tests for `SpatialContext` normalization and validation."""

    @pytest.mark.parametrize(
        ("update", "expected"), [("aligned", "aligned"), (False, None)], ids=["str", "false"]
    )
    def test_context_clears_extents_when_coordinate_system_changes(self, update, expected):
        """Extents normalize with bounds preferring bbox, and clear when the system changes."""
        context = SpatialContext(
            coordinate_system="test", bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9]
        )
        assert context.coordinate_system == "test"
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
        assert context.bounds == BBox.from_input([0, 0, 10, 10])

        context.coordinate_system = update
        assert context.coordinate_system == expected
        assert context.bbox is None
        assert context.bounds is None

    def test_from_resolved_elements_skips_system_when_passed_false(self, sdata_image):
        """``coordinate_system=False`` skips resolution even for spatial elements."""
        elements = [
            ImagesElement.from_inputs(name="y", element_id="test_hires_image"),
            ShapesElement.from_inputs(name="y", element_id="test_shapes"),
        ]
        context = SpatialContext.from_resolved_elements(
            sdata=sdata_image, elements=elements, coordinate_system=False
        )
        assert context.coordinate_system is None

    def test_from_resolved_elements_skips_system_when_only_tables_selected(self, sdata):
        """A tables-only selection resolves no coordinate system but keeps context extents."""
        context_request = SpatialContext(
            coordinate_system="global", bbox=[0, 0, 10, 10], bounds=[1, 1, 9, 9]
        )
        elements = [TablesElement(name="table", element_id="test_rna")]
        context = SpatialContext.from_resolved_elements(
            sdata=sdata, elements=elements, context=context_request
        )

        assert context.coordinate_system is None
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
        assert context.bounds == BBox.from_input([0, 0, 10, 10])
