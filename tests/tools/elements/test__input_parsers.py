"""tests for tools.elements._input_parsers."""

import copy

import pytest
from spatialdata import SpatialData
from spatialdata.transformations import get_transformation

from sidus.logging.exceptions import ElementPropertyError, SidusTypeError
from sidus.tools._query._query import Query
from sidus.tools.elements import dsl
from sidus.tools.elements._elements import ElementRequest, SpatialContext
from sidus.tools.elements._input_parsers import (
    ElementRequestNormalizer,
    _InputParser,
    build_element_requests,
    validate_element_properties,
)
from sidus.tools.elements._types import DataElementType
from sidus.utils._spatial import BBox


class TestValidateElementProperties:
    """Config keys must be owned element properties, query keys, or allowed extras."""

    @pytest.mark.parametrize(
        ("config", "element_type", "allow_extras"),
        [
            ({"scale": 1, "column": "phenotype"}, None, False),
            ({"foo": 1, "bar": 2}, None, True),
            ({"scale": 1, "foo": 1}, None, ["foo"]),
            ({"scale": 1, "dtype": "rna"}, None, False),
            ({"scale": 1, "bbox": (0, 1, 0, 1)}, "labels", False),
            ({"scale": 1}, "Labels", False),
        ],
        ids=[
            "supported-keys",
            "true-skips-check",
            "collection-allows-names",
            "untyped-takes-any-property",
            "typed-owns-its-properties",
            "type-is-case-insensitive",
        ],
    )
    def test_passes_when_keys_are_owned_or_allowed(self, config, element_type, allow_extras):
        """Owned properties, any property without a type, and allowed extras validate."""
        validate_element_properties(config, element_type, allow_extras=allow_extras)

    @pytest.mark.parametrize(
        "allow_extras", [False, True, ["scale"]], ids=["default", "true", "named-extra"]
    )
    def test_raises_when_typed_request_carries_unowned_property(self, allow_extras):
        """A property the request's element type does not own raises, whatever is allowed."""
        config = ElementRequest(element_type="shapes", scale=1)
        with pytest.raises(ElementPropertyError, match="cannot carry the element"):
            validate_element_properties(config, allow_extras=allow_extras)

    @pytest.mark.parametrize("allow_extras", [False, ["bar"]], ids=["default", "other-extras"])
    def test_raises_with_element_type_when_key_is_unknown(self, allow_extras):
        """An unknown request key raises naming its element type, whatever else is allowed."""
        config = ElementRequest(element_type="shapes", foo=1)
        with pytest.raises(ValueError, match="foo for element type 'shapes'"):
            validate_element_properties(config, allow_extras=allow_extras)


class TestElementInputParser:
    """Input data becomes a container plus element selectors keyed by element type."""

    def test_container_passes_through_when_given_and_is_created_when_none(self):
        """A SpatialData passes through, ``None`` becomes a new one, and ids are kept."""
        sdata = SpatialData()

        out, element_ids = _InputParser.parse_input_data(sdata, labels="lbl")

        assert out is sdata
        assert element_ids[DataElementType.LABELS] == "lbl"
        assert isinstance(_InputParser.parse_input_data(None)[0], SpatialData)

    def test_direct_element_fills_its_slot_when_passed_as_data(self, image):
        """A direct element yields a new container and lands in its type's selector."""
        out, element_ids = _InputParser.parse_input_data(image)

        assert isinstance(out, SpatialData)
        assert element_ids[DataElementType.IMAGES] is image

    def test_direct_element_is_appended_when_a_selector_exists(self, image, image_multiscale):
        """Direct data is appended to an existing selector, a DataTree included."""
        _, element_ids = _InputParser.parse_input_data(image, images=image_multiscale)

        existing, appended = element_ids[DataElementType.IMAGES]
        assert existing is image_multiscale
        assert appended is image

    def test_raises_when_direct_element_meets_mapping_selector(self, image, image_multiscale):
        """A mapping selector for the same element type conflicts with direct data."""
        with pytest.raises(ValueError, match="explicit mapping already exists"):
            _InputParser.parse_input_data(image, images={"existing": image_multiscale})

    def test_raises_when_data_type_is_unsupported(self):
        """Data that is neither a container nor a spatial element is rejected."""
        with pytest.raises(SidusTypeError, match="SpatialData, AnnData, DataArray"):
            _InputParser.parse_input_data(object())


class TestElementRequestNormalizer:
    """Sample and element inputs normalize into requests, registering direct elements."""

    @pytest.mark.parametrize(
        ("value", "etype", "pairs"),
        [
            (None, None, [(None, None)]),
            ([1, 2], "tables", [("1", "1"), ("2", "2")]),
            ({"cells": "cell_table"}, "tables", [("cells", "cell_table")]),
        ],
        ids=["none", "sequence", "mapping"],
    )
    def test_one_request_per_entry_when_value_shape_varies(self, value, etype, pairs):
        """A scalar gives one request, a sequence one per index, a mapping one per key."""
        expected = [ElementRequest(name=n, element_id=e, element_type=etype) for n, e in pairs]

        assert ElementRequestNormalizer().normalize(value, etype) == expected

    def test_normalize_registers_direct_elements_when_raw_or_prebuilt(self, image):
        """Raw and prebuilt direct elements register by sample and index in the context cs."""
        nrm = ElementRequestNormalizer(context=SpatialContext(coordinate_system="mycs"))

        out = nrm.normalize([image, dsl.image(element_id=image.copy())], "images", "sampleA")

        assert [r.element_id for r in out] == ["sampleA_0_images", "sampleA_1_images"]
        assert all(r.direct for r in out)
        assert set(nrm.sdata.images) == {"sampleA_0_images", "sampleA_1_images"}
        for r in out:
            assert "mycs" in get_transformation(nrm.sdata[r.element_id], get_all=True)

    def test_normalize_registers_nothing_when_direct_request_is_invalid(self, image):
        """Invalid direct-request kwargs raise before the element is registered."""
        nrm = ElementRequestNormalizer()
        with pytest.raises(ValueError, match="Invalid element properties: foo"):
            nrm.normalize(dsl.image(element_id=image, foo=1), "images")
        assert not dict(nrm.sdata.images)

    def test_normalize_inputs_splits_sample_base_when_samples_are_a_mapping(self):
        """Sample kwargs become a base query and nested elements sample-scoped requests."""
        elements = {"c": {"element_type": "shapes"}}
        sampleid = {"a": {"column": "phenotype", "elements": elements}, 123: None}
        original = copy.deepcopy(sampleid)

        request_set = ElementRequestNormalizer().normalize_inputs(sampleid, {})

        assert list(request_set.sample_base) == ["a", "123"]
        assert request_set.sample_base["a"].query == Query(column="phenotype")
        assert not request_set.sample_base["123"].query
        assert request_set.sample == [
            ElementRequest(name="c", element_id="c", element_type="shapes", sampleid="a"),
            ElementRequest(sampleid="123"),
        ]
        assert sampleid == original

    def test_normalize_inputs_raises_when_sample_mapping_lacks_sampleid(self):
        """List-style sample mapping configs must include sampleid values."""
        with pytest.raises(SidusTypeError, match="Mapping input must be keyed by 'sampleid'"):
            ElementRequestNormalizer().normalize_inputs([{"column": "cells"}], {})

    @pytest.mark.parametrize(
        ("sampleid", "element_ids", "kwargs"),
        [
            (None, {}, {"foo": "bar"}),
            ({"test": {"foo": 1}}, {}, {}),
            (None, {"shapes": {"cells": {"foo": 1}}}, {}),
            ([{"sampleid": "test", "foo": 1}], {}, {}),
        ],
        ids=["global", "sample-base", "element", "sample-request"],
    )
    def test_normalize_inputs_raises_when_key_unsupported(self, sampleid, element_ids, kwargs):
        """An unsupported key raises at the global, sample-base, element, and sample level."""
        with pytest.raises(ValueError, match="Invalid element properties: foo"):
            ElementRequestNormalizer().normalize_inputs(sampleid, element_ids, **kwargs)

    @pytest.mark.parametrize("allow_extras", [False, True], ids=["default", "extras-allowed"])
    def test_normalize_inputs_raises_when_request_carries_unowned_property(
        self, cell_shapes, allow_extras
    ):
        """A factory call, a raw mapping, or a direct element carrying ``scale`` raises."""
        nrm = ElementRequestNormalizer(allow_extras=allow_extras)
        cases = (
            dsl.shape("cells", scale=1),
            {"cells": {"scale": 1}},
            {"cells": {"element": cell_shapes, "scale": 1}},
        )
        for shapes in cases:
            with pytest.raises(ElementPropertyError, match="cannot carry the element"):
                nrm.normalize_inputs(None, {"shapes": shapes})

    def test_normalize_inputs_keeps_extras_when_allowed(self):
        """Allowed extras pass validation and stay in the built configs at every level."""
        nrm = ElementRequestNormalizer(allow_extras=["foo"])
        cells = {"element_type": "shapes", "foo": 1}
        sampleid = {"test": {"elements": {"cells": cells}, "foo": 2}}

        request_set = nrm.normalize_inputs(sampleid, {}, foo=3)

        assert request_set.sample[0].kwargs.base_config == {"foo": 1}
        assert request_set.sample_base["test"].base_config == {"foo": 2}
        assert request_set.base_config.base_config == {"foo": 3}

    def test_normalize_inputs_builds_request_set_when_sample_is_scalar(self):
        """A scalar sample, the active type's element ids, and kwargs fill the request set."""
        nrm = ElementRequestNormalizer(element_type=DataElementType.IMAGES)
        element_ids = {"images": "hires_image", "tables": "cell_table"}

        expected = ElementRequest(element_id="hires_image", element_type="images")

        request_set = nrm.normalize_inputs(123, element_ids, scale=2)

        assert request_set.sample == [ElementRequest(sampleid="123")]
        assert request_set.element == [expected]
        assert request_set.base_config.base_config == {"scale": 2}


class TestBuildElementRequests:
    """The wrapper returns the container, request set, and spatial context together."""

    def test_returns_input_sdata_and_context_when_given(self, sdata_image):
        """The input container returns by identity beside the requested spatial context."""
        expected = ElementRequest(name="main", element_id="img", element_type="images")

        out, request_set, context = build_element_requests(
            sdata_image, images={"main": "img"}, coordinate_system="cs", bbox=(0, 1, 0, 2)
        )

        assert out is sdata_image
        assert context.coordinate_system == "cs"
        assert context.bbox == BBox(ymin=0, ymax=1, xmin=0, xmax=2)
        assert request_set.element == [expected]
