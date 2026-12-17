"""tests for the sidus.tools.elements._types module."""

from dataclasses import fields

import pytest

from sidus.logging.exceptions import ElementTypeError
from sidus.tools.elements._elements import BaseElement
from sidus.tools.elements._types import (
    ELEMENT_PROPERTY_REGISTRY,
    DataElementType,
    ElementProperty,
    UpdateScope,
)


class TestDataElementType:
    """Element types normalize from user filters and from direct element objects."""

    @pytest.mark.parametrize(
        ("element_type", "as_list", "expected"),
        [
            (None, True, None),
            ("images", True, [DataElementType.IMAGES]),
            (["labels", "shapes"], True, [DataElementType.LABELS, DataElementType.SHAPES]),
            ("images", False, DataElementType.IMAGES),
            (["images"], False, DataElementType.IMAGES),
            (["images", "tables"], False, None),
        ],
        ids=["none", "str", "list", "scalar-str", "scalar-one-item", "scalar-many"],
    )
    def test_parse_returns_list_or_scalar_when_as_list_varies(
        self, element_type, as_list, expected
    ):
        """Filters parse to an enum list, or to one enum and ``None`` for several if scalar."""
        assert DataElementType.parse(element_type, as_list=as_list) == expected

    def test_parse_raises_when_input_is_unsupported(self):
        """A filter that is not a string, enum, or sequence is rejected."""
        with pytest.raises(ElementTypeError, match="Invalid input type for 'element_type'"):
            DataElementType.parse(100)

    @pytest.mark.parametrize(
        ("fixture_name", "expected"),
        [
            ("image", DataElementType.IMAGES),
            ("cell_shapes", DataElementType.SHAPES),
            ("points", DataElementType.POINTS),
            ("adata", DataElementType.TABLES),
        ],
        ids=["images", "shapes", "points", "tables"],
    )
    def test_from_data_returns_type_when_given_element(self, request, fixture_name, expected):
        """A direct element maps to its element type."""
        assert DataElementType.from_data(request.getfixturevalue(fixture_name)) == expected

    def test_from_data_returns_none_when_value_is_not_an_element(self):
        """A value that is not a SpatialData element has no element type."""
        assert DataElementType.from_data("cells") is None

    def test_from_data_raises_when_element_conflicts_with_type(self, image):
        """A direct element must match the element type it is validated against."""
        with pytest.raises(TypeError, match="does not match the provided element type"):
            DataElementType.from_data(image, "labels", validate=True)


class TestElementProperty:
    """A property rule parses values, decides the scope it updates, and names its owners."""

    def test_parser_is_identity_when_none_given(self):
        """A property without a parser passes values through unchanged."""
        prop = ElementProperty(
            name="scale", update_scope=UpdateScope.ELEMENT, element_types=()
        )
        value = object()

        assert prop.parser(value) is value

    @pytest.mark.parametrize(
        ("default", "override", "test", "effective", "expected"),
        [
            ("element", None, "element", "element", True),
            ("element", None, "context", "element", False),
            ("both", None, "context", "both", True),
            ("both", "context", "element", "context", False),
        ],
        ids=["default-matches", "default-misses", "both-matches-any", "override-wins"],
    )
    def test_in_scope_when_effective_scope_is_both_or_tested(
        self, default, override, test, effective, expected
    ):
        """The override or default scope is in scope when it is both or the tested scope."""
        prop = ElementProperty(
            name="bounds", update_scope=UpdateScope(default), element_types=()
        )

        assert prop.parse_scope(override) is UpdateScope(effective)
        assert prop.in_scope(override, UpdateScope(test)) is expected

    def test_owners_match_element_fields_when_a_property_is_registered(self):
        """A property applies to the types whose element declares it, and to ``None``."""
        declared = {
            t: {f.name for f in fields(BaseElement.registry[t])} for t in DataElementType
        }

        for key, prop in ELEMENT_PROPERTY_REGISTRY.items():
            owners = [t for t in DataElementType if prop.applies_to(t)]
            assert owners == [t for t in DataElementType if key in declared[t]], key
            assert prop.applies_to(None) is True
