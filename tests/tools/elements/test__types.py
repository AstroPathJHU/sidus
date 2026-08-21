"""tests for the sidus.tools.elements._types module."""

import dataclasses

import dask.array as da
import numpy as np
import pytest
from anndata import AnnData
from xarray import DataArray

from sidus.tools.elements._types import (
    ELEMENT_PROPERTY_REGISTRY,
    DataElementType,
    ElementProperty,
    UpdateScope,
)
from sidus.tools.query._query import Query
from sidus.utils._spatial import BBox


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
    def test_parse_accepts_supported_inputs(self, element_type, expected):
        """Element type filters parse to enum lists or None."""
        assert DataElementType.parse(element_type) == expected

    def test_parse_raises_when_input_is_invalid(self):
        """Unsupported element type filters raise TypeError."""
        with pytest.raises(TypeError, match="Invalid input type for 'element_type'"):
            DataElementType.parse(100)

    @pytest.mark.parametrize(
        ("element_type", "expected"),
        [
            ("images", DataElementType.IMAGES),
            (["images"], DataElementType.IMAGES),
            (["images", "tables"], None),
        ],
    )
    def test_parse_returns_scalar_when_as_list_is_false(self, element_type, expected):
        """Scalar parsing returns one enum or None for multiple inputs."""
        assert DataElementType.parse(element_type, as_list=False) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (AnnData(np.zeros((1, 1))), "tables"),
            (DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x")), "images"),
            (DataArray(da.zeros((2, 2), dtype=int), dims=("y", "x")), "labels"),
            ("cells", None),
            (123, None),
        ],
    )
    def test_from_data_identifies_supported_values(self, value, expected):
        """from_data detects direct elements by element type."""
        out = DataElementType.from_data(value, expected)
        if expected is not None:
            assert out == DataElementType(expected)
        else:
            assert out is None

    def test_from_data_rejects_conflicting_element_type(self):
        """Direct elements must match method-level type constraints."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(
            TypeError,
            match="Direct element input does not match the provided element type",
        ):
            DataElementType.from_data(image, "labels", validate=True)


class TestUpdateScope:
    """Coverage for the property update-scope enum."""

    def test_members_cover_element_context_and_both(self):
        """The scope vocabulary is exactly element, context, and both."""
        assert [f"{scope}" for scope in UpdateScope] == ["element", "context", "both"]


class TestElementProperty:
    """Coverage for the frozen property rule dataclass."""

    def test_parser_defaults_to_identity_and_instance_is_frozen(self):
        """A property without a parser passes values through and cannot be mutated."""
        prop = ElementProperty(name="scale", update_scope=UpdateScope.ELEMENT)
        value = object()

        assert prop.parser(value) is value
        with pytest.raises(dataclasses.FrozenInstanceError):
            prop.name = "other"  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("default", "override", "expected"),
        [
            pytest.param("element", None, "element", id="none-keeps-default"),
            pytest.param("both", "context", "context", id="string-overrides"),
            pytest.param("context", "ELEMENT", "element", id="case-insensitive-override"),
        ],
    )
    def test_parse_scope_when_override_varies(self, default, override, expected):
        """parse_scope returns the override as a member or falls back to the default."""
        prop = ElementProperty(name="bounds", update_scope=UpdateScope(default))

        assert prop.parse_scope(override) is UpdateScope(expected)

    def test_parse_scope_raises_when_override_is_unknown(self):
        """Unknown scope strings raise the enum lookup error."""
        prop = ElementProperty(name="bounds", update_scope=UpdateScope.BOTH)

        with pytest.raises(ValueError, match="Invalid UpdateScope 'global'"):
            prop.parse_scope("global")

    @pytest.mark.parametrize(
        ("default", "update_scope", "test_scope", "expected"),
        [
            pytest.param("element", None, "element", True, id="default-matches-test"),
            pytest.param("element", None, "context", False, id="default-misses-test"),
            pytest.param("both", None, "element", True, id="both-matches-element"),
            pytest.param("both", None, "context", True, id="both-matches-context"),
            pytest.param("context", "both", "element", True, id="override-widens"),
            pytest.param("both", "context", "element", False, id="override-narrows"),
            pytest.param("element", None, None, False, id="no-test-scope-single"),
            pytest.param("both", None, None, True, id="no-test-scope-both"),
        ],
    )
    def test_in_scope_when_scopes_vary(self, default, update_scope, test_scope, expected):
        """A property is in scope when its effective scope is both or the tested scope."""
        prop = ElementProperty(name="bounds", update_scope=UpdateScope(default))
        test = None if test_scope is None else UpdateScope(test_scope)

        assert prop.in_scope(update_scope, test) is expected


class TestElementPropertyRegistry:
    """Coverage for the closed element-property registry."""

    def test_keys_names_and_scopes_match_the_supported_set(self):
        """The registry is the closed property set with each key naming its property."""
        expected = {
            "bbox": "element",
            "bounds": "both",
            "coordinate_system": "context",
            "scale": "element",
            "query": "element",
            "channels": "element",
            "use_autofluorescence": "element",
            "dtype": "element",
        }

        scopes = {k: f"{p.update_scope}" for k, p in ELEMENT_PROPERTY_REGISTRY.items()}

        assert scopes == expected
        assert all(k == p.name for k, p in ELEMENT_PROPERTY_REGISTRY.items())

    @pytest.mark.parametrize("name", ["bbox", "bounds"])
    def test_bounding_box_properties_parse_with_bbox_from_input(self, name):
        """Spatial-window properties normalize through BBox.from_input."""
        assert ELEMENT_PROPERTY_REGISTRY[name].parser == BBox.from_input

    def test_query_property_parses_with_query(self):
        """The query property builds a Query from its raw input."""
        assert ELEMENT_PROPERTY_REGISTRY["query"].parser is Query

    @pytest.mark.parametrize(
        "name", ["coordinate_system", "scale", "channels", "use_autofluorescence", "dtype"]
    )
    def test_plain_properties_pass_values_through(self, name):
        """Properties without a parser return their input unchanged."""
        value = object()

        assert ELEMENT_PROPERTY_REGISTRY[name].parser(value) is value
