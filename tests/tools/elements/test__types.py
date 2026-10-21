"""tests for the sidus.tools.elements._types module."""

import dataclasses

import dask.array as da
import pytest
from xarray import DataArray

from sidus.tools._query._query import Query
from sidus.tools.elements._types import (
    ELEMENT_PROPERTY_REGISTRY,
    DataElementType,
    ElementProperty,
    UpdateScope,
)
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
        ("fixture_name", "expected"),
        [
            pytest.param("image", DataElementType.IMAGES, id="DataArray -> images"),
            pytest.param("image_multiscale", DataElementType.IMAGES, id="DataTree -> images"),
            pytest.param("cell_shapes", DataElementType.SHAPES, id="GeoDataFrame -> shapes"),
            pytest.param("points", DataElementType.POINTS, id="dask DataFrame -> points"),
            pytest.param("adata", DataElementType.TABLES, id="AnnData -> tables"),
        ],
    )
    def test_from_data_identifies_supported_values(
        self, request: pytest.FixtureRequest, fixture_name, expected
    ):
        """from_data detects direct elements by element type."""
        obj = request.getfixturevalue(fixture_name)
        out = DataElementType.from_data(obj, expected)
        assert out == DataElementType(expected)

    @pytest.mark.parametrize(("name", "expected"), [("cells", None), (123, None)])
    def test_from_data_returns_none_for_unsupported_values(self, name, expected):
        """from_data returns None for unsupported values."""
        out = DataElementType.from_data(name, expected)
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
        ("override", "expected"),
        [
            pytest.param(None, "both", id="none-keeps-default"),
            pytest.param("context", "context", id="override-wins"),
        ],
    )
    def test_parse_scope_when_override_varies(self, override, expected):
        """parse_scope returns the override as a member or falls back to the default."""
        prop = ElementProperty(name="bounds", update_scope=UpdateScope.BOTH)

        assert prop.parse_scope(override) is UpdateScope(expected)

    @pytest.mark.parametrize(
        ("default", "update_scope", "test_scope", "expected"),
        [
            pytest.param("element", None, "element", True, id="default-matches-test"),
            pytest.param("element", None, "context", False, id="default-misses-test"),
            pytest.param("both", None, "context", True, id="both-matches-any"),
            pytest.param("both", "context", "element", False, id="override-replaces-default"),
            pytest.param("element", None, None, False, id="no-test-scope"),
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

    def test_parsers_normalize_spatial_windows_and_queries_only(self):
        """Spatial windows parse through BBox, query through Query, the rest pass through."""
        value = object()
        plain = ["coordinate_system", "scale", "channels", "use_autofluorescence", "dtype"]

        assert ELEMENT_PROPERTY_REGISTRY["bbox"].parser == BBox.from_input
        assert ELEMENT_PROPERTY_REGISTRY["bounds"].parser == BBox.from_input
        assert ELEMENT_PROPERTY_REGISTRY["query"].parser is Query
        assert all(ELEMENT_PROPERTY_REGISTRY[k].parser(value) is value for k in plain)
