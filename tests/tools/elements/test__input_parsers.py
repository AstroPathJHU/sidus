"""tests for tools.elements._input_parsers."""

import dask.array as da
import pytest
from spatialdata import SpatialData
from spatialdata.transformations import get_transformation
from xarray import DataArray

from sidus.tools.elements._elements import ElementRequest, SpatialContext
from sidus.tools.elements._input_parsers import (
    ElementRequestNormalizer,
    ElementRequestSet,
    _InputParser,
    build_element_requests,
    validate_element_properties,
)
from sidus.tools.elements._types import DataElementType
from sidus.tools.elements.dsl import image
from sidus.tools.query._query import Query

# pylint: disable=protected-access


class TestValidateElementProperties:
    """Tests for element-property config validation."""

    @pytest.mark.parametrize(
        ("config", "allow_extras"),
        [
            pytest.param({"scale": 1, "column": "phenotype"}, False, id="supported-keys"),
            pytest.param({"foo": 1, "bar": 2}, True, id="true-skips-check"),
            pytest.param({"scale": 1, "foo": 1}, ["foo"], id="collection-allows-names"),
            pytest.param(None, False, id="none-config"),
        ],
    )
    def test_passes_when_keys_are_supported_or_allowed(self, config, allow_extras):
        """Supported keys, allowed extras, and empty configs validate silently."""
        validate_element_properties(config, allow_extras=allow_extras)

    @pytest.mark.parametrize(
        "allow_extras",
        [pytest.param(False, id="default"), pytest.param(["bar"], id="other-extras")],
    )
    def test_raises_when_key_is_unknown(self, allow_extras):
        """Unknown keys raise with element-type context regardless of other extras."""
        with pytest.raises(
            ValueError, match="Invalid element properties: foo for element type 'shapes'"
        ):
            validate_element_properties({"foo": 1}, "shapes", allow_extras=allow_extras)


class TestElementInputParser:
    """Tests for `_InputParser` data input normalization."""

    @pytest.mark.parametrize(
        ("sdata", "expected_type", "expected_element_types", "expected_element_ids"),
        [
            pytest.param(
                None,
                SpatialData,
                {DataElementType.IMAGES: "img", DataElementType.TABLES: "table"},
                {"images": "img", "tables": "table"},
                id="None input becomes empty SpatialData with explicit ids kept",
            ),
            pytest.param(
                SpatialData(),
                SpatialData,
                {DataElementType.LABELS: "lbl"},
                {"labels": "lbl"},
                id="SpatialData input passes through with explicit ids kept",
            ),
        ],
    )
    def test_parse_input_data_creates_empty_spatialdata_when_none(
        self, sdata, expected_type, expected_element_types, expected_element_ids
    ):
        """None data becomes an empty SpatialData with explicit ids kept."""
        data, element_ids = _InputParser.parse_input_data(
            sdata, SpatialContext(), **expected_element_ids
        )

        assert isinstance(data, expected_type)
        for element_type, expected_id in expected_element_types.items():
            assert element_ids[element_type] == expected_id

    @pytest.mark.parametrize(
        ("coordinate_system", "expected"),
        [(None, True), (False, True), ("test", False), (True, True)],
    )
    def test_parse_input_data_skips_filter_when_no_coordinate_system(
        self, mock_sdata, coordinate_system, expected
    ):
        """SpatialData input is not filtered without a coordinate system."""
        data, _ = _InputParser.parse_input_data(
            mock_sdata, SpatialContext(coordinate_system=coordinate_system)
        )
        if expected:
            assert data is mock_sdata
        else:
            assert not list(data.images)
            assert not list(data.shapes)
        assert set(data.tables) == {"test_rna", "dummy"}

    @pytest.mark.parametrize(
        ("fixture_name", "expected_type"),
        [
            pytest.param("mock_image", DataElementType.IMAGES, id="DataArray -> images"),
            pytest.param("image_multiscale", DataElementType.IMAGES, id="DataTree -> images"),
            pytest.param("polygon_small", DataElementType.SHAPES, id="GeoDataFrame -> shapes"),
            pytest.param("mock_points", DataElementType.POINTS, id="dask DataFrame -> points"),
            pytest.param("mock_adata", DataElementType.TABLES, id="AnnData -> tables"),
        ],
    )
    def test_parse_input_data_registers_direct_data(
        self, request: pytest.FixtureRequest, fixture_name: str, expected_type: DataElementType
    ):
        """Direct data through public parsing fills its matching element slot."""
        obj = request.getfixturevalue(fixture_name)
        data, element_ids = _InputParser.parse_input_data(obj, SpatialContext())
        assert isinstance(data, SpatialData)
        assert element_ids[expected_type] is obj

    @pytest.mark.parametrize(
        ("existing", "expected"),
        [
            pytest.param("hires", ["hires", "data"], id="string_selector"),
            pytest.param(["a", "b"], ["a", "b", "data"], id="list_selector"),
        ],
    )
    def test_parse_input_data_combines_direct_data_with_existing_selector(
        self, existing, expected
    ):
        """Direct ``data`` combines with, rather than drops, an existing selector."""
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        _, element_ids = _InputParser.parse_input_data(data, SpatialContext(), images=existing)
        for item, exp in zip(element_ids[DataElementType.IMAGES], expected, strict=True):
            to_test = data if exp == "data" else exp
            assert item == to_test if isinstance(to_test, str) else item is to_test

    @pytest.mark.parametrize(
        ("existing", "expected"),
        [
            pytest.param("mock_image", ["mock_image", "data"], id="direct_array_selector"),
            pytest.param(
                "image_multiscale", ["image_multiscale", "data"], id="direct_tree_selector"
            ),
        ],
    )
    def test_parse_input_data_combines_direct_data_with_existing_direct_selector(
        self, request: pytest.FixtureRequest, existing, expected
    ):
        """Direct ``data`` combines with, rather than drops, an existing selector."""
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        existing = request.getfixturevalue(existing)
        _, element_ids = _InputParser.parse_input_data(data, SpatialContext(), images=existing)
        for item, exp in zip(element_ids[DataElementType.IMAGES], expected, strict=True):
            to_test = data if exp == "data" else request.getfixturevalue(exp)
            assert item is to_test

    def test_parse_input_data_direct_data_conflicts_with_mapping_selector(
        self, image_multiscale
    ):
        """A ``Mapping`` selector (excluding a ``DataTree`` - above) still conflicts and raises."""
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(
            ValueError, match="Direct element input of type 'DataArray' passed"
        ):
            _InputParser.parse_input_data(
                data, SpatialContext(), images={"existing": image_multiscale}
            )

    def test_parse_direct_element_input_rejects_unsupported_type(self):
        """Unsupported direct element objects raise TypeError."""
        element_ids = dict.fromkeys(DataElementType, None)
        with pytest.raises(TypeError, match="Expected SpatialData, AnnData, DataArray"):
            _InputParser._parse_direct_element_input(object(), element_ids)


class TestElementRequestNormalizerNormalize:
    """Tests for `_ElementRequestNormalizer.normalize` behavior."""

    FIELDS = ("name", "element_id", "element_type", "sampleid", "kwargs")

    @pytest.fixture(autouse=True)
    def request_normalizer(self):
        """Fixture for a request normalizer with empty SpatialData."""
        self.nrm = ElementRequestNormalizer(  # pylint: disable=attribute-defined-outside-init
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

    @pytest.mark.parametrize(
        ("value", "element_type", "sampleid", "expected"),
        [
            (None, None, None, [(None, None, None, None)]),
            ({}, None, None, []),
            ([1, 2], "tables", None, [("1", "1", "tables", None), ("2", "2", "tables", None)]),
            (
                ElementRequest(name="cells", element_id="cell_table"),
                "tables",
                "sampleA",
                [("cells", "cell_table", "tables", "sampleA")],
            ),
        ],
        ids=[
            "None -> empty request",
            "Empty dict -> no requests",
            "Sequence -> multiple requests",
            "Existing request -> preserved",
        ],
    )
    def test_normalize_delegates_config_shapes_to_requests(
        self, value, element_type, sampleid, expected
    ):
        """Normalizer delegates parsed configs with context into requests."""
        expected = [
            ElementRequest(**dict(zip(self.FIELDS, r, strict=False))) for r in expected
        ]
        assert self.nrm.normalize(value, element_type, sampleid=sampleid) == expected

    def test_should_normalize_mapping_values_when_config_mapping(self):
        """Mapping inputs delegate each keyed config into a request."""
        out = self.nrm.normalize(
            {"cells": {"name": "alias", "element_id": "cell_table"}}, "tables"
        )
        assert out == [
            ElementRequest(name="alias", element_id="cell_table", element_type="tables")
        ]

    def test_should_raise_when_entry_is_invalid(self):
        """Invalid mapping values raise TypeError with key context."""
        with pytest.raises(TypeError, match="Invalid input type for 'element'"):
            self.nrm.normalize({"cells": 1.5}, "tables")

        with pytest.raises(TypeError, match="Invalid input type for 'element'"):
            self.nrm.normalize([object()], "tables")


class TestElementRequestNormalizerDirectInput:
    """Tests for direct input normalization into request sets."""

    def test_should_register_direct_in_default_sdata(self):
        """Default construction creates a container for direct elements."""
        nrm = ElementRequestNormalizer(context=SpatialContext(coordinate_system=False))
        image_data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        out = nrm.normalize(image_data, "images")

        assert out == [
            ElementRequest(
                name="0_images",
                element_id="input_0_images",
                sampleid="input",
                element_type="images",
                direct=True,
            )
        ]
        assert "input_0_images" in nrm.sdata

    def test_normalize_samples_registers_nested_direct_element(self, image_multiscale):
        """Nested sample elements can register direct objects into sdata."""
        sdata = SpatialData()
        nrm = ElementRequestNormalizer(
            sdata=sdata, context=SpatialContext(coordinate_system=False)
        )

        sample_base, sample_elements = nrm._normalize_samples(
            {"sampleA": {"elements": {"img": image_multiscale}}}
        )

        assert list(sample_base) == ["sampleA"]
        assert sample_elements == [
            ElementRequest(
                name="img",
                element_id="sampleA_img",
                element_type="images",
                sampleid="sampleA",
                direct=True,
            )
        ]
        assert "sampleA_img" in sdata

    def test_should_register_sequence_of_direct_elements_with_index_keys(self):
        """A sequence of direct elements registers each under its own index."""
        nrm = ElementRequestNormalizer(context=SpatialContext(coordinate_system=False))
        image1 = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        image2 = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        out = nrm.normalize([image1, image2], "images")

        assert [r.element_id for r in out] == ["input_0_images", "input_1_images"]
        assert "input_0_images" in nrm.sdata
        assert "input_1_images" in nrm.sdata

    def test_prebuilt_direct_requests_keep_their_own_names_in_a_sequence(self):
        """Prebuilt direct requests keep their names at every sequence index."""
        nrm = ElementRequestNormalizer(context=SpatialContext(coordinate_system=False))
        first = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        second = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        out = nrm.normalize(
            [image(element_id=first, name="alpha"), image(element_id=second, name="beta")],
            "images",
        )

        assert [r.name for r in out] == ["alpha", "beta"]
        assert {"input_alpha", "input_beta"} <= set(nrm.sdata.images)

    def test_prebuilt_direct_request_registers_with_the_context_coordinate_system(self):
        """A prebuilt request without a coordinate system is stamped with the context's."""
        nrm = ElementRequestNormalizer(context=SpatialContext(coordinate_system="mycs"))
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        out = nrm.normalize(image(element_id=data), "images")

        transforms = get_transformation(nrm.sdata[out[0].element_id], get_all=True)
        assert set(transforms) == {"mycs"}


class TestElementRequestNormalizerSamplesElements:
    """Tests for sample/element normalization in request normalizer."""

    @pytest.fixture(autouse=True)
    def request_normalizer(self):
        """Fixture for a request normalizer with empty SpatialData."""
        self.nrm = ElementRequestNormalizer(  # pylint: disable=attribute-defined-outside-init
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

    def test_normalize_samples_splits_base_and_nested_elements(self):
        """normalize_samples separates sample kwargs from element requests."""
        sample_input = {
            "sampleA": {
                "column": "phenotype",
                "elements": {"cells": {"element_type": "shapes"}},
            }
        }
        sample_base, sample_elements = self.nrm._normalize_samples(sample_input)

        assert list(sample_base) == ["sampleA"]
        assert sample_base["sampleA"].query == Query(column="phenotype")
        assert sample_elements == [
            ElementRequest(
                name="cells", element_id="cells", element_type="shapes", sampleid="sampleA"
            )
        ]
        assert sample_input == {
            "sampleA": {
                "column": "phenotype",
                "elements": {"cells": {"element_type": "shapes"}},
            }
        }

    @pytest.mark.parametrize(
        ("sampleid", "expected", "column"),
        [
            (123, ["123"], None),
            ({123: {"column": "phenotype"}}, ["123"], "phenotype"),
        ],
    )
    def test_normalize_samples_normalizes_integer_sampleid(self, sampleid, expected, column):
        """Integer sample IDs are converted to string request sample IDs."""
        sample_base, sample_elements = self.nrm._normalize_samples(sampleid)

        assert list(sample_base) == expected
        if column is None:
            assert not sample_base[expected[0]].query
        else:
            assert sample_base[expected[0]].query == Query(column=column)
        assert sample_elements == [ElementRequest(sampleid=expected[0], element_type=None)]

    def test_normalize_elements_filters_to_active_element_type(self):
        """normalize_elements ignores ids for inactive element types."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(),
            element_type="images",
            context=SpatialContext(coordinate_system=False),
        )

        element_configs = nrm._normalize_elements(
            {
                "images": "hires_image",
                "tables": "cell_table",
            }
        )

        assert element_configs == [
            ElementRequest(name=None, element_id="hires_image", element_type="images")
        ]

    def test_normalize_samples_rejects_mappings_without_sampleid(self):
        """List-style sample mapping configs must include sampleid values."""
        with pytest.raises(TypeError, match="mappings, strings, ints, a list/tuple, or None"):
            self.nrm.normalize_inputs([{"column": "cells"}], {})


class TestElementRequestNormalizerConfigValidation:
    """Tests for element-property validation of default configs."""

    @pytest.mark.parametrize(
        ("sampleid", "kwargs"),
        [
            pytest.param(None, {"foo": "bar"}, id="global config"),
            pytest.param({"test": {"foo": 1}}, {}, id="sample-base config"),
        ],
    )
    def test_normalize_inputs_rejects_unsupported_properties(self, sampleid, kwargs):
        """Unsupported config keys raise at the global and sample-base levels."""
        nrm = ElementRequestNormalizer()
        with pytest.raises(ValueError, match="Invalid element properties: foo"):
            nrm.normalize_inputs(sampleid, {}, **kwargs)

    def test_normalize_rejects_unsupported_request_properties(self):
        """Unsupported kwargs raise when the built requests are validated."""
        nrm = ElementRequestNormalizer()
        with pytest.raises(
            ValueError, match="Invalid element properties: foo for element type 'shapes'"
        ):
            nrm.normalize({"cells": {"foo": 1}}, element_type="shapes")

    def test_normalize_rejects_direct_request_kwargs_before_registration(self):
        """Invalid direct-request kwargs raise before the element is registered."""
        nrm = ElementRequestNormalizer()
        data = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        with pytest.raises(ValueError, match="Invalid element properties: foo"):
            nrm.normalize(image(element_id=data, foo=1), "images")
        assert not dict(nrm.sdata.images)

    def test_normalize_inputs_rejects_prebuilt_request_properties(self):
        """Prebuilt sample requests are validated above the sampleid guard."""
        request = ElementRequest(element_type="shapes", sampleid="test", foo=1)
        nrm = ElementRequestNormalizer()
        with pytest.raises(ValueError, match="Invalid element properties: foo"):
            nrm.normalize_inputs([request], {})

    @pytest.mark.parametrize(
        "allow_extras",
        [pytest.param(True, id="true"), pytest.param(["foo"], id="collection")],
    )
    def test_normalize_inputs_accepts_extras_when_allowed(self, allow_extras):
        """Allowed extras pass validation and stay in the built configs."""
        nrm = ElementRequestNormalizer(allow_extras=allow_extras)
        sample_input = {
            "test": {"elements": {"cells": {"element_type": "shapes", "foo": 1}}, "foo": 2}
        }

        request_set = nrm.normalize_inputs(sample_input, {}, foo=3)

        assert request_set.sample[0].kwargs.base_config == {"foo": 1}
        assert request_set.sample_base["test"].base_config == {"foo": 2}
        assert request_set.base_config.base_config == {"foo": 3}


class TestElementRequestNormalizerInputs:
    """Tests for high-level input normalization into request sets."""

    def test_should_normalize_inputs_to_request_set(self, mock_sdata_image):
        """Raw inputs should normalize to SpatialData + request-set payload."""
        normalizer = ElementRequestNormalizer(mock_sdata_image, DataElementType.IMAGES)

        request_set = normalizer.normalize_inputs(
            sampleid="test", element_ids={"images": "hires_image"}, scale=2
        )

        assert isinstance(request_set, ElementRequestSet)
        assert request_set.sample == [
            ElementRequest(sampleid="test", element_type=DataElementType.IMAGES)
        ]
        assert request_set.element == [
            ElementRequest(element_id="hires_image", element_type=DataElementType.IMAGES)
        ]
        assert request_set.base_config.base_config["scale"] == 2

    def test_build_element_requests_preserves_sample_mapping_scopes(self, mock_sdata_image):
        """Sample mappings retain each sample scope and nested selector."""
        _, request_set, _ = build_element_requests(
            data=mock_sdata_image,
            element_type="images",
            sampleid={"test": {"elements": "hires_image"}, "test2": None},
        )

        assert request_set.sample_base["test"].base_config == {}
        assert request_set.sample_base["test2"].base_config == {}
        assert request_set.sample == [
            ElementRequest(element_id="hires_image", element_type="images", sampleid="test"),
            ElementRequest(sampleid="test2", element_type="images"),
        ]

    def test_build_element_requests_preserves_nested_sample_element_config(
        self, mock_sdata_image
    ):
        """Nested sample element configs become scoped element requests."""
        _, request_set, _ = build_element_requests(
            data=mock_sdata_image,
            element_type="shapes",
            sampleid={
                "test": {
                    "column": "total_counts",
                    "elements": {"cells": {"element_id": "shapes"}},
                }
            },
        )

        assert request_set.sample_base["test"].query == Query(column="total_counts")
        assert request_set.sample == [
            ElementRequest(
                name="cells", element_id="shapes", element_type="shapes", sampleid="test"
            )
        ]

    def test_build_element_requests_normalizes_element_mapping_config(self, mock_sdata_image):
        """Element mapping aliases and kwargs become global element requests."""
        _, request_set, _ = build_element_requests(
            data=mock_sdata_image,
            element_type="images",
            sampleid="test",
            images={"main": {"element_id": "hires_image", "scale": 0.5}},
        )

        assert request_set.element == [
            ElementRequest(
                name="main",
                element_id="hires_image",
                element_type="images",
                kwargs={"scale": 0.5},
            )
        ]
