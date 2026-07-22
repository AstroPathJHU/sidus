"""tests for tools.elements._input_parsers."""

import dask.array as da
import pytest
from spatialdata import SpatialData
from xarray import DataArray

from sidus.tools.elements._elements import ElementRequest, SpatialContext
from sidus.tools.elements._input_parsers import (
    ElementRequestNormalizer,
    ElementRequestSet,
    _ElementInputParser,
    build_element_requests,
)
from sidus.tools.elements._query_config import QueryConfigSet
from sidus.tools.elements._types import DataElementType

# pylint: disable=protected-access


class TestElementInputParser:
    """Tests for `_ElementInputParser` data input normalization."""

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
        data, element_ids = _ElementInputParser.parse_input_data(
            sdata, SpatialContext(), **expected_element_ids
        )

        assert isinstance(data, expected_type)
        for element_type, expected_id in expected_element_types.items():
            assert element_ids[element_type] == expected_id

    @pytest.mark.parametrize(
        ("coordinate_system", "expected"), [(None, True), (False, True), ("test", False)]
    )
    def test_parse_input_data_skips_filter_when_no_coordinate_system(
        self, mock_sdata, coordinate_system, expected
    ):
        """SpatialData input is not filtered without a coordinate system."""
        data, _ = _ElementInputParser.parse_input_data(
            mock_sdata, SpatialContext(coordinate_system=coordinate_system)
        )
        #
        if expected:
            assert data is mock_sdata
        else:
            assert not list(data.images)
            assert not list(data.shapes)
        #
        assert set(data.tables) == {"test_rna", "dummy"}

    @pytest.mark.parametrize("element_ids", [None, dict.fromkeys(DataElementType)])
    def test_parse_input_data_registers_direct_data(self, mock_image, element_ids):
        """Direct data through public parsing fills its element slot."""
        data, element_ids = _ElementInputParser.parse_input_data(
            mock_image, SpatialContext(), **(element_ids or {})
        )

        assert isinstance(data, SpatialData)
        assert element_ids[DataElementType.IMAGES] is mock_image

    def test_parse_input_data_rejects_direct_data_with_duplicate_id(self, mock_image):
        """Direct elements cannot also receive an id of type for if mapping."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        cs = SpatialContext()
        with pytest.raises(ValueError, match="Direct element input of type"):
            _ElementInputParser.parse_input_data(image, cs, {"existing": mock_image})

    def test_parse_direct_element_input_rejects_unsupported_type(self):
        """Unsupported direct element objects raise TypeError."""
        element_ids = dict.fromkeys(DataElementType, None)
        with pytest.raises(TypeError, match="Expected data to be a SpatialData"):
            _ElementInputParser._parse_direct_element_input(
                object(), SpatialContext(), element_ids
            )


class TestElementRequestNormalizerNormalize:
    """Tests for `_ElementRequestNormalizer.normalize` behavior."""

    @pytest.fixture(autouse=True)
    def request_normalizer(self):
        """Fixture for a request normalizer with empty SpatialData."""
        self.nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

    @pytest.mark.parametrize(
        ("value", "element_type", "sampleid", "expected"),
        [
            (None, None, None, [{}]),
            ({}, None, None, []),
            (
                [1, 2],
                "tables",
                None,
                [
                    {"name": "1", "element_id": "1", "element_type": "tables"},
                    {"name": "2", "element_id": "2", "element_type": "tables"},
                ],
            ),
            (
                ElementRequest(name="cells", element_id="cell_table"),
                "tables",
                "sampleA",
                [
                    {
                        "name": "cells",
                        "element_id": "cell_table",
                        "element_type": "tables",
                        "sampleid": "sampleA",
                    }
                ],
            ),
        ],
    )
    def test_normalize_delegates_config_shapes_to_requests(
        self, value, element_type, sampleid, expected
    ):
        """Normalizer delegates parsed configs with context into requests."""
        out = self.nrm.normalize(value, element_type, sampleid=sampleid)

        assert out == [ElementRequest(**request) for request in expected]

    def test_should_normalize_mapping_values_when_config_mapping(self):
        """Mapping inputs delegate each keyed config into a request."""
        out = self.nrm.normalize(
            {"cells": {"name": "alias", "element_id": "cell_table"}}, "tables"
        )
        assert out == [
            ElementRequest(name="alias", element_id="cell_table", element_type="tables")
        ]

    def test_should_raise_when_mapping_value_is_invalid(self):
        """Invalid mapping values raise TypeError with key context."""
        with pytest.raises(TypeError, match="Invalid input type for 'element'"):
            self.nrm.normalize({"cells": 1.5}, "tables")

    def test_should_raise_when_sequence_entry_is_invalid(self):
        """Invalid sequence entries raise TypeError with element type."""
        with pytest.raises(TypeError, match="Invalid input type for 'element'"):
            self.nrm.normalize([object()], "tables")


class TestElementRequestNormalizerSamplesElements:
    """Tests for sample/element normalization in request normalizer."""

    @pytest.fixture(autouse=True)
    def request_normalizer(self):
        """Fixture for a request normalizer with empty SpatialData."""
        self.nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

    def test_normalize_samples_splits_base_and_nested_elements(self):
        """normalize_samples separates sample kwargs from element requests."""
        sample_base, sample_elements = self.nrm._normalize_samples(
            {
                "sampleA": {
                    "column": "phenotype",
                    "elements": {"cells": {"element_type": "shapes"}},
                }
            }
        )

        assert list(sample_base) == ["sampleA"]
        assert sample_base["sampleA"].column == [QueryConfigSet.parse("phenotype")]
        assert sample_elements == [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type="shapes",
                sampleid="sampleA",
            )
        ]

    def test_normalize_samples_expands_list_style_sample_mapping(self):
        """List-style sample mappings use their sampleid as request scope."""
        sample_input = [
            {
                "sampleid": "sampleA",
                "column": "phenotype",
                "elements": {"cells": {"element_type": "shapes"}},
            }
        ]

        sample_base, sample_elements = self.nrm._normalize_samples(sample_input)

        assert sample_base["sampleA"].column == [QueryConfigSet.parse("phenotype")]
        assert sample_elements == [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type="shapes",
                sampleid="sampleA",
            )
        ]
        assert sample_input == [
            {
                "sampleid": "sampleA",
                "column": "phenotype",
                "elements": {"cells": {"element_type": "shapes"}},
            }
        ]

    @pytest.mark.parametrize(
        ("sampleid", "expected", "column"),
        [
            (123, ["123"], None),
            ({123: {"column": "phenotype"}}, ["123"], "phenotype"),
        ],
    )
    def test_normalize_samples_normalizes_integer_sampleid(
        self, sampleid, expected, column
    ):
        """Integer sample IDs are converted to string request sample IDs."""
        sample_base, sample_elements = self.nrm._normalize_samples(sampleid)

        assert list(sample_base) == expected
        if column is None:
            assert not sample_base[expected[0]].column
        else:
            assert sample_base[expected[0]].column == [QueryConfigSet.parse(column)]
        assert sample_elements == [
            ElementRequest(sampleid=expected[0], element_type=None)
        ]

    def test_normalize_samples_rejects_mappings_without_sampleid(self):
        """List-style sample mapping configs must include sampleid values."""
        with pytest.raises(ValueError, match="Unsupported sample request input:"):
            self.nrm.normalize_inputs([{"elements": "cells"}], {})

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


class TestElementRequestNormalizerDirectInput:
    """Tests for direct input normalization into request sets."""

    def test_should_register_direct_in_default_sdata(self):
        """Default construction creates a container for direct elements."""
        nrm = ElementRequestNormalizer(context=SpatialContext(coordinate_system=False))
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        out = nrm.normalize(image, "images")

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

    def test_normalize_samples_registers_nested_direct_element(self):
        """Nested sample elements can register direct objects into sdata."""
        sdata = SpatialData()
        nrm = ElementRequestNormalizer(
            sdata=sdata, context=SpatialContext(coordinate_system=False)
        )
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        sample_base, sample_elements = nrm._normalize_samples(
            {"sampleA": {"elements": {"img": image}}}
        )

        assert list(sample_base) == ["sampleA"]
        assert sample_elements == [
            ElementRequest(
                name="img_images",
                element_id="sampleA_img_images",
                element_type="images",
                sampleid="sampleA",
                direct=True,
            )
        ]
        assert "sampleA_img_images" in sdata

    def test_normalize_samples_treats_datatree_as_direct_input(self, image_multiscale):
        """DataTree sample input is parsed as data-like input, not mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        sample_base, sample = nrm._normalize_samples([image_multiscale])
        assert not list(sample_base)
        assert sample == [
            ElementRequest(
                name="0_images",
                element_id="input_0_images",
                element_type="images",
                sampleid="input",
                direct=True,
            )
        ]
        assert "input_0_images" in nrm.sdata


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

    def test_should_build_request_set_without_resolving_when_inputs_are_valid(
        self, mock_sdata_image
    ):
        """Request building returns unresolved request artifacts only."""
        out_sdata, request_set, context = build_element_requests(
            data=mock_sdata_image,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )

        assert out_sdata is mock_sdata_image
        assert isinstance(request_set, ElementRequestSet)
        assert isinstance(context, SpatialContext)
        assert len(request_set.element) > 0

    def test_build_element_requests_preserves_sample_mapping_scopes(
        self, mock_sdata_image
    ):
        """Sample mappings retain each sample scope and nested selector."""
        _, request_set, _ = build_element_requests(
            data=mock_sdata_image,
            element_type="images",
            sampleid={
                "test": {"elements": "hires_image"},
                "test2": None,
            },
        )

        assert request_set.sample_base["test"].base_config == {}
        assert request_set.sample_base["test2"].base_config == {}
        assert request_set.sample == [
            ElementRequest(
                element_id="hires_image",
                element_type="images",
                sampleid="test",
            ),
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

        assert request_set.sample_base["test"].column == [
            QueryConfigSet.parse("total_counts")
        ]
        assert request_set.sample == [
            ElementRequest(
                name="cells",
                element_id="shapes",
                element_type="shapes",
                sampleid="test",
            )
        ]

    def test_build_element_requests_normalizes_element_mapping_config(
        self, mock_sdata_image
    ):
        """Element mapping aliases and kwargs become global element requests."""
        _, request_set, _ = build_element_requests(
            data=mock_sdata_image,
            element_type="images",
            sampleid="test",
            images={"main": {"element_id": "hires_image", "alpha": 0.5}},
        )

        assert request_set.element == [
            ElementRequest(
                name="main",
                element_id="hires_image",
                element_type="images",
                kwargs={"alpha": 0.5},
            )
        ]
