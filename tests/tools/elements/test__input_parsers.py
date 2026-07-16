"""tests for tools.elements._input_parsers."""

import dask.array as da
import pytest
from spatialdata import SpatialData
from xarray import DataArray

from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    SpatialContext,
)
from sidus.tools.elements._input_parsers import (
    ElementRequestNormalizer,
    ElementRequestSet,
    _ElementInputParser,
    build_element_requests,
)
from sidus.tools.elements._query_config import QueryConfigSet

# pylint: disable=protected-access


class TestElementInputParser:
    """Tests for `_ElementInputParser` data input normalization."""

    def test_parse_input_data_creates_empty_spatialdata_when_none(self):
        """None data becomes an empty SpatialData with explicit ids kept."""
        data, element_ids = _ElementInputParser.parse_input_data(
            None, SpatialContext(), images="img", tables="table"
        )

        assert isinstance(data, SpatialData)
        assert element_ids[DataElementType.IMAGES] == "img"
        assert element_ids[DataElementType.TABLES] == "table"

    def test_parse_input_data_returns_spatialdata_with_ids(self):
        """SpatialData input passes through with explicit element ids."""
        sdata = SpatialData()
        data, element_ids = _ElementInputParser.parse_input_data(
            sdata, SpatialContext(), labels="lbl"
        )
        assert data is sdata
        assert element_ids[DataElementType.LABELS] == "lbl"

    def test_parse_input_data_filters_coordinate_system(self, mock_sdata_image):
        """SpatialData input is filtered when a coordinate system is given."""
        cs = SpatialContext(coordinate_system="test")
        data, _ = _ElementInputParser.parse_input_data(mock_sdata_image, cs)
        #
        assert not list(data.images)
        assert not list(data.shapes)
        #
        assert set(data.tables) == {"test_rna", "dummy"}

    @pytest.mark.parametrize("coordinate_system", [None, False])
    def test_parse_input_data_skips_filter_when_no_coordinate_system(
        self, mock_sdata, coordinate_system
    ):
        """SpatialData input is not filtered without a coordinate system."""
        data, _ = _ElementInputParser.parse_input_data(
            mock_sdata, SpatialContext(coordinate_system=coordinate_system)
        )
        assert data is mock_sdata

    def test_parse_input_data_registers_direct_data(self):
        """Direct data through public parsing fills its element slot."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        data, element_ids = _ElementInputParser.parse_input_data(
            image, SpatialContext()
        )

        assert isinstance(data, SpatialData)
        assert element_ids[DataElementType.IMAGES] is image

    def test_parse_input_data_rejects_direct_data_with_duplicate_id(self):
        """Direct data cannot duplicate an explicit element id selector."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        cs = SpatialContext()
        with pytest.raises(ValueError, match=r"element id was also provided"):
            _ElementInputParser.parse_input_data(image, cs, "existing")

    def test_parse_direct_element_input_registers_matching_type(
        self, mock_image
    ):
        """Direct elements are assigned to their matching element id slot."""
        element_ids = dict.fromkeys(DataElementType, None)
        sdata, out = _ElementInputParser._parse_direct_element_input(
            mock_image, SpatialContext(), element_ids
        )

        assert isinstance(sdata, SpatialData)
        assert out[DataElementType.IMAGES] is mock_image

    def test_parse_direct_element_input_rejects_duplicate_id(self, mock_image):
        """Direct elements cannot also receive an id for the same type."""
        element_ids = dict.fromkeys(DataElementType, None)
        element_ids[DataElementType.IMAGES] = "existing"
        with pytest.raises(ValueError, match=r"element id was also provided"):
            _ElementInputParser._parse_direct_element_input(
                mock_image, SpatialContext(), element_ids
            )

    def test_parse_direct_element_input_rejects_unsupported_type(self):
        """Unsupported direct element objects raise TypeError."""
        element_ids = dict.fromkeys(DataElementType, None)
        with pytest.raises(
            TypeError, match=r"Expected data to be a SpatialData"
        ):
            _ElementInputParser._parse_direct_element_input(
                object(), SpatialContext(), element_ids
            )


class TestElementRequestNormalizerNormalize:
    """Tests for `_ElementRequestNormalizer.normalize` behavior."""

    @pytest.mark.parametrize(
        ("value", "expected_configs", "expected_use_keys"),
        [
            (None, {None: None}, True),
            ({}, {}, True),
            ({"cells": None}, {"cells": None}, True),
            (["cells", "nuclei"], {0: "cells", 1: "nuclei"}, False),
            ("cells", {None: "cells"}, True),
        ],
    )
    def test_parse_configs_normalizes_input_shapes(
        self, value, expected_configs, expected_use_keys
    ):
        """Config parsing separates keyed values from naming semantics."""
        configs, use_keys = ElementRequestNormalizer._parse_configs(value)

        assert configs == expected_configs
        assert use_keys is expected_use_keys

    def test_parse_configs_treats_direct_element_as_scalar(self, mock_image):
        """Direct elements are single unnamed configs, not sequences."""
        configs, use_keys = ElementRequestNormalizer._parse_configs(mock_image)

        assert configs == {None: mock_image}
        assert use_keys is True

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
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize(value, element_type, sampleid=sampleid)

        assert out == [ElementRequest(**request) for request in expected]

    def test_should_normalize_mapping_values_when_config_mapping(self):
        """Mapping inputs delegate each keyed config into a request."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize(
            {"cells": {"name": "alias", "element_id": "cell_table"}},
            "tables",
        )
        assert out == [
            ElementRequest(
                name="alias", element_id="cell_table", element_type="tables"
            )
        ]

    def test_should_raise_when_mapping_value_is_invalid(self):
        """Invalid mapping values raise TypeError with key context."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        with pytest.raises(
            TypeError, match="Invalid input type for element request"
        ):
            nrm.normalize({"cells": 1.5}, "tables")

    def test_should_raise_when_sequence_entry_is_invalid(self):
        """Invalid sequence entries raise TypeError with element type."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        with pytest.raises(
            TypeError, match="Invalid input type for element request"
        ):
            nrm.normalize([object()], "tables")


class TestElementRequestNormalizerSamplesElements:
    """Tests for sample/element normalization in request normalizer."""

    def test_normalize_samples_splits_base_and_nested_elements(self):
        """normalize_samples separates sample kwargs from element requests."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        sample_base, sample_elements = nrm.normalize_samples(
            {
                "sampleA": {
                    "column": "phenotype",
                    "elements": {"cells": {"element_type": "shapes"}},
                }
            }
        )

        assert list(sample_base) == ["sampleA"]
        assert sample_base["sampleA"].column == [
            QueryConfigSet.parse("phenotype")
        ]
        assert sample_elements == [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type="shapes",
                sampleid="sampleA",
            )
        ]

    def test_normalize_samples_normalizes_integer_sampleid(self):
        """Integer sample IDs are converted to string request sample IDs."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        sample_base, sample_elements = nrm.normalize_samples(123)

        assert list(sample_base) == ["123"]
        assert sample_elements == [ElementRequest(sampleid="123")]

    def test_normalize_inputs_uses_normalized_sampleid_for_sample_base(self):
        """String-normalized sample IDs keep sample-base configs reachable."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        request_set = nrm.normalize_inputs(
            sampleid={123: {"column": "phenotype"}}, element_ids={}
        )

        assert list(request_set.sample_base) == ["123"]
        assert request_set.sample_base["123"].column == [
            QueryConfigSet.parse("phenotype")
        ]

    def test_normalize_samples_rejects_mappings_without_sampleid(self):
        """List-style sample mapping configs must include sampleid values."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        with pytest.raises(ValueError, match=r"must have a sampleid"):
            nrm.normalize_samples([{"elements": "cells"}])

    def test_normalize_elements_filters_to_active_element_type(self):
        """normalize_elements ignores ids for inactive element types."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(),
            element_type="images",
            context=SpatialContext(coordinate_system=False),
        )

        element_configs = nrm.normalize_elements(
            {"images": "hires_image", "tables": "cell_table"}
        )

        assert element_configs == [
            ElementRequest(
                name=None,
                element_id="hires_image",
                element_type="images",
            )
        ]


class TestElementRequestNormalizerDirectInput:
    """Tests for direct input normalization into request sets."""

    def test_should_register_direct_in_default_sdata(self):
        """Default construction creates a container for direct elements."""
        nrm = ElementRequestNormalizer(
            context=SpatialContext(coordinate_system=False)
        )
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

        sample_base, sample_elements = nrm.normalize_samples(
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

    def test_normalize_samples_treats_datatree_as_direct_input(
        self, image_multiscale
    ):
        """DataTree sample input is parsed as data-like input, not mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        sample_base, sample = nrm.normalize_samples([image_multiscale])
        assert list(sample_base) == []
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
        normalizer = ElementRequestNormalizer(
            mock_sdata_image, DataElementType.IMAGES
        )

        request_set = normalizer.normalize_inputs(
            sampleid="test", element_ids={"images": "hires_image"}, scale=2
        )

        assert isinstance(request_set, ElementRequestSet)
        assert request_set.sample == (
            ElementRequest(
                sampleid="test", element_type=DataElementType.IMAGES
            ),
        )
        assert request_set.element == [
            ElementRequest(
                element_id="hires_image", element_type=DataElementType.IMAGES
            )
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
