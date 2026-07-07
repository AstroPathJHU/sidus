"""tests for tools.elements._input_parsers."""

import dask.array as da
import numpy as np
import pytest
from anndata import AnnData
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
)
from tests._helpers_tests import _dummy_sdata

# pylint: disable=protected-access


class TestElementInputParser:
    """Tests for `_ElementInputParser` data input normalization."""

    def test_parse_input_data_creates_empty_spatialdata_when_none(self):
        """None data becomes an empty SpatialData with explicit ids kept."""
        parser = _ElementInputParser()
        cs = SpatialContext(coordinate_system=False)
        data, element_ids = parser.parse_input_data(
            None, "img", None, None, None, "table", cs
        )

        assert isinstance(data, SpatialData)
        assert element_ids[DataElementType.IMAGES] == "img"
        assert element_ids[DataElementType.TABLES] == "table"

    def test_parse_input_data_returns_spatialdata_with_ids(self):
        """SpatialData input passes through with explicit element ids."""
        parser = _ElementInputParser()
        sdata = SpatialData()
        cs = SpatialContext(coordinate_system=False)
        data, element_ids = parser.parse_input_data(
            sdata, None, "lbl", None, None, None, cs
        )

        assert data is sdata
        assert element_ids[DataElementType.LABELS] == "lbl"

    def test_parse_input_data_filters_coordinate_system(self, mocker):
        """SpatialData input is filtered when a coordinate system is given."""
        parser = _ElementInputParser()
        sdata = SpatialData()
        filtered = SpatialData()

        def fake_filter(coordinate_system, filter_tables):
            assert coordinate_system == "global"
            assert filter_tables is False
            return filtered

        mocker.patch.object(
            sdata,
            "filter_by_coordinate_system",
            side_effect=fake_filter,
        )
        cs = SpatialContext(coordinate_system="global")
        data, _ = parser.parse_input_data(
            sdata, None, None, None, None, None, cs
        )

        assert data is filtered

    @pytest.mark.parametrize("coordinate_system", [None, False])
    def test_parse_input_data_skips_filter_when_no_coordinate_system(
        self, mocker, coordinate_system
    ):
        """SpatialData input is not filtered without a coordinate system."""
        parser = _ElementInputParser()
        sdata = SpatialData()
        spy = mocker.spy(sdata, "filter_by_coordinate_system")
        cs = SpatialContext(coordinate_system=coordinate_system)

        data, _ = parser.parse_input_data(
            sdata, None, None, None, None, None, cs
        )

        assert data is sdata
        spy.assert_not_called()

    def test_parse_input_data_registers_direct_data(self):
        """Direct data through public parsing fills its element slot."""
        parser = _ElementInputParser()
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        cs = SpatialContext(coordinate_system=False)

        data, element_ids = parser.parse_input_data(
            image, None, None, None, None, None, cs
        )

        assert isinstance(data, SpatialData)
        assert element_ids[DataElementType.IMAGES] is image

    def test_parse_input_data_rejects_direct_data_with_duplicate_id(self):
        """Direct data cannot duplicate an explicit element id selector."""
        parser = _ElementInputParser()
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        cs = SpatialContext(coordinate_system=False)

        with pytest.raises(ValueError, match=r"element id was also provided"):
            parser.parse_input_data(
                image, "existing", None, None, None, None, cs
            )

    def test_parse_direct_element_input_registers_matching_type(self, mocker):
        """Direct elements are assigned to their matching element id slot."""
        parser = _ElementInputParser()
        data = DataArray()
        element_ids = dict.fromkeys(DataElementType, None)

        mocker.patch(
            "sidus.tools.elements._input_parsers._validate_transform_attrs",
            side_effect=lambda *_: None,
        )
        mocker.patch(
            "sidus.tools.elements._input_parsers.DataElementType.from_data",
            side_effect=lambda _: DataElementType.IMAGES,
        )
        cs = SpatialContext(coordinate_system=False)
        sdata, out = parser._parse_direct_element_input(data, element_ids, cs)

        assert isinstance(sdata, SpatialData)
        assert out[DataElementType.IMAGES] is data

    def test_parse_direct_element_input_rejects_duplicate_id(self, mocker):
        """Direct elements cannot also receive an id for the same type."""
        parser = _ElementInputParser()
        element_ids = dict.fromkeys(DataElementType, None)
        element_ids[DataElementType.IMAGES] = "existing"

        mocker.patch(
            "sidus.tools.elements._input_parsers._validate_transform_attrs",
            side_effect=lambda *_: None,
        )
        mocker.patch(
            "sidus.tools.elements._input_parsers.DataElementType.from_data",
            side_effect=lambda _: DataElementType.IMAGES,
        )
        cs = SpatialContext(coordinate_system=False)
        with pytest.raises(ValueError, match=r"element id was also provided"):
            parser._parse_direct_element_input(DataArray(), element_ids, cs)

    def test_parse_direct_element_input_rejects_unsupported_type(self):
        """Unsupported direct element objects raise TypeError."""
        parser = _ElementInputParser()
        element_ids = dict.fromkeys(DataElementType, None)
        cs = SpatialContext(coordinate_system=False)
        with pytest.raises(
            TypeError, match=r"Expected data to be a SpatialData"
        ):
            parser._parse_direct_element_input(object(), element_ids, cs)


class TestElementRequestNormalizerNormalize:
    """Tests for `_ElementRequestNormalizer.normalize` behavior."""

    @pytest.mark.parametrize("value", [None, {}, {None: {}}])
    def test_should_normalize_none_dict_when_none_samples(self, value):
        """Normalizer handles empty and None-like containers."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize(value, element_type=None)
        if value == {}:
            assert not out
        else:
            assert out == [ElementRequest()]

    def test_should_normalize_sequence_when_list(self):
        """List inputs use list-style request names for each value."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize([1, 2], "tables")
        assert out == [
            ElementRequest(name="1", element_id="1", element_type="tables"),
            ElementRequest(name="2", element_id="2", element_type="tables"),
        ]

    def test_should_normalize_integer_scalar_when_int(self):
        """Integer scalar inputs are normalized as string selectors."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize(123, "tables")

        assert out == [
            ElementRequest(name=None, element_id="123", element_type="tables")
        ]

    def test_should_normalize_existing_request_with_context(self):
        """Existing requests receive fallback sample and element context."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )
        request = ElementRequest(name="cells", element_id="cell_table")

        out = nrm.normalize(request, "tables", sampleid="sampleA")

        assert out == [
            ElementRequest(
                name="cells",
                element_id="cell_table",
                element_type="tables",
                sampleid="sampleA",
            )
        ]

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

        with pytest.raises(TypeError, match=r"for key 'cells'"):
            nrm.normalize({"cells": 1.5}, "tables")

    def test_should_raise_when_sequence_entry_is_invalid(self):
        """Invalid sequence entries raise TypeError with element type."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        with pytest.raises(TypeError, match=r"values must be mapping"):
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
        assert list(sample_base["sampleA"].column) == ["column_0"]
        assert sample_elements == [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type="shapes",
                sampleid="sampleA",
            )
        ]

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
                name="img",
                element_id="sampleA_img_images",
                element_type="images",
                sampleid="sampleA",
                direct=True,
            )
        ]
        assert "sampleA_img_images" in sdata

    def test_normalize_samples_normalizes_integer_sampleid(self):
        """Integer sample IDs are converted to string request sample IDs."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        sample_base, sample_elements = nrm.normalize_samples(123)

        assert list(sample_base) == [123]
        assert sample_elements == [ElementRequest(sampleid="123")]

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
    """Tests for `_ElementRequestNormalizer` direct input normalization."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (AnnData(np.zeros((1, 1))), "tables"),
            (DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x")), "images"),
            (DataArray(da.zeros((2, 2)), dims=("y", "x")), "labels"),
            ("cells", None),
            (123, None),
        ],
    )
    def test_is_direct_element_identifies_supported_values(
        self, value, expected
    ):
        """is_direct_element detects direct elements by element type."""
        out = ElementRequestNormalizer().is_direct_element(value, expected)

        assert out == (expected is not None)

    def test_is_direct_element_rejects_inactive_element_type(self):
        """Direct elements outside the active type filter are rejected."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        nrm = ElementRequestNormalizer(element_type="tables")

        assert not nrm.is_direct_element(image)

    def test_is_direct_element_rejects_conflicting_element_type(self):
        """Direct elements must match method-level type constraints."""
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        nrm = ElementRequestNormalizer()

        assert not nrm.is_direct_element(image, "labels")

    @pytest.mark.parametrize(
        ("element_type", "sampleid", "key", "expected"),
        [
            ("images", "sampleA", "0", "sampleA_0_images"),
            ("images", "sampleA", "0_images", "sampleA_0_images"),
            ("images", None, "0_images", "input_0_images"),
        ],
    )
    def test_direct_element_key_formats_keys(
        self, element_type, sampleid, key, expected
    ):
        """Direct element keys depend on sampleid and registration mode."""
        key = ElementRequestNormalizer._direct_element_key(
            element_type, sampleid, key
        )
        assert key == expected

    @pytest.mark.parametrize("name", ["custom", "0"])
    def test_should_register_direct_in_sdata(self, name):
        """Direct mapping values can register nested sample configs."""
        sdata = SpatialData()
        nrm = ElementRequestNormalizer(
            sdata=sdata, context=SpatialContext(coordinate_system=False)
        )
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))
        input_request = {name: image} if name == "custom" else [image]
        #
        out = nrm.normalize(input_request, "images")

        assert out == [
            ElementRequest(
                name=name,
                element_id=f"input_{name}_images",
                sampleid="input",
                element_type="images",
                direct=True,
            )
        ]
        assert f"input_{name}_images" in sdata

    def test_should_register_direct_in_default_sdata(self):
        """Default construction creates a container for direct elements."""
        nrm = ElementRequestNormalizer(
            context=SpatialContext(coordinate_system=False)
        )
        image = DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))

        out = nrm.normalize(image, "images")

        assert out == [
            ElementRequest(
                name=None,
                element_id="input_0_images",
                sampleid="input",
                element_type="images",
                direct=True,
            )
        ]
        assert "input_0_images" in nrm.sdata

    def test_should_raise_when_direct_element_key_already_exists(self):
        """Duplicate generated direct element keys raise ValueError."""
        sdata = SpatialData()
        nrm = ElementRequestNormalizer(
            sdata=sdata, context=SpatialContext(coordinate_system=False)
        )

        nrm.normalize(
            DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x")),
            "images",
            sampleid="sampleA",
        )

        with pytest.raises(
            ValueError, match=r"generated key.*mapping key/name or sampleid"
        ):
            nrm.normalize(
                DataArray(da.ones((3, 2, 2)), dims=("c", "y", "x")),
                "images",
                sampleid="sampleA",
            )


class TestElementRequestNormalizerInputs:
    """Tests for high-level input normalization into request sets."""

    def test_should_normalize_inputs_to_request_set(self, image_cyx):
        """Raw inputs should normalize to SpatialData + request-set payload."""
        sdata = _dummy_sdata(image_cyx)
        normalizer = ElementRequestNormalizer(sdata, DataElementType.IMAGES)

        request_set = normalizer.normalize_inputs(
            sampleid="test", element_ids={"images": "hires_image"}, scale=2
        )

        assert isinstance(request_set, ElementRequestSet)
        assert request_set.sample == [
            ElementRequest(sampleid="test", element_type=DataElementType.IMAGES)
        ]
        assert request_set.element == [
            ElementRequest(
                element_id="hires_image", element_type=DataElementType.IMAGES
            )
        ]
        assert request_set.base_config.base_config["scale"] == 2
