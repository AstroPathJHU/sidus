"""tests for sdata_utils._accessors_utils"""

import numpy as np
from anndata import AnnData
import dask.array as da
import pandas as pd
import pytest
from spatialdata import SpatialData
from xarray import DataArray

from sidus.tools.elements._elements import (
    DataElementType,
    ElementRequest,
    ElementRequestSet,
    ImagesElement,
    SpatialContext,
    TablesElement,
    TargetConfig,
)
from sidus.tools.elements._resolver_utils import (
    _ElementInputParser,
    ElementRequestNormalizer,
    _ElementSelector,
    _ElementParser,
    _validate_table_name_consistency,
    TargetConfigNormalizer,
)
from ..._helpers_tests import _dummy_sdata

# pylint: disable=protected-access


class TestTargetConfigNormalizer:
    """Tests for `TargetConfigNormalizer` field normalization."""

    def test_normalize_one_string(self):
        """A string target becomes a single TargetConfig with vals=None."""
        nrm = TargetConfigNormalizer()
        out = nrm.normalize_one("phenotype", name="groups")
        assert list(out.keys()) == ["phenotype"]
        assert isinstance(out["phenotype"], TargetConfig)
        assert out["phenotype"].key == "phenotype"
        assert out["phenotype"].vals is None

    def test_normalize_one_mapping_values(self):
        """A mapping maps each key to a TargetConfig from its value."""
        nrm = TargetConfigNormalizer()
        out = nrm.normalize_one(
            {"phenotype": ["CD8", "Treg"]},
            name="groups",
        )
        assert out["phenotype"].vals == ["CD8", "Treg"]

    def test_normalize_one_invalid_type(self):
        """Invalid target configs raise TypeError with a helpful message."""
        nrm = TargetConfigNormalizer()
        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize_one(123, name="groups")
        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize_one(["phenotype"], name="groups")

    def test_normalize_none(self):
        """None normalizes to an empty dict."""
        nrm = TargetConfigNormalizer()
        assert not nrm.normalize(None, name="groups")

    def test_normalize_list_requires_allow_list(self):
        """List input is rejected unless allow_list is enabled."""
        nrm = TargetConfigNormalizer(allow_list=False)
        with pytest.raises(TypeError, match=r"does not accept list"):
            nrm.normalize(["phenotype"], name="groups")

        nrm = TargetConfigNormalizer()
        out = nrm.normalize(["phenotype", {"response": None}], name="groups")
        assert list(out.keys()) == ["groups_0", "groups_1"]
        assert "phenotype" in out["groups_0"]
        assert "response" in out["groups_1"]

    def test_normalize_mapping(self):
        """Mapping input is normalized into numbered TargetConfigs."""
        nrm = TargetConfigNormalizer()
        out = nrm.normalize(
            {
                "phenotype": ["CD8", "Treg"],
                "response": [1, 2, 3],
                "other": None,
            },
            name="groups",
        )
        assert list(out.keys()) == ["groups_0"]
        assert list(out["groups_0"].keys()) == [
            "phenotype",
            "response",
            "other",
        ]
        assert out["groups_0"]["phenotype"].vals == ["CD8", "Treg"]
        assert out["groups_0"]["response"].vals == [1, 2, 3]
        assert out["groups_0"]["other"].vals is None

    def test_normalize_rejects_invalid_outer_type(self):
        """Invalid outer target configs raise TypeError."""
        nrm = TargetConfigNormalizer()

        with pytest.raises(TypeError, match=r"must be None"):
            nrm.normalize(123, name="groups")

    def test_normalize_rejects_invalid_list_entries(self):
        """Invalid list entries raise TypeError even when lists are allowed."""
        nrm = TargetConfigNormalizer(allow_list=True)

        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize([123], name="groups")

    def test_normalize_fields(self):
        """normalize_fields normalizes the configured fields in-place."""
        nrm = TargetConfigNormalizer()
        in_dict = {
            "column": {"phenotype": ["CD8", "Treg"]},
            "groups": {"response": [1, 2, 3], "other": None},
            "table": "cell_table",
        }
        out = nrm.normalize_fields(in_dict)
        assert out["table"] == "cell_table"
        assert list(out["column"].keys()) == ["column_0"]
        assert out["column"]["column_0"]["phenotype"].vals == ["CD8", "Treg"]
        assert out["groups"]["groups_0"]["response"].vals == [1, 2, 3]

    def test_get_table_target_configs(self):
        """get_table_target_configs returns truthy when columns exist."""

        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        table.obs["response"] = [1, 2, 3]

        nrm = TargetConfigNormalizer()
        column = nrm.normalize("phenotype", name="column")
        resolved = nrm.get_table_target_configs(
            "test", table, column, name="column"
        )
        assert "phenotype" in resolved
        assert resolved["phenotype"].vals is None
        bad = nrm.normalize("missing", name="column")
        assert not nrm.get_table_target_configs(
            "test", table, bad, name="column"
        )

        assert not nrm.get_table_target_configs(
            "test", table, {}, name="column"
        )

    def test_get_table_target_fields_filters_each_field(self):
        """get_table_target_fields keeps only resolvable target fields."""
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])

        nrm = TargetConfigNormalizer()
        config = nrm.normalize_fields(
            {
                "column": "phenotype",
                "groups": "missing",
                "table": "cell_table",
            }
        )

        out = nrm.get_table_target_fields("cell_table", table, config)
        # pylint: disable=no-member
        column_name = list(out["column"].keys())
        assert list(column_name) == ["phenotype"]
        #
        assert isinstance(out, dict)
        column = dict(out["column"])
        assert column["phenotype"].key == "phenotype"
        assert not out["groups"]
        assert out["table"] == "cell_table"

    def test_annotation_drops_empty(self):
        """annotation drops empty normalized fields."""
        nrm = TargetConfigNormalizer()
        assert nrm.annotation() == {}

        out = nrm.annotation(column="phenotype")
        assert list(out.keys()) == ["column"]
        assert "column_0" in out["column"]

    def test_annotation_keeps_non_empty_kwargs(self):
        """annotation keeps non-empty extra keyword values only."""
        nrm = TargetConfigNormalizer()

        out = nrm.annotation(column="phenotype")
        assert out == {
            "column": {
                "column_0": {
                    "phenotype": TargetConfig(key="phenotype", vals=None)
                }
            }
        }

    def test_flatten_removes_numbered_keys(self):
        """flatten removes numbered wrappers around TargetConfig values."""
        nrm = TargetConfigNormalizer()
        normalized = nrm.normalize("phenotype", name="column")
        normalized["other_0"] = {"ignored": TargetConfig("ignored")}

        out = nrm.flatten(normalized, name="column")

        assert list(out) == ["phenotype"]
        assert isinstance(out["phenotype"], TargetConfig)

    def test_flatten_raises_when_values_are_not_target_configs(self):
        """flatten rejects malformed normalized target mappings."""
        nrm = TargetConfigNormalizer()

        with pytest.raises(TypeError, match=r"Expected TargetConfig"):
            nrm.flatten({"column_0": {"phenotype": {}}}, name="column")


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

    def test_parse_direct_element_input_registers_matching_type(self, mocker):
        """Direct elements are assigned to their matching element id slot."""
        parser = _ElementInputParser()
        data = DataArray()
        elements = ["images", "labels", "shapes", "points", "tables"]
        element_ids = {e: None for e in elements}

        mocker.patch(
            "sidus.tools.elements._resolver_utils._validate_transform_attrs",
            side_effect=lambda *_: None,
        )
        mocker.patch(
            "sidus.tools.elements._resolver_utils.get_model",
            side_effect=lambda _: "image2d",
        )
        mocker.patch.dict(
            "sidus.tools.elements._resolver_utils."
            "SDCONST.MODEL_TO_ELEMENT_TYPE",
            {"image2d": "images"},
        )
        cs = SpatialContext(coordinate_system=False)
        sdata, out = parser._parse_direct_element_input(data, element_ids, cs)

        assert isinstance(sdata, SpatialData)
        assert out["images"] is data

    def test_parse_direct_element_input_rejects_duplicate_id(self, mocker):
        """Direct elements cannot also receive an id for the same type."""
        parser = _ElementInputParser()
        elements = ["images", "labels", "shapes", "points", "tables"]
        element_ids = {e: None for e in elements}
        element_ids["images"] = "existing"

        mocker.patch(
            "sidus.tools.elements._resolver_utils._validate_transform_attrs",
            side_effect=lambda *_: None,
        )
        mocker.patch(
            "sidus.tools.elements._resolver_utils.get_model",
            side_effect=lambda _: "image2d",
        )
        mocker.patch.dict(
            "sidus.tools.elements._resolver_utils."
            "SDCONST.MODEL_TO_ELEMENT_TYPE",
            {"image2d": "images"},
        )
        cs = SpatialContext(coordinate_system=False)
        with pytest.raises(ValueError, match=r"element id was also provided"):
            parser._parse_direct_element_input(DataArray(), element_ids, cs)

    def test_parse_direct_element_input_rejects_unsupported_type(self):
        """Unsupported direct element objects raise TypeError."""
        parser = _ElementInputParser()
        elements = ["images", "labels", "shapes", "points", "tables"]
        element_ids = {e: None for e in elements}
        cs = SpatialContext(coordinate_system=False)
        with pytest.raises(
            TypeError, match=r"Expected data to be a SpatialData"
        ):
            parser._parse_direct_element_input(object(), element_ids, cs)


class TestElementRequestNormalizerNormalize:
    """Tests for `_ElementRequestNormalizer.normalize` behavior."""

    @pytest.mark.parametrize("value", [None, {}, {None: {}}])
    def test_should_normalize_none_dict_when_none_samples(self, value):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize(value, element_type=None)
        if value == {}:
            assert not out
        else:
            assert out == [ElementRequest()]

    def test_should_normalize_scalar_when_string(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize("cells", "tables")
        assert out == [
            ElementRequest(name=None, element_id="cells", element_type="tables")
        ]

    def test_should_normalize_scalar_when_int(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize(1, "tables")
        assert out == [
            ElementRequest(name=None, element_id="1", element_type="tables")
        ]

    def test_should_normalize_sequence_when_list(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize([1, 2], "tables")
        assert out == [
            ElementRequest(name="1", element_id="1", element_type="tables"),
            ElementRequest(name="2", element_id="2", element_type="tables"),
        ]

    def test_should_normalize_mapping_fields_when_config_mapping(self):
        """
        Mapping values are normalized through TargetConfigNormalizer fields.
        """
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        out = nrm.normalize(
            {"cells": {"column": "phenotype", "groups": "response"}}, "tables"
        )
        element_request = ElementRequest(
            name="cells",
            element_id="cells",
            element_type="tables",
            kwargs={
                "column": {
                    "column_0": {
                        "phenotype": TargetConfig(key="phenotype", vals=None)
                    }
                },
                "groups": {
                    "groups_0": {
                        "response": TargetConfig(key="response", vals=None)
                    }
                },
            },
        )
        assert out == [element_request]

    def test_should_normalize_mapping_none_value(self):
        """Mapping entries with None normalize to empty configs."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), context=SpatialContext(coordinate_system=False)
        )

        assert nrm.normalize({"cells": None}, "tables") == [
            ElementRequest(
                name="cells", element_id="cells", element_type="tables"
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
    """
    Tests for `_ElementRequestNormalizer` sample and element normalization.
    """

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
        assert list(sample_base["sampleA"]["column"]) == ["column_0"]
        assert sample_elements == [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type="shapes",
                sampleid="sampleA",
            )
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
        if name == "custom":
            input_request = {name: image}
        else:
            input_request = [image]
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

        with pytest.raises(ValueError, match=r"already exists"):
            nrm.normalize(
                DataArray(da.ones((3, 2, 2)), dims=("c", "y", "x")),
                "images",
                sampleid="sampleA",
            )


class TestElementRequestNormalizerInputs:
    """Tests for high-level input normalization into request sets."""

    def test_should_normalize_inputs_to_request_set(self, image_cyx):
        """
        Raw inputs should normalize to SpatialData plus request set payload.
        """
        sdata = _dummy_sdata(image_cyx)
        normalizer = ElementRequestNormalizer(
            sdata,
            DataElementType.IMAGES,
        )

        request_set = normalizer.normalize_inputs(
            sampleid="test",
            element_ids={"images": "hires_image"},
            **{"scale": 2},
        )

        assert isinstance(request_set, ElementRequestSet)
        assert request_set.sample_requests == [
            ElementRequest(sampleid="test", element_type=DataElementType.IMAGES)
        ]
        assert request_set.element_requests == [
            ElementRequest(
                element_id="hires_image",
                element_type=DataElementType.IMAGES,
            )
        ]
        assert request_set.base_config["scale"] == 2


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


class TestElementSelector:
    """Tests for `_ElementSelector` element lookup behavior."""

    def _get_test_selector(
        self,
        element_type=DataElementType.IMAGES,
        strict=True,
        with_images=False,
    ):
        """Helper to create a selector with a fake SpatialData."""
        sdata = _FakeSpatialData()
        if with_images:
            sdata.images = {"sampleA_image": object()}
        return _ElementSelector(sdata, element_type=element_type, strict=strict)

    def test_valid_element_keys_returns_existing_keys(self):
        """valid_element_keys returns keys for populated element mappings."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        selector = _ElementSelector(
            sdata, element_type=DataElementType.IMAGES, strict=True
        )

        assert (
            selector.valid_element_keys(DataElementType.IMAGES) == sdata.images
        )

    def test_valid_element_keys_raises_for_requested_empty_type(self):
        """Requested element types must exist in the data."""
        selector = self._get_test_selector()

        with pytest.raises(ValueError, match=r"No images elements"):
            selector.valid_element_keys(DataElementType.IMAGES)

    def test_valid_element_keys_returns_empty_for_unrequested_empty_type(self):
        """Unrequested empty element collections return an empty list."""
        selector = self._get_test_selector(element_type=DataElementType.TABLES)
        assert not selector.valid_element_keys(DataElementType.IMAGES)

    @pytest.mark.parametrize(
        "element_type,element_id,sampleid",
        [
            [DataElementType.IMAGES, "image", "sampleA"],
            [DataElementType.IMAGES, None, "sampleA"],
            [DataElementType.IMAGES, "image", None],
            [DataElementType.IMAGES, None, None],
        ],
    )
    def test_safe_lookup_element_uses_explicit_id(
        self, element_type, element_id, sampleid
    ):
        """Explicit element ids are looked up exclusively with expected one."""
        selector = self._get_test_selector(
            element_type=DataElementType.IMAGES, with_images=True
        )

        assert selector.safe_lookup_element(
            element_type, element_id, sampleid
        ) == ["sampleA_image"]

    def test_safe_lookup_element_returns_all_keys_when_not_strict(self):
        """Element types without default labels can return all keys."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object(), "b_shape": object()}
        selector = _ElementSelector(
            sdata, element_type=DataElementType.SHAPES, strict=False
        )

        assert selector.safe_lookup_element(
            DataElementType.SHAPES, None, None
        ) == [
            "a_shape",
            "b_shape",
        ]

    def test_safe_lookup_element_returns_empty_when_strict(self):
        """Element types without default labels can return no matches."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object()}
        selector = _ElementSelector(
            sdata, element_type=DataElementType.SHAPES, strict=True
        )

        assert (
            selector.safe_lookup_element(DataElementType.SHAPES, None, None)
            == []
        )

    def test_safe_lookup_element_recurses_when_element_type_is_none(self):
        """An untyped selector searches all element collections."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        sdata.labels = {"sampleA_labels": object()}
        sdata.shapes = {"sampleA_shapes": object()}
        selector = _ElementSelector(sdata, element_type=None, strict=False)

        assert selector.safe_lookup_element(None, None, "sampleA") == [
            "sampleA_image",
            "sampleA_labels",
            "sampleA_shapes",
        ]


class TestElementParser:
    """Tests for `_ElementParser` element request parsing behavior."""

    def _get_test_parser(self, with_images=False):
        """Helper to create a parser with a fake SpatialData."""
        sdata = _FakeSpatialData()
        if with_images:
            sdata.images = {"sampleA_image": object()}
        return _ElementParser(sdata)

    def test_parse_resolved_element_requests_builds_spatial_element(
        self, image_cyx
    ):
        """Resolved non-table requests include context and merged kwargs."""
        sdata = SpatialData()
        image = image_cyx.copy()
        sdata["sampleA_image"] = image
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        parser = _ElementParser(
            sdata,
            context=context,
            base_config={"channels": "DAPI"},
            samples_config={"sampleA": {"scale": 1}},
        )
        request = ElementRequest(
            name="image",
            element_id="image",
            element_type="images",
            sampleid="sampleA",
        )
        sample_request = ElementRequest(kwargs={"channels": "FITC"})

        out = parser.parse_resolved_requests(
            "sampleA_image", "sampleA", request, None, sample_request
        )

        assert out == ImagesElement.from_inputs(
            name="image",
            element_id="sampleA_image",
            element_type="images",
            sampleid="sampleA",
            bbox=(0, 2, 0, 2),
            coordinate_system="global",
            channels="FITC",
            scale=1,
        )

    def test_parse_resolved_element_requests_filters_table_targets(self):
        """Resolved table configs keep only existing requested targets."""
        sdata = SpatialData()
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        sdata["cell_table"] = table
        parser = _ElementParser(
            sdata, base_config={"column": ["phenotype", "missing"]}
        )
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out == TablesElement(
            name=None,
            element_id="cell_table",
            element_type="tables",
            sampleid=None,
            column={"phenotype": TargetConfig(key="phenotype")},
        )

    def test_parse_resolved_element_requests_drops_unmatched_tables(self):
        """Tables with no requested target matches are skipped."""
        sdata = SpatialData()
        sdata["cell_table"] = AnnData(np.zeros((3, 1)))
        parser = _ElementParser(sdata, base_config={"column": "missing"})
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = parser.parse_resolved_requests(
            "cell_table", None, request, None, request
        )

        assert out is None

    def test_to_typed_config_raises_for_unsupported_element_type(self):
        """Unsupported element types cannot be converted to typed configs."""
        parser = self._get_test_parser()

        with pytest.raises(ValueError, match=r"Unsupported element type"):
            parser.to_typed_element(
                "unknown", "unknown", ElementRequest(element_type="unknown")
            )


class TestValidateTableNameConsistency:
    """Tests for table-name consistency validation."""

    def test_validate_table_name_consistency_returns_single_table(self):
        """A shared table_name is returned from all target configs."""
        out = _validate_table_name_consistency(
            {
                "phenotype": TargetConfig("phenotype", table_name="cells"),
                "response": TargetConfig("response", table_name="cells"),
            }
        )

        assert out == "cells"

    def test_validate_table_name_consistency_allows_unspecified_tables(self):
        """Missing table_name values do not force a table selection."""
        out = _validate_table_name_consistency(
            {"phenotype": TargetConfig("phenotype")}
        )

        assert out is None

    def test_validate_table_name_consistency_rejects_multiple_tables(self):
        """Target configs must not reference multiple table names."""
        with pytest.raises(ValueError, match=r"multiple table names"):
            _validate_table_name_consistency(
                {
                    "phenotype": TargetConfig("phenotype", table_name="cells"),
                    "response": TargetConfig("response", table_name="other"),
                }
            )
