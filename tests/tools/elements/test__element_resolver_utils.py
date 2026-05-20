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
    ResolvedCandidate,
    ImagesElement,
    SpatialContext,
    TablesElement,
    TargetConfig,
)
from sidus.tools.elements import _element_resolver_utils as acc_utils
from sidus.tools.elements._element_resolver_utils import (
    _ElementInputParser,
    ElementRequestNormalizer,
    _ElementSelector,
    _ElementParser,
    _validate_table_name_consistency,
)
from ..._helpers_tests import _dummy_sdata

# pylint: disable=protected-access


class TestElementInputParser:
    """Tests for `_ElementInputParser` data input normalization."""

    def test_parse_input_data_creates_empty_spatialdata_when_none(self):
        """None data becomes an empty SpatialData with explicit ids kept."""
        parser = _ElementInputParser()

        data, element_ids = parser.parse_input_data(
            None, "img", None, None, None, "table", False
        )

        assert isinstance(data, SpatialData)
        assert element_ids[DataElementType.IMAGES] == "img"
        assert element_ids[DataElementType.TABLES] == "table"

    def test_parse_input_data_returns_spatialdata_with_ids(self):
        """SpatialData input passes through with explicit element ids."""
        parser = _ElementInputParser()
        sdata = SpatialData()

        data, element_ids = parser.parse_input_data(
            sdata, None, "lbl", None, None, None, False
        )

        assert data is sdata
        assert element_ids[DataElementType.LABELS] == "lbl"

    def test_parse_input_data_filters_coordinate_system(self, monkeypatch):
        """SpatialData input is filtered when a coordinate system is given."""
        parser = _ElementInputParser()
        sdata = SpatialData()
        filtered = SpatialData()

        def fake_filter(coordinate_system, filter_tables):
            assert coordinate_system == "global"
            assert filter_tables is False
            return filtered

        monkeypatch.setattr(sdata, "filter_by_coordinate_system", fake_filter)

        data, _ = parser.parse_input_data(
            sdata, None, None, None, None, None, "global"
        )

        assert data is filtered

    def test_parse_direct_element_input_registers_matching_type(
        self, monkeypatch
    ):
        """Direct elements are assigned to their matching element id slot."""
        parser = _ElementInputParser()
        data = DataArray()
        elements = ["images", "labels", "shapes", "points", "tables"]
        element_ids = {e: None for e in elements}

        monkeypatch.setattr(
            acc_utils, "_validate_transform_attrs", lambda *_: None
        )
        monkeypatch.setattr(acc_utils, "get_model", lambda _: "image2d")
        monkeypatch.setitem(
            acc_utils.SDCONST.MODEL_TO_ELEMENT_TYPE, "image2d", "images"
        )

        sdata, out = parser._parse_direct_element_input(
            data, element_ids, False
        )

        assert isinstance(sdata, SpatialData)
        assert out["images"] is data

    def test_parse_direct_element_input_rejects_duplicate_id(self, monkeypatch):
        """Direct elements cannot also receive an id for the same type."""
        parser = _ElementInputParser()
        elements = ["images", "labels", "shapes", "points", "tables"]
        element_ids = {e: None for e in elements}
        element_ids["images"] = "existing"

        monkeypatch.setattr(
            acc_utils, "_validate_transform_attrs", lambda *_: None
        )
        monkeypatch.setattr(acc_utils, "get_model", lambda _: "image2d")
        monkeypatch.setitem(
            acc_utils.SDCONST.MODEL_TO_ELEMENT_TYPE, "image2d", "images"
        )

        with pytest.raises(ValueError, match=r"element id was also provided"):
            parser._parse_direct_element_input(DataArray(), element_ids, False)

    def test_parse_direct_element_input_rejects_unsupported_type(self):
        """Unsupported direct element objects raise TypeError."""
        parser = _ElementInputParser()
        elements = ["images", "labels", "shapes", "points", "tables"]
        element_ids = {e: None for e in elements}

        with pytest.raises(
            TypeError, match=r"Expected data to be a SpatialData"
        ):
            parser._parse_direct_element_input(object(), element_ids, False)


class TestElementRequestNormalizerNormalize:
    """Tests for `_ElementRequestNormalizer.normalize` behavior."""

    @pytest.mark.parametrize("value", [None, {}, {None: {}}])
    def test_should_normalize_none_dict_when_none_samples(self, value):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        out = nrm.normalize(value, element_type=None)
        if value == {}:
            assert not out
        else:
            assert out == [ElementRequest()]

    def test_should_normalize_scalar_when_string(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        out = nrm.normalize("cells", "tables")
        assert out == [
            ElementRequest(name=None, element_id="cells", element_type="tables")
        ]

    def test_should_normalize_scalar_when_int(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        out = nrm.normalize(1, "tables")
        assert out == [
            ElementRequest(name=None, element_id="1", element_type="tables")
        ]

    def test_should_normalize_sequence_when_list(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), coordinate_system=False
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
            sdata=SpatialData(), coordinate_system=False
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
            sdata=SpatialData(), coordinate_system=False
        )

        assert nrm.normalize({"cells": None}, "tables") == [
            ElementRequest(
                name="cells", element_id="cells", element_type="tables"
            )
        ]

    def test_should_raise_when_mapping_value_is_invalid(self):
        """Invalid mapping values raise TypeError with key context."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        with pytest.raises(TypeError, match=r"for key 'cells'"):
            nrm.normalize({"cells": 1.5}, "tables")

    def test_should_raise_when_sequence_entry_is_invalid(self):
        """Invalid sequence entries raise TypeError with element type."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), coordinate_system=False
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
            sdata=SpatialData(), coordinate_system=False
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
            sdata=SpatialData(), coordinate_system=False
        )

        with pytest.raises(ValueError, match=r"must have a sampleid"):
            nrm.normalize_samples([{"elements": "cells"}])

    def test_normalize_elements_filters_to_active_element_type(self):
        """normalize_elements ignores ids for inactive element types."""
        nrm = ElementRequestNormalizer(
            sdata=SpatialData(), element_type="images", coordinate_system=False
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
        nrm = ElementRequestNormalizer(sdata=sdata, coordinate_system=False)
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
        nrm = ElementRequestNormalizer(sdata=sdata, coordinate_system=False)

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


class TestElementRequestSet:
    """Tests for request-set lifecycle helpers and merge behavior."""

    def test_should_extend_request_sets_when_additional_requests_are_added(
        self,
    ):
        """
        Extending request sets should merge sample_base and append requests.
        """
        first = ElementRequestSet(
            sample_base={"sampleA": {"foo": "one"}},
            sample_requests=[ElementRequest(sampleid="sampleA")],
            element_requests=[ElementRequest(element_type="images")],
            base_config={"scale": 1},
        )
        second = ElementRequestSet(
            sample_base={"sampleA": {"foo": "two", "bar": "x"}},
            sample_requests=[ElementRequest(sampleid="sampleB")],
            element_requests=[ElementRequest(element_type="shapes")],
            base_config={"scale": 2, "bbox": (0, 1, 0, 1)},
        )

        first.extend(second)

        assert first.sample_base["sampleA"] == {"foo": "two", "bar": "x"}
        assert len(first.sample_requests) == 2
        assert len(first.element_requests) == 2
        assert first.base_config["scale"] == 2
        assert first.base_config["bbox"] == (0, 1, 0, 1)

    def test_should_return_none_sample_scope_when_no_samples_are_requested(
        self,
    ):
        """Empty request sets should resolve in the ``None`` sample scope."""
        assert ElementRequestSet().sample_scopes() == [None]


class TestElementRequestNormalizerInputs:
    """Tests for high-level input normalization into request sets."""

    def test_should_normalize_inputs_to_request_set(self, image_cyx):
        """
        Raw inputs should normalize to SpatialData plus request set payload.
        """
        sdata = _dummy_sdata(image_cyx)
        normalizer = ElementRequestNormalizer(coordinate_system=False)

        out_sdata, request_set = normalizer.normalize_inputs(
            data=sdata,
            sampleid="test",
            images_element_id="hires_image",
            element_type=DataElementType.IMAGES,
            coordinate_system=False,
            base_config={"scale": 2},
        )

        assert out_sdata is sdata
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


class TestElementRequestSetCandidates:
    """Tests for `ElementRequestSet` request candidate expansion."""

    def test_requests_for_element_type_none_returns_request_per_element_type(
        self,
    ):
        """A sample default expands to one request per element type."""
        request_set = ElementRequestSet()
        sample_request = ElementRequest(sampleid="sampleA")
        request_set.sample_requests.append(sample_request)

        out = request_set.requests_for_sample("sampleA", None)

        assert len(out) == 5
        expected = []
        for element_type in ("images", "labels", "shapes", "points", "tables"):
            expected.append(
                ResolvedCandidate(
                    None,
                    sample_request,
                    ElementRequest(
                        element_type=element_type,
                        sampleid="sampleA",
                    ),
                )
            )
        assert out == expected

    def test_requests_for_multiple_element_types(self):
        """Global element requests replicate into the sample scope."""
        request_set = ElementRequestSet()
        element_requests = [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type=DataElementType.SHAPES,
            ),
            ElementRequest(
                name="hires",
                element_id="hires",
                element_type=DataElementType.IMAGES,
            ),
        ]
        sample_request = ElementRequest(sampleid="sampleA")
        request_set.element_requests.extend(element_requests)
        request_set.sample_requests.append(sample_request)

        out = request_set.requests_for_sample("sampleA", None)

        assert len(out) == 5
        assert out[:2] == [
            ResolvedCandidate(
                element_requests[0],
                sample_request,
                ElementRequest(
                    name="cells",
                    element_id="cells",
                    element_type=DataElementType.SHAPES,
                    sampleid="sampleA",
                ),
            ),
            ResolvedCandidate(
                element_requests[1],
                sample_request,
                ElementRequest(
                    name="hires",
                    element_id="hires",
                    element_type=DataElementType.IMAGES,
                    sampleid="sampleA",
                ),
            ),
        ]

    def test_requests_for_sample_uses_sample_default_when_no_elements(self):
        """A default sample request is retained when no elements are given."""
        request_set = ElementRequestSet()
        sample_request = ElementRequest(kwargs={"foo": "sample"})
        request_set.sample_requests.append(sample_request)

        out = request_set.requests_for_sample("sampleA", DataElementType.SHAPES)

        assert out == [
            ResolvedCandidate(
                None,
                sample_request,
                ElementRequest(
                    sampleid="sampleA",
                    element_type=DataElementType.SHAPES,
                    kwargs={"foo": "sample"},
                ),
            )
        ]

    def test_merge_requests_rejects_conflicting_sampleid(self):
        """Merged requests must match the active sample scope."""
        with pytest.raises(ValueError, match=r"requested sampleid"):
            ElementRequestSet._merge_candidate(
                sampleid="sampleA",
                name="cells",
                element_request=ElementRequest(
                    name="cells", sampleid="sampleB"
                ),
                sample_request=None,
            )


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

        assert out == ImagesElement(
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
        parser = _ElementParser(sdata, column=["phenotype", "missing"])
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
        parser = _ElementParser(sdata, column="missing")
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
