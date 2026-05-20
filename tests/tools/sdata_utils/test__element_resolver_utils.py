"""tests for sdata_utils._accessors_utils"""

import numpy as np
from anndata import AnnData
import dask.array as da
import pandas as pd
import pytest
from spatialdata import SpatialData
from xarray import DataArray

from sidus.tools.sdata_utils._elements import (
    ElementRequest,
    ImagesElement,
    SpatialContext,
    TablesElement,
    TargetConfig,
)
from sidus.tools.sdata_utils import _element_resolver_utils as acc_utils
from sidus.tools.sdata_utils._element_resolver_utils import (
    _ElementInputParser,
    _ElementConfigResolver,
    _ElementSelector,
    _NamedConfigNormalizer,
    _validate_table_name_consistency,
)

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
        assert element_ids["images"] == "img"
        assert element_ids["tables"] == "table"

    def test_parse_input_data_returns_spatialdata_with_ids(self):
        """SpatialData input passes through with explicit element ids."""
        parser = _ElementInputParser()
        sdata = SpatialData()

        data, element_ids = parser.parse_input_data(
            sdata, None, "lbl", None, None, None, False
        )

        assert data is sdata
        assert element_ids["labels"] == "lbl"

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
        element_ids = {
            "images": None,
            "labels": None,
            "shapes": None,
            "points": None,
            "tables": None,
        }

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
        element_ids = {
            "images": "existing",
            "labels": None,
            "shapes": None,
            "points": None,
            "tables": None,
        }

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
        element_ids = {
            "images": None,
            "labels": None,
            "shapes": None,
            "points": None,
            "tables": None,
        }

        with pytest.raises(
            TypeError, match=r"Expected data to be a SpatialData"
        ):
            parser._parse_direct_element_input(object(), element_ids, False)


class TestNamedConfigNormalizer:
    """Tests for `_NamedConfigNormalizer` input and registration behavior."""

    @pytest.mark.parametrize("value", [None, {}, {None: {}}])
    def test_should_normalize_none_dict_when_none_samples(self, value):
        """Scalar ids normalize into a name-config mapping."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        out = nrm.normalize(value, element_type=None)
        if value == {}:
            assert not out
        else:
            assert out == [ElementRequest()]

    def test_should_normalize_scalar_when_string(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        out = nrm.normalize("cells", "tables")
        assert out == [
            ElementRequest(name=None, element_id="cells", element_type="tables")
        ]

    def test_should_normalize_scalar_when_int(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        out = nrm.normalize(1, "tables")
        assert out == [
            ElementRequest(name=None, element_id="1", element_type="tables")
        ]

    def test_should_normalize_sequence_when_list(self):
        """Scalar ids normalize into a name-config mapping."""
        nrm = _NamedConfigNormalizer(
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
        nrm = _NamedConfigNormalizer(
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

    def test_normalize_samples_splits_base_and_nested_elements(self):
        """normalize_samples separates sample kwargs from element requests."""
        nrm = _NamedConfigNormalizer(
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
        assert sample_elements == {
            "sampleA": {
                "cells": ElementRequest(
                    name="cells",
                    element_id="cells",
                    element_type="shapes",
                    sampleid="sampleA",
                )
            }
        }

    def test_normalize_samples_rejects_mappings_without_sampleid(self):
        """List-style sample mapping configs must include sampleid values."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        with pytest.raises(ValueError, match=r"must have a sampleid"):
            nrm.normalize_samples([{"elements": "cells"}])

    def test_normalize_elements_filters_to_active_element_type(self):
        """normalize_elements ignores ids for inactive element types."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), element_type="images", coordinate_system=False
        )

        element_configs, element_samples = nrm.normalize_elements(
            {"images": "hires_image", "tables": "cell_table"}
        )

        assert element_configs == [
            ElementRequest(
                name=None,
                element_id="hires_image",
                element_type="images",
            )
        ]
        assert element_samples == set()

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
        out = _NamedConfigNormalizer().is_direct_element(value, expected)

        assert out == (expected is not None)

    def test_direct_element_key_formats_registered_and_unregistered_keys(self):
        """Direct element keys depend on sampleid and registration mode."""
        assert (
            _NamedConfigNormalizer._direct_element_key("images", "sampleA", "0")
            == "sampleA_images_0"
        )
        assert (
            _NamedConfigNormalizer._direct_element_key(
                "images", "sampleA", "images_0"
            )
            == "sampleA_images_0"
        )
        assert (
            _NamedConfigNormalizer._direct_element_key("images", None, "0")
            == "images_0"
        )

    def test_should_register_direct_mapping_value_in_sdata(self):
        """Direct mapping values can register nested sample configs."""
        sdata = SpatialData()
        nrm = _NamedConfigNormalizer(sdata=sdata, coordinate_system=False)

        out = nrm.normalize(
            {"custom": DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))},
            "images",
        )

        assert out == [
            ElementRequest(
                name="custom",
                element_id="images_custom",
                sampleid="images_custom",
                element_type="images",
            )
        ]
        assert "images_custom" in sdata

    def test_should_register_direct_sequence_value_in_sdata(self):
        """Direct sequence values can register nested sample configs."""
        sdata = SpatialData()
        nrm = _NamedConfigNormalizer(sdata=sdata, coordinate_system=False)

        out = nrm.normalize(
            [DataArray(da.zeros((3, 2, 2)), dims=("c", "y", "x"))],
            "images",
        )

        assert out == [
            ElementRequest(
                name="0",
                element_id="images_0",
                sampleid="images_0",
                element_type="images",
            )
        ]
        assert "images_0" in sdata

    def test_should_normalize_mapping_none_value(self):
        """Mapping entries with None normalize to empty configs."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        assert nrm.normalize({"cells": None}, "tables") == [
            ElementRequest(
                name="cells", element_id="cells", element_type="tables"
            )
        ]

    def test_should_raise_when_mapping_value_is_invalid(self):
        """Invalid mapping values raise TypeError with key context."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        with pytest.raises(TypeError, match=r"for key 'cells'"):
            nrm.normalize({"cells": 1.5}, "tables")

    def test_should_raise_when_sequence_entry_is_invalid(self):
        """Invalid sequence entries raise TypeError with element type."""
        nrm = _NamedConfigNormalizer(
            sdata=SpatialData(), coordinate_system=False
        )

        with pytest.raises(TypeError, match=r"values must be mapping"):
            nrm.normalize([object()], "tables")

    def test_should_raise_when_direct_element_key_already_exists(self):
        """Duplicate generated direct element keys raise ValueError."""
        sdata = SpatialData()
        nrm = _NamedConfigNormalizer(sdata=sdata, coordinate_system=False)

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


class TestElementConfigResolver:
    """Tests for `_ElementConfigResolver` request combination behavior."""

    def test_requests_for_element_type_none_returns_request_per_element_type(
        self,
    ):
        """Element requests with another sampleid do not apply."""
        resolver = _ElementConfigResolver(element_type=None)
        element_request = ElementRequest(
            name="cells",
            element_id="cells",
            element_type="shapes",
            sampleid="sampleB",
        )
        sample_request = ElementRequest(
            name=None,
            element_id=None,
            element_type=None,
            sampleid="sampleA",
        )

        out = resolver.requests_for_sample(
            "sampleA", [element_request], {None: sample_request}
        )
        assert len(out) == 5
        test = []
        for element_type in ("images", "labels", "shapes", "points", "tables"):
            merged_sample = ElementRequest(
                name=None,
                element_id=None,
                element_type=element_type,
                sampleid="sampleA",
            )
            test.append((None, sample_request, merged_sample))
        assert out == test

    def test_requests_for_multiple_element_types(
        self,
    ):
        """Element requests with another sampleid do not apply."""
        resolver = _ElementConfigResolver(element_type=None)
        element_request = [
            ElementRequest(
                name="cells",
                element_id="cells",
                element_type="shapes",
                sampleid=None,
            ),
            ElementRequest(
                name="hires",
                element_id="hires",
                element_type="images",
                sampleid=None,
            ),
        ]
        sample_request = ElementRequest(
            name=None,
            element_id=None,
            element_type=None,
            sampleid="sampleA",
        )

        out = resolver.requests_for_sample(
            "sampleA", element_request, {None: sample_request}
        )
        assert len(out) == 5
        #
        merged_request_1 = ElementRequest(
            name="cells",
            element_id="cells",
            element_type="shapes",
            sampleid="sampleA",
        )
        merged_request_2 = ElementRequest(
            name="hires",
            element_id="hires",
            element_type="images",
            sampleid="sampleA",
        )
        test = [
            (element_request[0], sample_request, merged_request_1),
            (element_request[1], sample_request, merged_request_2),
        ]
        for element_type in ("labels", "points", "tables"):
            merged_sample = ElementRequest(
                name=None,
                element_id=None,
                element_type=element_type,
                sampleid="sampleA",
            )
            test.append((None, sample_request, merged_sample))
        assert out[0][2] == test[0][2]
        assert out[1][2] == test[1][2]
        assert out[2][2] == test[2][2]

    def test_requests_for_sample_uses_sample_default_when_no_elements(self):
        """A default sample request is retained when no elements are given."""
        resolver = _ElementConfigResolver(element_type="shapes")
        sample_request = ElementRequest(kwargs={"foo": "sample"})

        out = resolver.requests_for_sample(
            "sampleA", [], {None: sample_request}
        )

        assert out == [
            (
                None,
                sample_request,
                ElementRequest(
                    sampleid="sampleA",
                    element_type="shapes",
                    kwargs={"foo": "sample"},
                ),
            )
        ]

    def test_requests_for_sample_skips_nonmatching_element_sample(self):
        """Element requests with another sampleid do not apply."""
        resolver = _ElementConfigResolver(element_type="shapes")
        element_request = ElementRequest(
            name="cells",
            element_id="cells",
            element_type="shapes",
            sampleid="sampleB",
        )
        sample_request = ElementRequest(
            name=None,
            element_id=None,
            element_type=None,
            sampleid="sampleA",
        )
        out = resolver.requests_for_sample(
            "sampleA", [element_request], {None: sample_request}
        )
        assert len(out) == 1
        assert out[0][0] is None
        assert out[0][1] == sample_request
        assert out[0][2] == ElementRequest(
            sampleid="sampleA", element_type="shapes"
        )

    def test_merge_requests_rejects_conflicting_sampleid(self):
        """Merged requests must match the active sample scope."""
        resolver = _ElementConfigResolver(element_type="shapes")

        with pytest.raises(ValueError, match=r"requested sampleid"):
            resolver.merge_requests(
                "cells",
                "sampleA",
                ElementRequest(name="cells", sampleid="sampleB"),
                None,
            )


class TestElementSelector:
    """Tests for `_ElementSelector` element lookup behavior."""

    def _get_test_selector(
        self, element_type="images", strict=True, with_images=False
    ):
        """Helper to create a selector with a fake SpatialData."""
        sdata = _FakeSpatialData()
        if with_images:
            sdata.images = {"sampleA_image": object()}
        return _ElementSelector(sdata, element_type=element_type, strict=strict)

    def test_merge_configs_skips_none_and_other_element_type_keys(self):
        """merge_configs ignores None values and unrelated element ids."""
        selector = self._get_test_selector()
        out = selector.merge_configs(
            {"column": "base", "labels": "bad", "keep": None},
            {"column": "sample", "groups": "grp", "images": "img"},
        )

        assert out == {
            "column": "sample",
            "labels": "bad",
            "groups": "grp",
            "images": "img",
        }

    def test_valid_element_keys_returns_existing_keys(self):
        """valid_element_keys returns keys for populated element mappings."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        selector = _ElementSelector(sdata, element_type="images")

        assert selector.valid_element_keys("images") == sdata.images

    def test_valid_element_keys_raises_for_requested_empty_type(self):
        """Requested element types must exist in the data."""
        selector = self._get_test_selector()

        with pytest.raises(ValueError, match=r"No images elements"):
            selector.valid_element_keys("images")

    def test_valid_element_keys_returns_empty_for_unrequested_empty_type(self):
        """Unrequested empty element collections return an empty list."""
        selector = self._get_test_selector(element_type="tables")

        assert not selector.valid_element_keys("images")

    @pytest.mark.parametrize(
        "element_type,element_id,sampleid",
        [
            ["images", "image", "sampleA"],
            ["images", None, "sampleA"],
            ["images", "image", None],
            ["images", None, None],
        ],
    )
    def test_safe_lookup_element_uses_explicit_id(
        self, element_type, element_id, sampleid
    ):
        """Explicit element ids are looked up exclusively with expected one."""
        selector = self._get_test_selector(
            element_type="images", with_images=True
        )

        assert selector.safe_lookup_element(
            element_type, element_id, sampleid
        ) == ["sampleA_image"]

    def test_safe_lookup_element_returns_all_keys_when_not_strict(self):
        """Element types without default labels can return all keys."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object(), "b_shape": object()}
        selector = _ElementSelector(sdata, element_type="shapes", strict=False)

        assert selector.safe_lookup_element("shapes", None, None) == [
            "a_shape",
            "b_shape",
        ]

    def test_safe_lookup_element_returns_empty_when_strict(self):
        """Element types without default labels can return no matches."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object()}
        selector = _ElementSelector(sdata, element_type="shapes", strict=True)

        assert selector.safe_lookup_element("shapes", None, None) == []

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

    def test_parse_resolved_element_requests_builds_spatial_element(
        self, image_cyx
    ):
        """Resolved non-table requests include context and merged kwargs."""
        sdata = SpatialData()
        image = image_cyx.copy()
        sdata["sampleA_image"] = image
        context = SpatialContext(bbox=(0, 2, 0, 2), coordinate_system="global")
        selector = _ElementSelector(
            sdata,
            element_type="images",
            context=context,
            base_config_kwargs={"channels": "DAPI"},
            sample_configs={"sampleA": {"scale": 1}},
        )
        request = ElementRequest(
            name="image",
            element_id="image",
            element_type="images",
            sampleid="sampleA",
        )
        sample_request = ElementRequest(kwargs={"channels": "FITC"})

        out = selector.parse_resolved_element_requests(
            "sampleA_image", "sampleA", None, sample_request, request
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
        selector = _ElementSelector(
            sdata,
            element_type="tables",
            column=["phenotype", "missing"],
        )
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = selector.parse_resolved_element_requests(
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
        selector = _ElementSelector(
            sdata, element_type="tables", column="missing"
        )
        request = ElementRequest(element_id="cell_table", element_type="tables")

        out = selector.parse_resolved_element_requests(
            "cell_table", None, request, None, request
        )

        assert out is None

    def test_to_typed_config_raises_for_unsupported_element_type(self):
        """Unsupported element types cannot be converted to typed configs."""
        selector = self._get_test_selector()

        with pytest.raises(ValueError, match=r"Unsupported element type"):
            selector.to_typed_element(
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
