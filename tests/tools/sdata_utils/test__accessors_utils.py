"""tests for sdata_utils._accessors_utils"""

import numpy as np
from anndata import AnnData
import dask.array as da
import pandas as pd
import pytest
from spatialdata import SpatialData
from xarray import DataArray

from sidus.tools.sdata_utils import _accessors_utils as acc_utils
from sidus.tools.sdata_utils._accessors_utils import (
    _ElementInputParser,
    _ElementSelector,
    _ElementSpecResolver,
    _NamedSpecNormalizer,
    TargetSpec,
    TargetSpecNormalizer,
)

# pylint: disable=protected-access


class TestTargetSpec:
    """Tests for `TargetSpec` normalization helpers."""

    def test_from_value_targetspec_identity(self):
        """Passing a TargetSpec returns the same instance."""
        spec = TargetSpec(
            key="phenotype", vals=["a"], layer="X", extra={"foo": 1}
        )
        out = TargetSpec.from_value("phenotype", spec)
        assert out is spec

    def test_from_value_none(self):
        """None normalizes to a TargetSpec with vals=None."""
        spec = TargetSpec.from_value(key="phenotype", value=None)
        assert isinstance(spec, TargetSpec)
        assert spec.vals is None

    def test_from_value_sequence(self):
        """Sequences normalize to a list stored in vals."""
        spec = TargetSpec.from_value(key="phenotype", value=("CD8", "Treg"))
        assert spec.vals == ["CD8", "Treg"]

    def test_from_value_mapping_known_and_extra_keys(self):
        """Mappings populate known fields and store unknown keys in extra."""
        spec = TargetSpec.from_value(
            key="phenotype",
            value={
                "vals": ["CD8", "Treg"],
                "layer": "raw",
                "var_column": "phenotype",
                "table_name": "cell_table",
                "unknown": 123,
            },
        )
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer == "raw"
        assert spec.var_column == "phenotype"
        assert spec.table_name == "cell_table"
        assert spec.extra == {"unknown": 123}

    def test_from_value_mapping_allows_vals_in_key_field(self):
        """A mapping may provide vals under the target key itself."""
        spec = TargetSpec.from_value(
            key="phenotype",
            value={
                "phenotype": ["CD8", "Treg"],
                "layer": "raw",
            },
        )
        assert spec.key == "phenotype"
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer == "raw"

    def test_from_value_mapping_vals_and_key_alias_must_match(self):
        """Conflicting vals via alias raises a clear error."""
        with pytest.raises(ValueError, match=r"received both"):
            TargetSpec.from_value(
                key="phenotype",
                value={"vals": ["CD8"], "phenotype": ["Treg"]},
            )

        spec = TargetSpec.from_value(
            key="phenotype",
            value={"vals": ["CD8"], "phenotype": ["CD8"]},
        )
        assert spec.vals == ["CD8"]

    def test_from_value_mapping_custom_vals_key(self):
        """vals_key controls which mapping key is treated as vals."""
        spec = TargetSpec.from_value(
            key="phenotype",
            value={"values": "CD8", "layer": "raw"},
            vals_key="values",
        )
        assert spec.vals == "CD8"
        assert spec.layer == "raw"

    def test_to_dict_drops_none_fields_and_keeps_extra(self):
        """to_dict omits None fields and merges in extra keys."""
        spec = TargetSpec(key="phenotype", vals=None, extra={"x": 1})
        assert spec.to_dict() == {"key": "phenotype", "x": 1}

        spec = TargetSpec(
            key="phenotype", vals=["a"], layer="raw", extra={"x": 1}
        )
        out = spec.to_dict(vals_key="values")
        assert out["key"] == "phenotype"
        assert out["values"] == ["a"]
        assert out["layer"] == "raw"
        assert out["x"] == 1

    def test_from_value_targetspec_requires_matching_key(self):
        """TargetSpec inputs with the wrong key raise ValueError."""
        spec = TargetSpec(key="response")

        with pytest.raises(ValueError, match=r"expected key 'phenotype'"):
            TargetSpec.from_value("phenotype", spec)

    def test_from_value_scalar(self):
        """Scalar target values are stored directly as vals."""
        spec = TargetSpec.from_value(key="phenotype", value=True)

        assert spec.vals is True

    def test_str_includes_non_empty_fields(self):
        """String conversion includes visible TargetSpec fields."""
        spec = TargetSpec(key="phenotype", vals="CD8", layer="raw")

        out = str(spec)

        assert "TargetSpec" in out
        assert "key='phenotype'" in out
        assert "vals='CD8'" in out

    def test_get_data_key_resolves_obs_column(self):
        """get_data_key resolves existing AnnData table columns."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        assert TargetSpec("phenotype").get_data_key(table) == "obs"


class TestTargetSpecNormalizer:
    """Tests for `TargetSpecNormalizer` field normalization."""

    def test_normalize_one_string(self):
        """A string target becomes a single TargetSpec with vals=None."""
        nrm = TargetSpecNormalizer()
        out = nrm.normalize_one("phenotype", name="groups")
        assert list(out.keys()) == ["phenotype"]
        assert isinstance(out["phenotype"], TargetSpec)
        assert out["phenotype"].key == "phenotype"
        assert out["phenotype"].vals is None

    def test_normalize_one_mapping_values(self):
        """A mapping maps each key to a TargetSpec from its value."""
        nrm = TargetSpecNormalizer()
        out = nrm.normalize_one(
            {"phenotype": ["CD8", "Treg"]},
            name="groups",
        )
        assert out["phenotype"].vals == ["CD8", "Treg"]

    def test_normalize_one_invalid_type(self):
        """Invalid target specs raise TypeError with a helpful message."""
        nrm = TargetSpecNormalizer()
        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize_one(123, name="groups")
        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize_one(["phenotype"], name="groups")

    def test_normalize_none(self):
        """None normalizes to an empty dict."""
        nrm = TargetSpecNormalizer()
        assert not nrm.normalize(None, name="groups")

    def test_normalize_list_requires_allow_list(self):
        """List input is rejected unless allow_list is enabled."""
        nrm = TargetSpecNormalizer()
        with pytest.raises(TypeError, match=r"does not accept list"):
            nrm.normalize(["phenotype"], name="groups")

        nrm = TargetSpecNormalizer(allow_list=True)
        out = nrm.normalize(["phenotype", {"response": None}], name="groups")
        assert list(out.keys()) == ["groups_0", "groups_1"]
        assert "phenotype" in out["groups_0"]
        assert "response" in out["groups_1"]

    def test_normalize_mapping(self):
        """Mapping input is normalized into numbered TargetSpecs."""
        nrm = TargetSpecNormalizer()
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
        """Invalid outer target specs raise TypeError."""
        nrm = TargetSpecNormalizer()

        with pytest.raises(TypeError, match=r"must be None"):
            nrm.normalize(123, name="groups")

    def test_normalize_rejects_invalid_list_entries(self):
        """Invalid list entries raise TypeError even when lists are allowed."""
        nrm = TargetSpecNormalizer(allow_list=True)

        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize([123], name="groups")

    def test_normalize_fields(self):
        """normalize_fields normalizes the configured fields in-place."""
        nrm = TargetSpecNormalizer()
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

    def test_table_has_target_keys(self):
        """table_has_target_keys returns truthy when columns exist."""

        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        table.obs["response"] = [1, 2, 3]

        nrm = TargetSpecNormalizer()
        column = nrm.normalize("phenotype", name="column")
        groups = nrm.normalize("response", name="groups")
        assert nrm.table_has_target_keys(table, column, groups)

        bad = nrm.normalize("missing", name="column")
        assert not nrm.table_has_target_keys(table, bad, None)

        assert nrm.table_has_target_keys(table, {}, {})

    def test_table_has_target_keys_checks_groups(self):
        """Missing group keys also make table compatibility fail."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        nrm = TargetSpecNormalizer()
        column = nrm.normalize("phenotype", name="column")
        groups = nrm.normalize("missing", name="groups")

        assert not nrm.table_has_target_keys(table, column, groups)

    def test_target_attr_extracts_names_and_values(self):
        """target_attr extracts names and TargetSpec attributes."""
        nrm = TargetSpecNormalizer(allow_list=True)
        spec = nrm.normalize(
            [
                {"phenotype": ["CD8", "Treg"]},
                {"response": "CD8"},
            ],
            name="groups",
        )

        assert nrm.target_attr(spec, attr="names") == [
            "phenotype",
            "response",
        ]
        assert nrm.target_attr(spec, attr="vals") == [
            ["CD8", "Treg"],
            "CD8",
        ]
        assert nrm.target_attr({}) is None

    def test_target_attr_reduces_flattened_list_values(self):
        """target_attr can reduce a single list-valued TargetSpec attr."""
        nrm = TargetSpecNormalizer()
        spec = nrm.normalize(
            {"phenotype": ["CD8", "Treg", "CD8"]}, name="groups"
        )

        assert nrm.target_attr(spec, attr="vals", reduce=True) == [
            "CD8",
            "Treg",
        ]

    def test_base_spec_drops_empty(self):
        """base_spec drops empty normalized fields."""
        nrm = TargetSpecNormalizer()
        assert nrm.base_spec() == {}

        out = nrm.base_spec(column="phenotype")
        assert list(out.keys()) == ["column"]
        assert "column_0" in out["column"]

    def test_base_spec_keeps_non_empty_kwargs(self):
        """base_spec keeps non-empty extra keyword values only."""
        nrm = TargetSpecNormalizer()

        out = nrm.base_spec(table="cell_table", optional=None, empty=[])

        assert out == {"table": "cell_table"}

    def test_flatten_removes_numbered_keys(self):
        """flatten removes numbered wrappers around TargetSpec values."""
        nrm = TargetSpecNormalizer()
        normalized = nrm.normalize("phenotype", name="column")
        normalized["other_0"] = {"ignored": TargetSpec("ignored")}

        out = nrm.flatten(normalized, name="column")

        assert list(out) == ["phenotype"]
        assert isinstance(out["phenotype"], TargetSpec)

    def test_flatten_raises_when_values_are_not_target_specs(self):
        """flatten rejects malformed normalized target mappings."""
        nrm = TargetSpecNormalizer()

        with pytest.raises(TypeError, match=r"Expected TargetSpec"):
            nrm.flatten({"column_0": {"phenotype": {}}}, name="column")

    def test_flatten_fields_flattens_configured_fields(self):
        """flatten_fields flattens normalized fields in broader specs."""
        nrm = TargetSpecNormalizer()
        spec = nrm.normalize_fields(
            {"column": "phenotype", "groups": "response", "table": "cells"}
        )

        out = nrm.flatten_fields(spec)

        assert list(out["column"]) == ["phenotype"]
        assert list(out["groups"]) == ["response"]
        assert out["table"] == "cells"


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
        data = object()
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
            parser._parse_direct_element_input(object(), element_ids, False)

    def test_parse_direct_element_input_rejects_unsupported_type(
        self, monkeypatch
    ):
        """Unsupported direct element objects raise TypeError."""
        parser = _ElementInputParser()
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
        monkeypatch.setattr(acc_utils, "get_model", lambda _: "unsupported")

        with pytest.raises(TypeError, match=r"compatible SpatialData element"):
            parser._parse_direct_element_input(object(), element_ids, False)


class TestNamedSpecNormalizer:
    """Tests for `_NamedSpecNormalizer` input and registration behavior."""

    def test_should_normalize_none_when_none(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", None)
        assert not out

        out = nrm.normalize("tables", {})
        assert not out

        out = nrm.normalize("tables", [None])
        assert not out

        out = nrm.normalize("tables", {None: {}})
        assert out == {None: {}}

    def test_should_normalize_none_dict_when_none_samples(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("samples", None)
        assert out == {None: {}}

        out = nrm.normalize("samples", [None])
        assert out == {None: {}}

        out = nrm.normalize("samples", {None: {}})
        assert out == {None: {}}

        out = nrm.normalize("samples", {})
        assert out == {None: {}}

    def test_should_normalize_scalar_when_string(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", "cells")
        assert out == {"cells": {}}

    def test_should_normalize_scalar_when_int(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", 1)
        assert out == {"1": {}}

    def test_should_normalize_sequence_when_list(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", [1, 2])
        assert out == {"1": {}, "2": {}}

    def test_should_normalize_mapping_fields_when_spec_mapping(self):
        """Mapping values are normalized through TargetSpecNormalizer fields."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize(
            "tables", {"cells": {"column": "phenotype", "groups": "response"}}
        )
        assert "cells" in out
        assert "column" in out["cells"]
        assert "groups" in out["cells"]
        assert "column_0" in out["cells"]["column"]
        assert "groups_0" in out["cells"]["groups"]
        assert isinstance(
            out["cells"]["column"]["column_0"]["phenotype"], TargetSpec
        )

    @pytest.mark.parametrize(
        ("element_type", "value", "expected"),
        [
            ("tables", AnnData(np.zeros((1, 1))), True),
            ("images", DataArray(da.zeros((2, 2)), dims=("y", "x")), True),
            ("labels", DataArray(da.zeros((2, 2)), dims=("y", "x")), True),
            ("samples", AnnData(np.zeros((1, 1))), False),
            ("tables", "cells", False),
            ("images", None, False),
        ],
    )
    def test_is_direct_element_identifies_supported_values(
        self, element_type, value, expected
    ):
        """is_direct_element detects direct elements by element type."""
        out = _NamedSpecNormalizer.is_direct_element(
            element_type, value, coordinate_system=False
        )

        assert out is expected

    def test_direct_element_key_formats_registered_and_unregistered_keys(self):
        """Direct element keys depend on sampleid and registration mode."""
        assert (
            _NamedSpecNormalizer._direct_element_key("images", "0", "sampleA")
            == "sampleA_images_0"
        )
        assert (
            _NamedSpecNormalizer._direct_element_key(
                "images", "images_0", "sampleA"
            )
            == "sampleA_images_0"
        )
        assert (
            _NamedSpecNormalizer._direct_element_key(
                "images", "0", None, register=True
            )
            == "images_0"
        )
        assert (
            _NamedSpecNormalizer._direct_element_key(
                "images", "0", None, register=False
            )
            == "None_images_0"
        )

    def test_should_normalize_none_when_sample_specs_are_registered(self):
        """None values return a placeholder when sample specs are provided."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("images", None, sample_specs={})

        assert out == {None: {}}

    def test_should_register_direct_mapping_value_in_sample_specs(self):
        """Direct mapping values can register nested sample specs."""
        sdata = SpatialData()
        sample_specs = {}
        nrm = _NamedSpecNormalizer(sdata=sdata, coordinate_system=False)

        out = nrm.normalize(
            "images",
            {"custom": DataArray(da.zeros((2, 2)), dims=("y", "x"))},
            sampleid="sampleA",
            sample_specs=sample_specs,
        )

        assert out == {}
        assert "sampleA_images_custom" in sdata
        assert sample_specs == {
            "sampleA_images_custom": {"images": {"sampleA_images_custom": {}}}
        }

    def test_should_register_direct_sequence_value_in_sample_specs(self):
        """Direct sequence values can register nested sample specs."""
        sdata = SpatialData()
        sample_specs = {}
        nrm = _NamedSpecNormalizer(sdata=sdata, coordinate_system=False)

        out = nrm.normalize(
            "images",
            [DataArray(da.zeros((2, 2)), dims=("y", "x"))],
            sampleid="sampleA",
            sample_specs=sample_specs,
        )

        assert out == {}
        assert "sampleA_images_0" in sdata
        assert sample_specs == {
            "sampleA_images_0": {"images": {"sampleA_images_0": {}}}
        }

    def test_should_normalize_mapping_none_value(self):
        """Mapping entries with None normalize to empty specs."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        assert nrm.normalize("tables", {"cells": None}) == {"cells": {}}

    def test_should_raise_when_mapping_value_is_invalid(self):
        """Invalid mapping values raise TypeError with key context."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        with pytest.raises(TypeError, match=r"for key 'cells'"):
            nrm.normalize("tables", {"cells": 1.5})

    def test_should_raise_when_sequence_entry_is_invalid(self):
        """Invalid sequence entries raise TypeError with element type."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        with pytest.raises(TypeError, match=r"sequence entries"):
            nrm.normalize("tables", [object()])

    def test_should_raise_when_value_type_is_invalid(self):
        """Invalid top-level values raise TypeError."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        with pytest.raises(TypeError, match=r"must be None"):
            nrm.normalize("tables", 1.5)

    def test_should_register_direct_element_when_value_is_dataarray(self):
        """Direct image input is registered on sdata with generated key."""
        sdata = SpatialData()
        nrm = _NamedSpecNormalizer(sdata=sdata, coordinate_system=False)

        out = nrm.normalize(
            "images",
            DataArray(da.zeros((2, 2)), dims=("y", "x")),
            sampleid="sampleA",
        )

        assert list(out.keys()) == ["sampleA_images_0"]
        assert "sampleA_images_0" in sdata

    def test_should_raise_when_direct_element_key_already_exists(self):
        """Duplicate generated direct element keys raise ValueError."""
        sdata = SpatialData()
        nrm = _NamedSpecNormalizer(sdata=sdata, coordinate_system=False)

        nrm.normalize(
            "images",
            DataArray(da.zeros((2, 2)), dims=("y", "x")),
            sampleid="sampleA",
        )

        with pytest.raises(ValueError, match=r"already exists"):
            nrm.normalize(
                "images",
                DataArray(da.ones((2, 2)), dims=("y", "x")),
                sampleid="sampleA",
            )


class TestElementSpecResolver:
    """Tests for `_ElementSpecResolver` precedence handling."""

    def test_merge_specs_skips_none_and_other_element_type_keys(self):
        """merge_specs ignores None values and unrelated element ids."""
        out = _ElementSpecResolver.merge_specs(
            {"column": "base", "labels": "bad", "keep": None},
            {"column": "sample", "groups": "grp", "images": "img"},
            element_type="images",
        )

        assert out == {"column": "sample", "groups": "grp", "images": "img"}

    def test_split_sample_spec_normalizes_nested_element_specs(self):
        """split_sample_spec separates sample and nested element settings."""
        sample_base, nested = _ElementSpecResolver.split_sample_spec(
            "images",
            "sampleA",
            {
                "column": "sample_col",
                "images": {"image": {"groups": "phenotype"}},
            },
        )

        assert sample_base == {"column": "sample_col"}
        assert "image" in nested
        assert "groups_0" in nested["image"]["groups"]

    def test_resolve_sample_spec_merges_by_precedence(self):
        """
        resolve_sample_spec merges base, sample, element, and nested specs.
        """
        resolver = _ElementSpecResolver()

        sample_spec, element_specs = resolver.resolve_sample_spec(
            "images",
            "sampleA",
            base={"column": "base", "groups": "base_group"},
            sample_spec={
                "column": "sample",
                "images": {"image": {"groups": "nested", "labels": "ignored"}},
            },
            element_specs={"image": {"groups": "element", "extra": 1}},
        )

        assert sample_spec == {"column": "sample", "groups": "base_group"}
        assert element_specs["image"]["extra"] == 1
        groups = element_specs["image"]["groups"]
        assert groups["groups_0"]["nested"].key == "nested"

    def test_resolve_sample_spec_uses_nested_ids_when_element_is_unspecified(
        self,
    ):
        """Nested element ids replace a placeholder element selection."""
        resolver = _ElementSpecResolver()

        _, element_specs = resolver.resolve_sample_spec(
            "images",
            "sampleA",
            base={},
            sample_spec={"images": {"image": {"groups": "nested"}}},
            element_specs={None: {}},
        )

        assert list(element_specs) == ["image"]

    def test_resolve_sample_spec_keeps_element_ids_without_nested_specs(self):
        """Element selections are kept when no nested specs are present."""
        resolver = _ElementSpecResolver()

        _, element_specs = resolver.resolve_sample_spec(
            "images",
            "sampleA",
            base={},
            sample_spec={"column": "sample"},
            element_specs={"image": {"groups": "element"}},
        )

        assert element_specs == {"image": {"groups": "element"}}


class _FakeSpatialData:
    """Small object exposing SpatialData-like element collections."""

    def __init__(self):
        self.images = {}
        self.labels = {}
        self.shapes = {}
        self.points = {}
        self.tables = {}


class TestElementSelector:
    """Tests for `_ElementSelector` element lookup behavior."""

    def test_valid_element_keys_returns_existing_keys(self):
        """valid_element_keys returns keys for populated element mappings."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        selector = _ElementSelector(
            sdata, element_type="images", fallback_all=False
        )

        assert selector.valid_element_keys("images") == ["sampleA_image"]

    def test_valid_element_keys_raises_for_requested_empty_type(self):
        """Requested element types must exist in the data."""
        selector = _ElementSelector(
            _FakeSpatialData(), element_type="images", fallback_all=False
        )

        with pytest.raises(ValueError, match=r"No images elements"):
            selector.valid_element_keys("images")

    def test_valid_element_keys_returns_empty_for_unrequested_empty_type(self):
        """Unrequested empty element collections return an empty list."""
        selector = _ElementSelector(
            _FakeSpatialData(), element_type="tables", fallback_all=False
        )

        assert selector.valid_element_keys("images") == []

    def test_safe_lookup_element_uses_explicit_id(self):
        """Explicit element ids are looked up exclusively with expected one."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object()}
        selector = _ElementSelector(
            sdata, element_type="images", fallback_all=False
        )

        assert selector.safe_lookup_element("images", "image", "sampleA") == [
            "sampleA_image"
        ]

    def test_safe_lookup_element_uses_sampleid_fallback_label(self):
        """Sample-only image lookup uses the default image label."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object(), "sampleA_other": object()}
        selector = _ElementSelector(
            sdata, element_type="images", fallback_all=False
        )

        assert selector.safe_lookup_element("images", None, "sampleA") == [
            "sampleA_image"
        ]

    def test_safe_lookup_element_uses_default_label_without_sampleid(self):
        """Image lookup without ids falls back to default image labels."""
        sdata = _FakeSpatialData()
        sdata.images = {"sampleA_image": object(), "sampleB_other": object()}
        selector = _ElementSelector(
            sdata, element_type="images", fallback_all=False
        )

        assert selector.safe_lookup_element("images", None, None) == [
            "sampleA_image"
        ]

    def test_safe_lookup_element_can_fallback_to_all_keys(self):
        """Element types without default labels can return all keys."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object(), "b_shape": object()}
        selector = _ElementSelector(
            sdata, element_type="shapes", fallback_all=True
        )

        assert selector.safe_lookup_element("shapes", None, None) == [
            "a_shape",
            "b_shape",
        ]

    def test_safe_lookup_element_returns_empty_without_fallback(self):
        """Element types without default labels can return no matches."""
        sdata = _FakeSpatialData()
        sdata.shapes = {"a_shape": object()}
        selector = _ElementSelector(
            sdata, element_type="shapes", fallback_all=False
        )

        assert selector.safe_lookup_element("shapes", None, None) == []
