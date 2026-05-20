"""
Tests for base elements in the resolver module.
"""

from anndata import AnnData
import numpy as np
import pandas as pd
import pytest

from sidus.tools.sdata_utils._elements import (
    TargetConfig,
    TargetConfigNormalizer,
    SpatialContext,
)
from sidus.tools.sdata_utils._utils import BBox


class TestTargetConfig:
    """Tests for `TargetConfig` normalization helpers."""

    def test_from_value_none(self):
        """None normalizes to a TargetConfig with vals=None."""
        config = TargetConfig(key="phenotype")
        assert isinstance(config, TargetConfig)
        assert config.vals is None

    def test_from_value_sequence(self):
        """Sequences normalize to a list stored in vals."""
        config = TargetConfig(key="phenotype", vals=["CD8", "Treg"])
        assert config.vals == ["CD8", "Treg"]

    def test_mapping_known_and_kwargs_keys(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        value = {
            "vals": ["CD8", "Treg"],
            "layer_name": "raw",
            "var_column": "phenotype",
            "table_name": "cell_table",
            "unknown": 123,
        }
        config = TargetConfig(key="phenotype", **value)
        #
        assert config.vals == ["CD8", "Treg"]
        assert config.layer_name == "raw"
        assert config.var_column == "phenotype"
        assert config.table_name == "cell_table"
        assert config.kwargs == {"unknown": 123}

    def test_input_fields_and_kwargs_keys(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        config = TargetConfig(
            key="phenotype",
            vals=["CD8", "Treg"],
            layer_name="raw",
            var_column="phenotype",
            table_name="cell_table",
            unknown=123,
        )
        assert config.vals == ["CD8", "Treg"]
        assert config.layer_name == "raw"
        assert config.var_column == "phenotype"
        assert config.table_name == "cell_table"
        assert config.kwargs == {"unknown": 123}

    def test_mapping_allows_vals_in_key_field(self):
        """A mapping may provide vals under the target key itself."""
        value = {
            "phenotype": ["CD8", "Treg"],
            "layer_name": "raw",
        }
        config = TargetConfig(key="phenotype", **value)
        assert config.key == "phenotype"
        assert config.vals == ["CD8", "Treg"]
        assert config.layer_name == "raw"

    def test_mapping_vals_and_key_alias_must_match(self):
        """Conflicting vals via alias raises a clear error."""
        value = {"vals": ["CD8"], "phenotype": ["Treg"]}
        with pytest.raises(ValueError, match=r"received both"):
            TargetConfig(key="phenotype", **value)

        value = {"vals": ["CD8"], "phenotype": ["CD8"]}
        config = TargetConfig(key="phenotype", **value)
        assert config.vals == ["CD8"]

    def test_to_dict_drops_none_fields_and_keeps_kwargs(self):
        """to_dict omits None fields and merges in kwargs keys."""
        config = TargetConfig(key="phenotype", vals=None, kwargs={"x": 1})
        assert config.to_dict() == {"key": "phenotype", "x": 1}

        config = TargetConfig(
            key="phenotype", vals=["a"], layer_name="raw", kwargs={"x": 1}
        )
        out = config.to_dict()
        assert out["key"] == "phenotype"
        assert out["vals"] == ["a"]
        assert out["layer_name"] == "raw"
        assert out["x"] == 1

    def test_from_value_scalar(self):
        """Scalar target values are stored directly as vals."""
        config = TargetConfig(key="phenotype", vals=True)

        assert config.vals is True

    def test_str_includes_non_empty_fields(self):
        """String conversion includes visible TargetConfig fields."""
        config = TargetConfig(key="phenotype", vals="CD8", layer_name="raw")

        out = str(config)

        assert "TargetConfig" in out
        assert "key='phenotype'" in out
        assert "vals='CD8'" in out

    def test_get_table_target_keys_resolves_obs_column(self):
        """get_table_target_keys resolves existing AnnData table columns."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        assert (
            TargetConfig("phenotype").get_table_target_keys("test", table)
            == "obs"
        )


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


class TestSpatialContext:
    """Tests for `SpatialContext` normalization and validation."""

    def test_create_spatial_context(self):
        """Spatial context is created and bbox is normalized."""
        context = SpatialContext(coordinate_system="test", bbox=[0, 0, 10, 10])
        assert context.coordinate_system == "test"
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
