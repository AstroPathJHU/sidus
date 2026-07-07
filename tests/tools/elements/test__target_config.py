"""Tests for tools.elements._target_config."""

# pylint: disable=protected-access

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
    QueryOperator,
)


class TestQueryConfig:
    """Tests for `QueryConfig` normalization helpers."""

    def test_from_value_none(self):
        """None normalizes to a QueryConfig with value=None."""
        config = QueryConfig.from_inputs(field="phenotype")
        assert isinstance(config, QueryConfig)
        assert config.value is None

    def test_from_value_sequence(self):
        """Sequences normalize to a list stored in vals."""
        config = QueryConfig.from_inputs(
            field="phenotype", value=["CD8", "Treg"]
        )
        assert config.value == ["CD8", "Treg"]

    def test_mapping_known_and_kwargs_keys(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        value = {
            "value": ["CD8", "Treg"],
            "layer_name": "raw",
            "var_column": "phenotype",
            "table_name": "cell_table",
            "unknown": 123,
        }
        config = QueryConfig.from_inputs(field="phenotype", value=value)
        #
        assert config.value == ["CD8", "Treg"]
        assert config.layer_name == "raw"
        assert config.var_column == "phenotype"
        assert config.table_name == "cell_table"
        assert config.kwargs == {"unknown": 123}

    def test_input_fields_and_kwargs_keys(self):
        """Direct input fields populate known fields and kwargs."""
        config = QueryConfig(
            field="phenotype",
            value=["CD8", "Treg"],
            layer_name="raw",
            var_column="phenotype",
            table_name="cell_table",
            kwargs={"unknown": 123},
        )
        assert config.value == ["CD8", "Treg"]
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
        config = QueryConfig.from_inputs(field="phenotype", value=value)
        assert config.field == "phenotype"
        assert config.value == ["CD8", "Treg"]
        assert config.layer_name == "raw"

    def test_mapping_vals_and_key_alias_must_match(self):
        """Conflicting vals via alias raises a clear error."""
        value = {"value": ["CD8"], "phenotype": ["Treg"]}
        with pytest.raises(ValueError, match=r"received both"):
            QueryConfig.from_inputs(field="phenotype", value=value)

        value = {"value": ["CD8"], "phenotype": ["CD8"]}
        config = QueryConfig.from_inputs(field="phenotype", value=value)
        assert config.value == ["CD8"]

    def test_to_dict_drops_none_fields_and_keeps_kwargs(self):
        """to_dict omits None fields and merges in kwargs keys."""
        config = QueryConfig(field="phenotype", value=None, kwargs={"x": 1})
        assert config.to_dict() == {
            "field": "phenotype",
            "include": True,
            "operator": QueryOperator.EQ,
            "x": 1,
        }

        config = QueryConfig(
            field="phenotype", value=["a"], layer_name="raw", kwargs={"x": 1}
        )
        out = config.to_dict()
        assert out["field"] == "phenotype"
        assert out["value"] == ["a"]
        assert out["layer_name"] == "raw"
        assert out["x"] == 1

    def test_from_value_scalar(self):
        """Scalar target values are stored directly as vals."""
        config = QueryConfig.from_inputs(field="phenotype", value=True)

        assert config.value is True

    def test_str_includes_non_empty_fields(self):
        """String conversion includes visible QueryConfig fields."""
        config = QueryConfig.from_inputs(
            field="phenotype", value={"value": "CD8", "layer_name": "raw"}
        )

        out = str(config)

        assert "QueryConfig" in out
        assert "field='phenotype'" in out
        assert "value='CD8'" in out

    def test_get_table_target_keys_resolves_obs_column(self):
        """get_table_target_keys resolves existing AnnData table columns."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        assert (
            QueryConfig(field="phenotype").get_table_target_keys("test", table)
            == "obs"
        )


class TestQueryConfigSet:
    """Tests for `QueryConfigSet` normalization helpers."""

    def test_normalize_one_string(self):
        """A string target becomes a single QueryConfig with value=None."""
        out = QueryConfigSet.parse("phenotype", name="groups")
        assert list(out.keys) == ["phenotype"]
        assert isinstance(out.queries["phenotype"], QueryConfig)
        assert out.queries["phenotype"].field == "phenotype"
        assert out.queries["phenotype"].value is None

    def test_normalize_one_mapping_values(self):
        """A mapping maps each key to a QueryConfig from its value."""
        out = QueryConfigSet.parse(
            {"phenotype": ["CD8", "Treg"]},
            name="groups",
        )
        assert out.queries["phenotype"].value == ["CD8", "Treg"]

    def test_normalize_one_invalid_type(self):
        """Invalid target configs raise TypeError with a helpful message."""
        with pytest.raises(TypeError, match="entries must be None, a string"):
            QueryConfigSet.parse(123, name="groups")


class TestQueryConfigNormalizer:
    """Tests for `QueryConfigNormalizer` field normalization."""

    def test_normalize_none(self):
        """None normalizes to an empty dict."""
        assert not QueryConfigNormalizer.normalize(None, name="groups")

    def test_normalize_lists(self):
        """List input is allowed."""
        out = QueryConfigNormalizer.normalize(
            ["phenotype", {"response": None}], name="groups"
        )
        assert list(out.keys()) == ["groups_0", "groups_1"]
        assert "phenotype" in out["groups_0"].keys
        assert "response" in out["groups_1"].keys

    def test_normalize_mapping(self):
        """Mapping input is normalized into numbered QueryConfigs."""
        out = QueryConfigNormalizer.normalize(
            {
                "phenotype": ["CD8", "Treg"],
                "response": [1, 2, 3],
                "other": None,
            },
            name="groups",
        )
        assert list(out.keys()) == ["groups_0"]
        assert out["groups_0"].keys == (
            "phenotype",
            "response",
            "other",
        )
        assert out["groups_0"].queries["phenotype"].value == ["CD8", "Treg"]
        assert out["groups_0"].queries["response"].value == [1, 2, 3]
        assert out["groups_0"].queries["other"].value is None

    def test_normalize_rejects_invalid_outer_type(self):
        """Invalid outer target configs raise TypeError."""
        with pytest.raises(TypeError, match=r"must be None"):
            QueryConfigNormalizer.normalize(123, name="groups")

    def test_normalize_rejects_invalid_list_entries(self):
        """Invalid list entries raise TypeError."""
        with pytest.raises(TypeError, match=r"entries must be strings"):
            QueryConfigNormalizer.normalize([123], name="groups")

    def test_normalize_fields(self):
        """normalize_fields normalizes the configured fields in-place."""
        in_dict = {
            "column": {"phenotype": ["CD8", "Treg"]},
            "groups": {"response": [1, 2, 3], "other": None},
            "table": "cell_table",
        }
        out = QueryConfigNormalizer.from_fields(in_dict)
        assert out.base_config["table"] == "cell_table"
        assert list(out.column.keys()) == ["column_0"]
        assert out.column["column_0"].queries["phenotype"].value == [
            "CD8",
            "Treg",
        ]
        assert out.groups["groups_0"].queries["response"].value == [1, 2, 3]

    def test_get_table_target_configs(self):
        """get_table_target_configs returns truthy when columns exist."""
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        table.obs["response"] = [1, 2, 3]

        out = QueryConfigNormalizer.from_fields({"column": "phenotype"})
        out.flatten(element_id="test", table=table)
        assert "phenotype" in out.column
        assert out.column["phenotype"].value is None
        #
        bad = QueryConfigNormalizer.from_fields({"column": "missing"})
        bad.flatten(element_id="test", table=table)
        assert not bad.column
        #
        bad = QueryConfigNormalizer()
        bad.flatten(element_id="test", table=table)
        assert not bad.column

    def test_get_table_target_fields_filters_each_field(self):
        """get_table_target_fields keeps only resolvable target fields."""
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])

        config = QueryConfigNormalizer.from_fields(
            {
                "column": "phenotype",
                "groups": "missing",
                "table": "cell_table",
            }
        )

        config.flatten(element_id="cell_table", table=table)
        # pylint: disable=no-member
        column_name = list(config.column.keys())
        assert list(column_name) == ["phenotype"]
        #
        assert isinstance(config.column, dict)
        column = dict(config.column)
        assert column["phenotype"].field == "phenotype"
        assert not config.groups
        assert config.base_config["table"] == "cell_table"

    def test_flatten_removes_numbered_keys(self):
        """Flatten removes numbered wrappers around QueryConfig values."""
        normalized = QueryConfigNormalizer.normalize("phenotype", name="column")

        out = QueryConfigNormalizer._flatten_one_query(
            normalized, name="column"
        )

        assert list(out) == ["phenotype"]
        assert isinstance(out["phenotype"], QueryConfig)
        assert "column_0" not in out
