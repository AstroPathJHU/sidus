"""Tests for tools.elements._query_config."""

# pylint: disable=protected-access

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sidus.shared.utils._tables import update_sidus_attrs
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
    QueryOperator,
)


class TestQueryOperator:
    """Tests for `QueryOperator` normalization helpers."""

    @pytest.mark.parametrize(
        ("raw_operator", "expected"),
        [
            ("eq", QueryOperator.EQ),
            ("IN", QueryOperator.IN),
            (QueryOperator.GT, QueryOperator.GT),
        ],
    )
    def test_operator_normalizes_when_valid_input(self, raw_operator, expected):
        """String and enum inputs normalize to query operators."""
        assert QueryOperator(raw_operator) == expected

    def test_operator_format_converts_case_when_requested(self):
        """Format specs expose lower-case and upper-case operator names."""
        assert f"{QueryOperator.BETWEEN:lower}" == "between"
        assert f"{QueryOperator.BETWEEN:upper}" == "BETWEEN"
        assert f"{QueryOperator.BETWEEN}" == "BETWEEN"

    def test_operator_raises_value_error_when_invalid_input(self):
        """Unknown operators raise with the invalid operator name."""
        with pytest.raises(ValueError, match="Invalid query operator"):
            QueryOperator("contains")


class TestQueryConfig:
    """Tests for `QueryConfig` normalization helpers."""

    def test_from_inputs_stores_none_value_when_value_omitted(self):
        """Omitted values normalize to a QueryConfig with value=None."""
        config = QueryConfig.from_inputs(field="phenotype")

        assert isinstance(config, QueryConfig)
        assert config.value is None
        assert config.operator == QueryOperator.EQ

    def test_from_inputs_stores_sequence_value(self):
        """Sequences are stored as the query value."""
        config = QueryConfig.from_inputs(
            field="phenotype", value=["CD8", "Treg"]
        )

        assert config.value == ["CD8", "Treg"]
        assert config.operator == QueryOperator.IN

    def test_from_inputs_stores_scalar_value(self):
        """Scalar target values are stored directly as value."""
        config = QueryConfig.from_inputs(field="phenotype", value=True)

        assert config.value is True
        assert config.operator == QueryOperator.EQ

    def test_from_inputs_returns_existing_query_config(self):
        """Existing QueryConfig inputs pass through unchanged."""
        config = QueryConfig(field="phenotype", value="CD8")

        out = QueryConfig.from_inputs(field="ignored", value=config)

        assert out is config

    def test_mapping_populates_known_fields_and_kwargs(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        value = {
            "value": ["CD8", "Treg"],
            "layer_name": "raw",
            "var_column": "phenotype",
            "table_name": "cell_table",
            "unknown": 123,
        }

        config = QueryConfig.from_inputs(field="phenotype", value=value)

        assert config.value == ["CD8", "Treg"]
        assert config.layer_name == "raw"
        assert config.var_column == "phenotype"
        assert config.table_name == "cell_table"
        assert config.kwargs == {"unknown": 123}

    def test_direct_input_fields_populate_known_fields_and_kwargs(self):
        """Direct constructor inputs populate known fields and kwargs."""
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

    def test_mapping_allows_value_under_field_alias(self):
        """A mapping may provide value under the target field itself."""
        value = {"phenotype": ["CD8", "Treg"], "layer_name": "raw"}

        config = QueryConfig.from_inputs(field="phenotype", value=value)

        assert config.field == "phenotype"
        assert config.value == ["CD8", "Treg"]
        assert config.layer_name == "raw"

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

    def test_to_dict_excludes_requested_keys(self):
        """to_dict can omit caller-provided field names."""
        config = QueryConfig(field="phenotype", value="CD8")

        out = config.to_dict("operator", "include")

        assert out == {"field": "phenotype", "value": "CD8"}

    def test_str_includes_non_empty_fields(self):
        """String conversion includes visible QueryConfig fields."""
        config = QueryConfig.from_inputs(
            field="phenotype", value={"value": "CD8", "layer_name": "raw"}
        )

        out = str(config)

        assert "QueryConfig" in out
        assert "field='phenotype'" in out
        assert "value='CD8'" in out

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), ("*", True), ("CD8", False)],
    )
    def test_is_noop_returns_true_when_query_is_unconstrained(
        self, value, expected
    ):
        """None and wildcard values are unconstrained queries."""
        assert QueryConfig(field="phenotype", value=value).is_noop() is expected

    def test_in_operator_wraps_scalar_value(self):
        """Explicit IN queries convert scalar values to one-item lists."""
        config = QueryConfig(field="phenotype", value="CD8", operator="in")

        assert config.operator == QueryOperator.IN
        assert config.value == ["CD8"]

    def test_get_table_target_keys_resolves_obs_column(self):
        """get_table_target_keys resolves existing AnnData obs columns."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        assert (
            QueryConfig(field="phenotype").get_table_target_keys("test", table)
            == "obs"
        )

    def test_get_table_target_keys_resolves_var_column_value(self):
        """get_table_target_keys resolves configured var column values."""
        table = AnnData(np.zeros((2, 2)))
        table.var["gene_symbol"] = ["CD8A", "FOXP3"]

        out = QueryConfig(
            field="CD8A", var_column="gene_symbol"
        ).get_table_target_keys("test", table)

        assert out == "var"

    def test_get_table_target_keys_returns_none_when_table_name_differs(self):
        """Queries constrained to another table do not resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        out = QueryConfig(
            field="phenotype", table_name="other"
        ).get_table_target_keys("test", table)

        assert out is None

    def test_get_table_target_keys_returns_none_when_dtype_differs(self):
        """Queries constrained to another datatype do not resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        update_sidus_attrs(table, datatype_key="rna", modality_key="rna")

        out = QueryConfig(
            field="phenotype", dtype="protein"
        ).get_table_target_keys("test", table)

        assert out is None

    def test_mapping_value_and_field_alias_must_match(self):
        """Conflicting value and field alias entries raise clearly."""
        with pytest.raises(ValueError, match=r"received both"):
            QueryConfig.from_inputs(
                field="phenotype",
                value={"value": ["CD8"], "phenotype": ["Treg"]},
            )

        config = QueryConfig.from_inputs(
            field="phenotype",
            value={"value": ["CD8"], "phenotype": ["CD8"]},
        )
        assert config.value == ["CD8"]

    def test_eq_operator_rejects_sequence_value(self):
        """Explicit EQ queries require scalar values."""
        with pytest.raises(ValueError, match="require a scalar value"):
            QueryConfig(field="phenotype", value=["CD8"], operator="eq")

    @pytest.mark.parametrize("operator", ["gt", "ge", "lt", "le"])
    def test_numeric_operator_rejects_non_numeric_value(self, operator):
        """Comparison queries require numeric values."""
        with pytest.raises(TypeError, match="require a numeric value"):
            QueryConfig(field="score", value="high", operator=operator)

    @pytest.mark.parametrize("value", [[1], [1, 2, 3], [1, "high"], "1,2"])
    def test_between_operator_rejects_invalid_value(self, value):
        """BETWEEN queries require exactly two numeric values."""
        with pytest.raises(ValueError, match="sequence of two"):
            QueryConfig(field="score", value=value, operator="between")

    @pytest.mark.parametrize("operator", ["bitwise_and", "bitwise_or"])
    def test_bitwise_operators_raise_not_implemented_error(self, operator):
        """Bitwise query operators are intentionally not implemented."""
        with pytest.raises(NotImplementedError, match="not implemented"):
            QueryConfig(field="flags", value=1, operator=operator)

    def test_get_table_target_keys_raises_when_strict_missing_target(self):
        """Strict lookup raises when the field is missing from the table."""
        table = AnnData(np.zeros((2, 1)))

        with pytest.raises(ValueError, match="not found"):
            QueryConfig(field="missing").get_table_target_keys(
                "test", table, strict=True
            )


class TestQueryConfigSet:
    """Tests for `QueryConfigSet` normalization helpers."""

    def test_parse_returns_existing_query_config_set(self):
        """Existing QueryConfigSet inputs pass through unchanged."""
        config_set = QueryConfigSet.parse("phenotype", name="groups")

        out = QueryConfigSet.parse(config_set, name="ignored")

        assert out is config_set

    def test_parse_normalizes_none_to_empty_queries(self):
        """None normalizes to an empty query set."""
        out = QueryConfigSet.parse(None, name="groups")

        assert not out.queries
        assert out.name == "groups"

    def test_parse_normalizes_string_to_single_query(self):
        """A string target becomes a single QueryConfig with value=None."""
        out = QueryConfigSet.parse("phenotype", name="groups")

        assert out.keys == ("phenotype",)
        assert isinstance(out.queries["phenotype"], QueryConfig)
        assert out.queries["phenotype"].field == "phenotype"
        assert out.queries["phenotype"].value is None

    def test_parse_normalizes_query_config_to_field_mapping(self):
        """A QueryConfig becomes a one-field query set."""
        query = QueryConfig(field="phenotype", value="CD8")

        out = QueryConfigSet.parse(query, name="groups")

        assert out.queries == {"phenotype": query}

    def test_parse_normalizes_mapping_values_to_queries(self):
        """A mapping maps each key to a QueryConfig from its value."""
        out = QueryConfigSet.parse(
            {"phenotype": ["CD8", "Treg"]},
            name="groups",
        )

        assert out.queries["phenotype"].value == ["CD8", "Treg"]

    def test_parse_merges_sequence_entries_by_field(self):
        """Sequence entries merge with later fields winning."""
        out = QueryConfigSet.parse(
            ["phenotype", {"phenotype": "CD8"}, {"response": True}],
            name="groups",
        )

        assert out.keys == ("phenotype", "response")
        assert out.queries["phenotype"].value == "CD8"
        assert out.queries["response"].value is True

    def test_with_query_returns_new_query_set(self):
        """with_query adds one field without mutating the original set."""
        original = QueryConfigSet.parse("phenotype", name="groups")

        updated = original.with_query("response", value=True)

        assert original.keys == ("phenotype",)
        assert updated.keys == ("phenotype", "response")
        assert updated.queries["response"].value is True

    def test_is_table_valid_returns_false_when_any_query_is_missing(self):
        """Table validity requires every query to resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        config_set = QueryConfigSet.parse(
            ["phenotype", "missing"], name="groups"
        )

        assert not config_set.is_table_valid("test", table)

    def test_parse_raises_type_error_when_invalid_type(self):
        """Invalid target configs raise TypeError with a helpful message."""
        with pytest.raises(TypeError, match="entries must be None, a string"):
            QueryConfigSet.parse(123, name="groups")


class TestQueryConfigNormalizer:
    """Tests for `QueryConfigNormalizer` field normalization."""

    def test_normalize_returns_empty_dict_when_value_is_none(self):
        """None normalizes to an empty dict."""
        assert not QueryConfigNormalizer.normalize(None, name="groups")

    def test_normalize_splits_list_entries_into_numbered_query_sets(self):
        """List input becomes one numbered query set per list entry."""
        out = QueryConfigNormalizer.normalize(
            ["phenotype", {"response": None}], name="groups"
        )

        assert list(out.keys()) == ["groups_0", "groups_1"]
        assert "phenotype" in out["groups_0"].keys
        assert "response" in out["groups_1"].keys

    def test_normalize_wraps_mapping_in_single_numbered_query_set(self):
        """Mapping input is normalized into one numbered QueryConfigSet."""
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

    def test_normalize_preserves_preconfigured_numbered_mapping(self):
        """Preconfigured numbered QueryConfigSet mappings are preserved."""
        config_set = QueryConfigSet.parse("phenotype", name="groups")

        out = QueryConfigNormalizer.normalize(
            {"groups_0": config_set}, name="groups"
        )

        assert out == {"groups_0": config_set}

    def test_normalize_renames_preconfigured_mapping_when_key_collides(self):
        """Preconfigured numbered mappings are renamed on output collision."""
        config_set = QueryConfigSet.parse("response", name="groups")

        out = QueryConfigNormalizer.normalize(
            ["phenotype", {"groups_0": config_set}], name="groups"
        )

        assert list(out) == ["groups_0", "groups_0_1"]
        assert out["groups_0"].queries["phenotype"].field == "phenotype"
        assert out["groups_0_1"] is config_set

    def test_from_fields_returns_existing_normalizer(self):
        """Existing QueryConfigNormalizer inputs pass through unchanged."""
        normalizer = QueryConfigNormalizer.from_fields({"column": "phenotype"})

        out = QueryConfigNormalizer.from_fields(normalizer)

        assert out is normalizer

    def test_from_fields_normalizes_filter_fields(self):
        """from_fields normalizes column and groups fields."""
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

    def test_to_dict_filters_to_included_keys(self):
        """to_dict can keep only requested top-level config keys."""
        normalizer = QueryConfigNormalizer.from_fields(
            {"column": "phenotype", "table": "cell_table"}
        )

        assert normalizer.to_dict(keys_to_include=["table"]) == {
            "table": "cell_table"
        }

    def test_merge_overrides_earlier_config_values(self):
        """Later merged configs override shared base and filter keys."""
        left = QueryConfigNormalizer.from_fields(
            {"column": "phenotype", "table": "old"}
        )
        right = QueryConfigNormalizer.from_fields(
            {"groups": "response", "table": "new"}
        )

        out = left.merge(right)

        assert out.base_config["table"] == "new"
        assert list(out.column) == ["column_0"]
        assert list(out.groups) == ["groups_0"]

    def test_copy_retains_filters_only_for_table_elements(self):
        """Copy clears query filters for non-table elements."""
        normalizer = QueryConfigNormalizer.from_fields(
            {"column": "phenotype", "groups": "response", "table": "cells"}
        )

        non_table = normalizer.copy(
            {"coordinate_system": "global"}, is_table_element=False
        )
        table = normalizer.copy(is_table_element=True)

        assert not non_table.column
        assert not non_table.groups
        assert non_table.base_config["coordinate_system"] == "global"
        assert table.column == normalizer.column
        assert table.groups == normalizer.groups

    def test_flatten_keeps_resolvable_table_targets(self):
        """Flatten keeps resolvable table target fields."""
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        table.obs["response"] = [1, 2, 3]

        out = QueryConfigNormalizer.from_fields({"column": "phenotype"})
        result = out.flatten(element_id="test", table=table)

        assert result is None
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

    def test_flatten_filters_each_filter_field_by_table_targets(self):
        """Flatten filters column and groups independently by table targets."""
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

        column_name = list(config.column.keys())
        assert list(column_name) == ["phenotype"]
        assert isinstance(config.column, dict)
        column = dict(config.column)
        assert column["phenotype"].field == "phenotype"
        assert not config.groups
        assert config.base_config["table"] == "cell_table"

    def test_flatten_one_query_removes_numbered_keys(self):
        """_flatten_one_query removes numbered wrappers around queries."""
        normalized = QueryConfigNormalizer.normalize("phenotype", name="column")

        out = QueryConfigNormalizer._flatten_one_query(
            normalized, name="column"
        )

        assert list(out) == ["phenotype"]
        assert isinstance(out["phenotype"], QueryConfig)
        assert "column_0" not in out

    def test_normalize_rejects_invalid_outer_type(self):
        """Invalid outer target configs raise TypeError."""
        with pytest.raises(TypeError, match=r"must be None"):
            QueryConfigNormalizer.normalize(123, name="groups")

    def test_normalize_rejects_invalid_list_entries(self):
        """Invalid list entries raise TypeError."""
        with pytest.raises(TypeError, match=r"entries must be strings"):
            QueryConfigNormalizer.normalize([123], name="groups")

    def test_from_fields_rejects_non_mapping_input(self):
        """from_fields requires mappings or existing normalizers."""
        with pytest.raises(TypeError, match="Expected a mapping"):
            QueryConfigNormalizer.from_fields(123)

    def test_merge_rejects_invalid_config_type(self):
        """Merge only accepts QueryConfigNormalizer inputs."""
        normalizer = QueryConfigNormalizer()

        with pytest.raises(TypeError, match="Cannot merge"):
            normalizer.merge({})

    def test_flatten_one_query_rejects_invalid_mapping(self):
        """_flatten_one_query requires numbered QueryConfigSet mappings."""
        with pytest.raises(TypeError, match="numbered keys"):
            QueryConfigNormalizer._flatten_one_query(
                {"column_0": QueryConfig(field="phenotype")}, name="column"
            )
