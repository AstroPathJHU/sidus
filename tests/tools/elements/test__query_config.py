"""Tests for tools.elements._query_config."""

# pylint: disable=protected-access, no-value-for-parameter

import numpy as np
import pytest
from anndata import AnnData
from pydantic import BaseModel, ValidationError

from sidus.tools._operator import LogicalOperation, Operation, QueryOperator
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
)


class TestQueryConfig:
    """Tests for `QueryConfig` normalization helpers."""

    def test_is_frozen_pydantic_model(self):
        """Query configs are immutable Pydantic value objects."""
        assert issubclass(QueryConfig, BaseModel)
        config = QueryConfig(field="phenotype", value="CD8")

        with pytest.raises(ValidationError, match="Instance is frozen"):
            config.field = "response"

    def test_flat_input_builds_nested_operator(self):
        """Flat operator state becomes the owned nested operator."""
        config = QueryConfig(
            field="phenotype",
            value=["CD8", "Treg"],
            operation="in",
            join="or",
            include=False,
        )

        assert config.value == ["CD8", "Treg"]
        assert config.operator == QueryOperator(
            value=["CD8", "Treg"],
            operation=Operation.IN,
            join=LogicalOperation.OR,
            include=False,
        )

    def test_preserves_positional_field_construction(self):
        """The Pydantic boundary keeps the legacy positional field argument."""
        config = QueryConfig("phenotype", table_name="cell_table")

        assert config.field == "phenotype"
        assert config.table_name == "cell_table"

    @pytest.mark.parametrize("operator", [QueryOperator(value="CD8"), {"value": "CD8"}])
    def test_accepts_nested_operator(self, operator):
        """Nested operator models and mappings are accepted."""
        config = QueryConfig(field="phenotype", operator=operator)

        assert config.value == "CD8"
        assert config.operator.operation == Operation.EQ

    def test_nested_operator_mapping_is_not_mutated(self):
        """Nested operator mappings remain caller-owned during normalization."""
        operator = {"value": ["CD8"], "operation": "in"}

        config = QueryConfig(field="phenotype", operator=operator)

        assert config.operator.operation == Operation.IN
        assert operator == {"value": ["CD8"], "operation": "in"}

    @pytest.mark.parametrize(
        "flat_input",
        [{"value": "CD8"}, {"operation": "eq"}, {"join": "and"}, {"include": True}],
    )
    def test_rejects_mixed_nested_and_flat_operator_input(self, flat_input):
        """Nested and flat operator representations cannot be combined."""
        with pytest.raises(ValidationError, match="cannot combine nested 'operator'"):
            QueryConfig(field="phenotype", operator={"value": "CD8"}, **flat_input)

    def test_from_inputs_reconstructs_self_contained_mapping(self):
        """Serialized mappings may carry their own requested field."""
        config = QueryConfig.from_inputs(value={"field": "phenotype", "value": "CD8"})

        assert config.field == "phenotype"
        assert config.value == "CD8"

    def test_model_dump_and_to_dict_flatten_operator(self):
        """Pydantic and compatibility serialization retain the flat wire shape."""
        config = QueryConfig(
            field="phenotype", value="CD8", operation="ne", join="or", include=False
        )

        assert config.model_dump()["operation"] == Operation.NE
        assert config.model_dump(mode="json")["operation"] == "ne"
        assert config.model_dump(mode="json")["join"] == "or"
        assert config.to_dict() == {
            "field": "phenotype",
            "value": "CD8",
            "operation": Operation.NE,
            "join": LogicalOperation.OR,
            "include": False,
        }
        assert QueryConfig.from_inputs(value=config.to_dict()) == config

    def test_revalidates_unchecked_nested_operator(self):
        """Model validation revalidates embedded operator instances."""
        unchecked_operator = QueryOperator.model_construct(
            value=["CD8"], operation=Operation.EQ, join=LogicalOperation.AND, include=True
        )
        unchecked_config = QueryConfig.model_construct(
            field="phenotype", operator=unchecked_operator, kwargs={}
        )

        with pytest.raises(ValidationError, match="require a scalar value"):
            QueryConfig.model_validate(unchecked_config)

    def test_from_inputs_stores_none_value_when_value_omitted(self):
        """Omitted values normalize to a QueryConfig with value=None."""
        config = QueryConfig.from_inputs(field="phenotype")

        assert isinstance(config, QueryConfig)
        assert config.value is None
        assert config.operator.operation == Operation.EQ

    def test_from_inputs_stores_sequence_value(self):
        """Sequences are stored as the query value."""
        config = QueryConfig.from_inputs(field="phenotype", value=["CD8", "Treg"])

        assert config.value == ["CD8", "Treg"]
        assert config.operator.operation == Operation.IN

    def test_from_inputs_stores_scalar_value(self):
        """Scalar target values are stored directly as value."""
        config = QueryConfig.from_inputs(field="phenotype", value=True)

        assert config.value is True
        assert config.operator.operation == Operation.EQ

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
            "operation": Operation.EQ,
            "join": LogicalOperation.AND,
            "include": True,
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

    def test_nested_operator_rejects_field_alias(self):
        """A field-name value alias counts as flat operator input."""
        with pytest.raises(ValidationError, match="cannot combine nested 'operator'"):
            QueryConfig(
                field="phenotype",
                operator={"value": "CD8"},
                kwargs={"phenotype": "CD8"},
            )

    def test_mapping_value_and_field_alias_must_match(self):
        """Conflicting value and field alias entries raise clearly."""
        with pytest.raises(ValueError, match=r"received both"):
            QueryConfig.from_inputs(
                field="phenotype", value={"value": ["CD8"], "phenotype": ["Treg"]}
            )

        config = QueryConfig.from_inputs(
            field="phenotype", value={"value": ["CD8"], "phenotype": ["CD8"]}
        )
        assert config.value == ["CD8"]


class TestQueryConfigSet:
    """Tests for `QueryConfigSet` normalization helpers."""

    def test_parse_returns_existing_query_config_set(self):
        """Existing QueryConfigSet inputs pass through unchanged."""
        config_set = QueryConfigSet.parse("phenotype")
        out = QueryConfigSet.parse(config_set)
        assert isinstance(out, QueryConfigSet)
        assert out.queries == config_set.queries
        assert out == config_set

    def test_parse_normalizes_none_to_empty_queries(self):
        """None normalizes to an empty query set."""
        out = QueryConfigSet.parse(None)
        assert not out.queries

    def test_parse_normalizes_string_to_single_query(self):
        """A string target becomes a single QueryConfig with value=None."""
        out = QueryConfigSet.parse("phenotype")
        assert len(out.queries) == 1
        assert isinstance(out.queries[0], QueryConfig)
        #
        assert out.queries[0].field == "phenotype"
        assert out.queries[0].value is None

    def test_parse_normalizes_query_config_to_field_mapping(self):
        """A QueryConfig becomes a one-field query set."""
        query = QueryConfig(field="phenotype", value="CD8")
        out = QueryConfigSet.parse(query)
        assert out.queries == [query]

    def test_parse_normalizes_mapping_values_to_queries(self):
        """A mapping maps each key to a QueryConfig from its value."""
        out = QueryConfigSet.parse({"phenotype": ["CD8", "Treg"]})
        assert out.queries[0].value == ["CD8", "Treg"]

    def test_parse_normalizes_submapping_values_to_queries(self):
        """A mapping maps each key to a QueryConfig from its value."""
        out = QueryConfigSet.parse(
            {"phenotype": {"value": ["CD8", "Treg"], "var_column": "phenotype"}}
        )
        assert out.queries[0].value == ["CD8", "Treg"]
        assert out.queries[0].var_column == "phenotype"

    def test_parse_flattens_sequence_entries_in_order(self):
        """Sequence entries are flattened and repeated fields are preserved."""
        out = QueryConfigSet.parse(
            ["phenotype", {"phenotype": "CD8"}, {"response": True}],
        )

        assert out.fields == ["phenotype", "phenotype", "response"]
        assert out.queries[0].value is None
        assert out.queries[1].value == "CD8"
        assert out.queries[2].value is True

    def test_parse_reconstructs_serialized_queries_without_mutating_input(self):
        """Serialized query mappings round-trip without changing caller data."""
        serialized = {
            "queries": [
                {
                    "field": "phenotype",
                    "value": "CD8",
                    "operation": "eq",
                }
            ]
        }
        expected_input = {
            "queries": [
                {
                    "field": "phenotype",
                    "value": "CD8",
                    "operation": "eq",
                }
            ]
        }

        out = QueryConfigSet.parse(serialized)

        assert out == QueryConfigSet.parse({"phenotype": {"value": "CD8"}})
        assert serialized == expected_input

    @pytest.mark.parametrize(
        "serialized_query",
        [
            {"field": "phenotype", "value": "CD8", "operation": "ne"},
            {"field": "phenotype", "operator": {"value": "CD8", "operation": "ne"}},
        ],
    )
    def test_parse_reconstructs_flat_and_nested_operator_queries(self, serialized_query):
        """Serialized flat and nested operator queries reconstruct unchanged."""
        serialized = {"queries": [serialized_query]}
        expected = {
            "queries": [
                {
                    **serialized_query,
                    "operator": (
                        dict(serialized_query["operator"])
                        if "operator" in serialized_query
                        else None
                    ),
                }
            ]
        }
        if "operator" not in serialized_query:
            expected["queries"][0].pop("operator")

        out = QueryConfigSet.parse(serialized)

        assert out.queries[0].operator.operation == Operation.NE
        assert serialized == expected

    def test_is_table_valid_returns_false_when_any_query_is_missing(self):
        """Table validity requires every query to resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        config_set = QueryConfigSet.parse(["phenotype", "missing"])

        assert not config_set.is_table_valid("test", table)

    def test_update_queries_updates_known_fields(self):
        """Query-set updates preserve query count and update known fields."""
        config_set = QueryConfigSet.parse(["phenotype", "response"])

        out = config_set.update_queries("table_name", "cell_table")

        assert len(out) == len(config_set)
        assert [query.table_name for query in out.queries] == ["cell_table", "cell_table"]
        assert [query.table_name for query in config_set.queries] == [None, None]

    def test_update_queries_revalidates_flat_operator_fields(self):
        """Flat operator updates reconstruct a validated query."""
        config_set = QueryConfigSet.parse({"phenotype": "CD8"})

        out = config_set.update_queries("operation", "ne")

        assert out.queries[0].operator.operation == Operation.NE
        assert config_set.queries[0].operator.operation == Operation.EQ

    def test_update_queries_rejects_unknown_key(self):
        """Query updates preserve the actionable unknown-key error."""
        config_set = QueryConfigSet.parse("phenotype")

        with pytest.raises(
            AttributeError, match="QueryConfig has no attribute 'unknown'"
        ):
            config_set.update_queries("unknown", "value")

    def test_parse_raises_type_error_when_invalid_type(self):
        """Invalid target configs raise TypeError with a helpful message."""
        with pytest.raises(TypeError, match="entries must be None, a string"):
            QueryConfigSet.parse(123)


class TestQueryConfigNormalizer:
    """Tests for `QueryConfigNormalizer` field normalization."""

    def test_normalize_returns_empty_list_when_value_is_none(self):
        """None normalizes to an empty list."""
        assert not QueryConfigNormalizer._normalize_field("column", None)

    def test_normalize_splits_list_entries_into_query_sets(self):
        """List input becomes one query set per list entry."""
        out = QueryConfigNormalizer._normalize_field(
            "groups", ["phenotype", {"response": None}]
        )

        assert len(out) == 2
        assert "phenotype" in out[0].fields
        assert "response" in out[1].fields

    def test_normalize_wraps_mapping_in_single_query_set(self):
        """Mapping input is normalized into one QueryConfigSet."""
        out = QueryConfigNormalizer._normalize_field(
            "groups",
            {"phenotype": ["CD8", "Treg"], "response": [1, 2, 3], "other": None},
        )

        assert len(out) == 1
        assert set(out[0].fields) == {"phenotype", "response", "other"}
        assert out[0].queries[0].value == ["CD8", "Treg"]
        assert out[0].queries[1].value == [1, 2, 3]
        assert out[0].queries[2].value is None

    def test_normalize_preserves_preconfigured_mapping(self):
        """Preconfigured QueryConfigSet mappings are preserved."""
        config_set = QueryConfigSet.parse("phenotype")

        out = QueryConfigNormalizer._normalize_field("groups", config_set)

        assert out == [config_set]

    def test_normalize_returns_existing_normalizer(self):
        """Existing QueryConfigNormalizer inputs pass through unchanged."""
        normalizer = QueryConfigNormalizer.normalize({"column": "phenotype"})

        out = QueryConfigNormalizer.normalize(normalizer)

        assert out is normalizer

    def test_normalizes_filter_fields(self):
        """Normalizes column and groups fields."""
        in_dict = {
            "column": {"phenotype": ["CD8", "Treg"]},
            "groups": {"response": [1, 2, 3], "other": None},
            "table": "cell_table",
        }

        out = QueryConfigNormalizer.normalize(in_dict)

        assert out.base_config["table"] == "cell_table"
        assert len(out.column) == 1
        assert len(out.groups) == 1
        assert out.column[0].queries[0].value == ["CD8", "Treg"]
        assert out.groups[0].queries[0].value == [1, 2, 3]
        assert out.groups[0].queries[1].value is None

    def test_normalize_rejects_invalid_outer_type(self):
        """Invalid outer target configs raise TypeError."""
        with pytest.raises(TypeError, match="must be None"):
            QueryConfigNormalizer._normalize_field("column", 123)

    def test_normalize_rejects_invalid_list_entries(self):
        """Invalid list entries raise TypeError."""
        with pytest.raises(TypeError, match="entries must be None"):
            QueryConfigNormalizer._normalize_field("column", [123])

    def test_normalize_rejects_non_mapping_input(self):
        """Normalize requires mappings or existing normalizers."""
        with pytest.raises(TypeError, match="Expected a mapping"):
            QueryConfigNormalizer.normalize(123)
