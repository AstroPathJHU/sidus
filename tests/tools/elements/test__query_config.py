"""Tests for tools.elements._query_config."""

# pylint: disable=protected-access, no-value-for-parameter

import numpy as np
import pytest
from anndata import AnnData
from pydantic import BaseModel, RootModel, ValidationError

from sidus.tools._operator import LogicalOperation, Operation, QueryOperator
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
)


class TestQueryConfig:
    """Tests for `QueryConfig` normalization helpers."""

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
            value=["CD8", "Treg"], operation=Operation.IN, join=LogicalOperation.OR, include=False
        )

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

    def test_direct_constructor_accepts_self_contained_mapping(self):
        """Serialized mappings may carry their own requested field."""
        mapping = {"field": "phenotype", "value": "CD8"}
        config = QueryConfig(**mapping)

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
        assert QueryConfig(**config.to_dict()) == config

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

    @pytest.mark.parametrize(
        ("value", "expected_operation"),
        [(None, Operation.EQ), (["CD8", "Treg"], Operation.IN), (True, Operation.EQ)],
    )
    def test_direct_constructor_infers_value_operator(self, value, expected_operation):
        """Values select their default operators, including the no-op default."""
        config = QueryConfig(field="phenotype", value=value)

        assert config.value == value
        assert config.operator.operation == expected_operation

    def test_mapping_populates_known_fields_and_kwargs(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        value = {
            "value": ["CD8", "Treg"],
            "layer_name": "raw",
            "var_column": "phenotype",
            "table_name": "cell_table",
            "unknown": 123,
        }

        config = QueryConfig(field="phenotype", **value)

        assert config.value == ["CD8", "Treg"]
        assert config.layer_name == "raw"
        assert config.var_column == "phenotype"
        assert config.table_name == "cell_table"
        assert config.kwargs == {"unknown": 123}

    @pytest.mark.parametrize(
        "value",
        [
            {"phenotype": ["CD8", "Treg"]},
            {"value": ["CD8", "Treg"], "phenotype": ["CD8", "Treg"]},
        ],
    )
    def test_direct_constructor_allows_matching_field_value_alias(self, value):
        """A mapping may provide a value through a matching field alias."""
        config = QueryConfig(field="phenotype", **value)

        assert config.field == "phenotype"
        assert config.value == ["CD8", "Treg"]

    def test_to_dict_drops_none_fields_and_keeps_kwargs(self):
        """to_dict omits None fields and merges in kwargs keys."""
        config = QueryConfig(field="phenotype", value=None, layer_name="raw", kwargs={"x": 1})
        assert config.to_dict() == {
            "field": "phenotype",
            "layer_name": "raw",
            "operation": Operation.EQ,
            "join": LogicalOperation.AND,
            "include": True,
            "x": 1,
        }

    @pytest.mark.parametrize("alias_value", ["CD8", None])
    def test_nested_operator_rejects_field_alias(self, alias_value):
        """A field-name value alias counts as flat operator input."""
        with pytest.raises(ValidationError, match="cannot combine nested 'operator'"):
            QueryConfig(
                field="phenotype", operator={"value": "CD8"}, kwargs={"phenotype": alias_value}
            )

    def test_direct_constructor_rejects_conflicting_field_value_alias(self):
        """Conflicting named values and field aliases raise clearly."""
        mapping = {"value": ["CD8"], "phenotype": ["Treg"]}
        with pytest.raises(ValueError, match="received both"):
            QueryConfig(field="phenotype", **mapping)


class TestQueryConfigSet:
    """Tests for `QueryConfigSet` normalization helpers."""

    def test_source_token_survives_pydantic_revalidation(self):
        """A validated copy remains accountable to its original input source."""
        query = QueryConfigSet("phenotype")
        copied = QueryConfigNormalizer(column=[query]).column[0]

        assert copied.source_token == query.source_token
        assert copied is not query

    def test_equal_query_sets_have_distinct_source_tokens(self):
        """Equal independent user inputs remain separate validation sources."""
        first = QueryConfigSet("phenotype")
        second = QueryConfigSet("phenotype")

        assert first == second
        assert first.source_token != second.source_token

    def test_is_mutable_pydantic_root_model(self):
        """Root-model construction yields a mutable Pydantic model."""
        config_set = QueryConfigSet({"phenotype": "CD8"})

        assert isinstance(config_set, BaseModel)
        assert isinstance(config_set[0], QueryConfig)
        assert config_set[0].field == "phenotype"
        config_set.root.append(QueryConfig(field="response", value=True))
        assert config_set.fields == ["phenotype", "response"]

    def test_update_queries_with_new_queries_preserves_source_token_and_field_order(self):
        """Root-model update preserves the source token and field order."""
        config_set = QueryConfigSet([{"response": True}, {"phenotype": "CD8"}])
        on_queries = QueryConfigSet({"phenotype": "CD8"})

        updated_set = config_set.update_queries("table_name", "cell_table", on_queries=on_queries)

        assert config_set.source_token == updated_set.source_token
        assert updated_set.fields == ["response", "phenotype"]
        assert updated_set[1].table_name == "cell_table"
        assert updated_set[0].table_name is None

    def test_is_list_root_model_and_serializes_flat_queries(self):
        """Root-model dumps are lists with QueryConfig's flat operator shape."""
        config_set = QueryConfigSet.model_validate(
            {"phenotype": {"value": "CD8", "operation": "ne"}}
        )

        assert isinstance(config_set, RootModel)
        assert config_set.root[0].field == "phenotype"
        assert config_set.root[0].operator.operation == Operation.NE
        assert config_set.model_dump(mode="json") == [
            {
                "field": "phenotype",
                "layer_name": None,
                "var_column": None,
                "table_name": None,
                "dtype": None,
                "instance_key": None,
                "kwargs": {},
                "value": "CD8",
                "operation": "ne",
                "join": "and",
                "include": True,
            }
        ]

    def test_accepts_standard_root_model_keyword_construction(self):
        """The RootModel keyword form validates an expanded root list."""
        query = QueryConfig(field="phenotype", value="CD8")
        assert QueryConfigSet(root=[query]).root == [query]

    def test_revalidates_unchecked_nested_queries(self):
        """Model validation revalidates unchecked nested query instances."""
        invalid_query = QueryConfig.model_construct(
            field="phenotype",
            operator=QueryOperator.model_construct(value=["CD8"], operation=Operation.EQ),
            kwargs={},
        )
        unchecked_set = QueryConfigSet.model_construct([invalid_query])

        with pytest.raises(ValidationError, match="require a scalar value"):
            QueryConfigSet.model_validate(unchecked_set)

    def test_constructor_returns_existing_query_config_set(self):
        """Existing QueryConfigSet inputs pass through unchanged."""
        config_set = QueryConfigSet("phenotype")
        out = QueryConfigSet(config_set)
        assert isinstance(out, QueryConfigSet)
        assert out == config_set

    def test_constructor_normalizes_no_args_to_empty_queries(self):
        """None normalizes to an empty query set."""
        out = QueryConfigSet()
        assert not out

    def test_constructor_normalizes_string_to_single_query(self):
        """A string target becomes a single QueryConfig with value=None."""
        out = QueryConfigSet("phenotype")
        assert len(out) == 1
        assert isinstance(out[0], QueryConfig)
        #
        assert out[0].field == "phenotype"
        assert out[0].value is None

    def test_constructor_normalizes_query_config_to_field_mapping(self):
        """A QueryConfig becomes a one-field query set."""
        query = QueryConfig(field="phenotype", value="CD8")
        out = QueryConfigSet(query)
        assert out[0] == query

    def test_constructor_normalizes_mapping_values_to_queries(self):
        """A mapping maps each key to a QueryConfig from its value."""
        out = QueryConfigSet({"phenotype": ["CD8", "Treg"]})
        assert out[0].value == ["CD8", "Treg"]

    def test_constructor_normalizes_submapping_values_to_queries(self):
        """A mapping maps each key to a QueryConfig from its value."""
        out = QueryConfigSet({"phenotype": {"value": ["CD8", "Treg"], "var_column": "phenotype"}})
        assert out[0].value == ["CD8", "Treg"]
        assert out[0].var_column == "phenotype"

    def test_constructor_flattens_sequence_entries_in_order(self):
        """Sequence entries are flattened and repeated fields are preserved."""
        out = QueryConfigSet(
            ["phenotype", {"phenotype": "CD8"}, {"response": True}],
        )

        assert out.fields == ["phenotype", "phenotype", "response"]
        assert out[0].value is None
        assert out[1].value == "CD8"
        assert out[2].value is True

    @pytest.mark.parametrize(
        "serialized_query",
        [
            {"field": "phenotype", "value": "CD8", "operation": "ne"},
            {"field": "phenotype", "operator": {"value": "CD8", "operation": "ne"}},
        ],
    )
    def test_constructor_reconstructs_flat_and_nested_operator_queries(self, serialized_query):
        """Serialized flat and nested operator queries reconstruct unchanged."""
        serialized = [serialized_query]
        expected = [
            {
                **serialized_query,
                "operator": (
                    dict(serialized_query["operator"]) if "operator" in serialized_query else None
                ),
            }
        ]
        if "operator" not in serialized_query:
            expected[0].pop("operator")

        out = QueryConfigSet(serialized)

        assert out[0].operator.operation == Operation.NE
        assert serialized == expected

    def test_treats_queries_key_as_a_literal_field(self):
        """The former serialized wrapper is an ordinary field mapping."""
        config_set = QueryConfigSet.model_validate({"queries": "present"})

        assert config_set.root[0].field == "queries"
        assert config_set.root[0].value == "present"

    def test_preserves_empty_nested_mapping_as_no_value_query(self):
        """An empty per-field mapping retains the outer field name."""
        config_set = QueryConfigSet.model_validate({"phenotype": {}})

        assert config_set.root[0].field == "phenotype"
        assert config_set.root[0].value is None

    def test_rejects_conflicting_outer_and_nested_field_names(self):
        """A nested field cannot silently replace its field-to-value key."""
        with pytest.raises(ValidationError, match="received both named and alias 'field'"):
            QueryConfigSet.model_validate({"phenotype": {"field": "other"}})

    def test_does_not_mutate_nested_field_mapping_input(self):
        """Expansion copies caller mappings before removing nested field keys."""
        query_input = {"phenotype": {"field": "phenotype", "value": "CD8"}}

        QueryConfigSet.model_validate(query_input)

        assert query_input == {"phenotype": {"field": "phenotype", "value": "CD8"}}

    def test_is_table_valid_returns_false_when_any_query_is_missing(self):
        """Table validity requires every query to resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        config_set = QueryConfigSet(["phenotype", "missing"])

        assert not config_set.is_table_valid("test", table)

    def test_update_queries_updates_known_fields(self):
        """Query-set updates preserve query count and update known fields."""
        config_set = QueryConfigSet(["phenotype", "response"])

        out = config_set.update_queries("table_name", "cell_table")

        assert len(out) == len(config_set)
        assert [query.table_name for query in out] == ["cell_table", "cell_table"]
        assert [query.table_name for query in config_set] == [None, None]

    def test_update_queries_preserves_source_token(self):
        """Derived query sets retain their originating input source identity."""
        config_set = QueryConfigSet("phenotype")

        out = config_set.update_queries("table_name", "cell_table")

        assert out.source_token == config_set.source_token

    def test_update_queries_revalidates_flat_operator_fields(self):
        """Flat operator updates reconstruct a validated query."""
        config_set = QueryConfigSet({"phenotype": "CD8"})

        out = config_set.update_queries("operation", "ne")

        assert out[0].operator.operation == Operation.NE
        assert config_set[0].operator.operation == Operation.EQ

    def test_update_queries_rejects_unknown_key(self):
        """Query updates preserve the actionable unknown-key error."""
        config_set = QueryConfigSet("phenotype")

        with pytest.raises(AttributeError, match="QueryConfig has no attribute 'unknown'"):
            config_set.update_queries("unknown", "value")

    def test_constructor_raises_type_error_when_invalid_type(self):
        """Invalid target configs raise TypeError with a helpful message."""
        with pytest.raises(TypeError, match="entries must be None, a string"):
            QueryConfigSet(123)


class TestQueryConfigNormalizer:
    """Tests for `QueryConfigNormalizer` field normalization."""

    def test_is_mutable_pydantic_model_with_compatible_fields(self):
        """Normalizer containers stay mutable after Pydantic conversion."""
        normalizer = QueryConfigNormalizer(column="phenotype", base_config={"table": "cells"})

        assert isinstance(normalizer, BaseModel)
        assert normalizer.column[0].fields == ["phenotype"]
        normalizer.base_config["layer"] = "raw"
        normalizer.groups.append(QueryConfigSet("response"))
        assert normalizer.base_config["layer"] == "raw"
        assert normalizer.groups[0].fields == ["response"]

    def test_model_validate_partitions_mapping_and_serializes(self):
        """Model validation partitions unknown mapping keys into base config."""
        normalizer = QueryConfigNormalizer.model_validate(
            {
                "column": "phenotype",
                "groups": {"response": True},
                "table": "cells",
            }
        )

        serialized = normalizer.model_dump(mode="json")

        assert normalizer.base_config == {"table": "cells"}
        assert serialized["column"][0][0]["field"] == "phenotype"
        assert serialized["groups"][0][0]["value"] is True

    def test_model_validate_revalidates_unchecked_nested_query_sets(self):
        """Model validation revalidates unchecked child query sets."""
        invalid_query = QueryConfig.model_construct(
            field="phenotype",
            operator=QueryOperator.model_construct(value=["CD8"], operation=Operation.EQ),
            kwargs={},
        )
        unchecked_set = QueryConfigSet.model_construct([invalid_query])

        with pytest.raises(ValidationError, match="require a scalar value"):
            QueryConfigNormalizer.model_validate({"column": unchecked_set})

    def test_model_validation_returns_existing_normalizer(self):
        """Existing QueryConfigNormalizer inputs pass through unchanged."""
        normalizer = QueryConfigNormalizer.model_validate({"column": "phenotype"})

        out = QueryConfigNormalizer.model_validate(normalizer)

        assert out == normalizer

    def test_normalizes_filter_fields(self):
        """Normalizes column and groups fields."""
        in_dict = {
            "column": {"phenotype": ["CD8", "Treg"]},
            "groups": {"response": [1, 2, 3], "other": None},
            "table": "cell_table",
        }

        out = QueryConfigNormalizer.model_validate(in_dict)

        assert out.base_config["table"] == "cell_table"
        assert len(out.column) == 1
        assert len(out.groups) == 1
        assert out.column[0][0].value == ["CD8", "Treg"]
        assert out.groups[0][0].value == [1, 2, 3]
        assert out.groups[0][1].value is None

    def test_constructor_partitions_top_level_config_into_base_config(self):
        """Direct construction uses the before validator for extra config keys."""
        normalizer = QueryConfigNormalizer(column="phenotype", table="cells")

        assert normalizer.column[0].root[0].field == "phenotype"
        assert normalizer.base_config == {"table": "cells"}

    def test_base_config_mapping_overrides_matching_top_level_config(self):
        """Explicit base_config retains the established precedence rule."""
        normalizer = QueryConfigNormalizer.model_validate(
            {
                "table": "top_level_table",
                "base_config": {"table": "base_config_table", "layer": "raw"},
            }
        )

        assert normalizer.base_config == {"table": "base_config_table", "layer": "raw"}

    def test_constructor_rejects_invalid_outer_type(self):
        """Invalid outer target configs raise ValidationError."""
        with pytest.raises(TypeError, match="must be None"):
            QueryConfigNormalizer(column=123)

    def test_constructor_rejects_invalid_list_entries(self):
        """Invalid list entries raise TypeError."""
        with pytest.raises(TypeError, match="entries must be None"):
            QueryConfigNormalizer(column=[123])

    def test_model_validation_rejects_non_mapping_input(self):
        """Normalize requires mappings or existing normalizers."""
        with pytest.raises(ValidationError, match="Input should be a valid dictionary"):
            QueryConfigNormalizer.model_validate(123)

    def test_constructor_with_no_input_returns_empty_normalizer(self):
        """No input returns an empty normalizer."""
        out = QueryConfigNormalizer()

        assert not out.column
        assert not out.groups
        assert not out.base_config


def test_exposes_no_removed_parser_class_methods():
    """Construction is limited to normal Pydantic model entry points."""
    assert not hasattr(QueryConfig, "from_inputs")
    assert not hasattr(QueryConfigSet, "parse")
    assert not hasattr(QueryConfigNormalizer, "normalize")
