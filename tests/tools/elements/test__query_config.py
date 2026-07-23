"""Tests for tools.elements._query_config."""

# pylint: disable=protected-access, no-value-for-parameter

import numpy as np
import pytest
from anndata import AnnData
from pydantic import BaseModel, PydanticUserError, ValidationError

from sidus.tools._operator import LogicalOperation, Operation, QueryOperator
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
)


class TestQueryConfig:
    """Tests for `QueryConfig` normalization helpers."""

    def test_rejects_field_assignment_when_frozen(self):
        """Query config fields cannot be reassigned."""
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

    @pytest.mark.parametrize(
        ("value", "expected_operation"),
        [(None, Operation.EQ), (["CD8", "Treg"], Operation.IN), (True, Operation.EQ)],
    )
    def test_from_inputs_normalizes_value_operator(self, value, expected_operation):
        """Values select their default operators, including the no-op default."""
        config = QueryConfig.from_inputs(field="phenotype", value=value)

        assert config.value == value
        assert config.operator.operation == expected_operation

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

    @pytest.mark.parametrize(
        "value",
        [
            {"phenotype": ["CD8", "Treg"]},
            {"value": ["CD8", "Treg"], "phenotype": ["CD8", "Treg"]},
        ],
    )
    def test_from_inputs_allows_matching_field_alias(self, value):
        """A mapping may provide a value through a matching field alias."""
        config = QueryConfig.from_inputs(field="phenotype", value=value)

        assert config.field == "phenotype"
        assert config.value == ["CD8", "Treg"]

    def test_to_dict_drops_none_fields_and_keeps_kwargs(self):
        """to_dict omits None fields and merges in kwargs keys."""
        config = QueryConfig(
            field="phenotype", value=None, layer_name="raw", kwargs={"x": 1}
        )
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
                field="phenotype",
                operator={"value": "CD8"},
                kwargs={"phenotype": alias_value},
            )

    def test_from_inputs_rejects_conflicting_field_alias(self):
        """Conflicting named values and field aliases raise clearly."""
        with pytest.raises(ValueError, match="received both"):
            QueryConfig.from_inputs(
                field="phenotype", value={"value": ["CD8"], "phenotype": ["Treg"]}
            )


class TestQueryConfigSet:
    """Tests for `QueryConfigSet` normalization helpers."""

    def test_is_mutable_pydantic_model(self):
        """Legacy positional construction yields a mutable Pydantic model."""
        config_set = QueryConfigSet({"phenotype": "CD8"})

        assert isinstance(config_set, BaseModel)
        assert config_set.queries[0].field == "phenotype"
        config_set.queries.append(QueryConfig(field="response", value=True))
        assert config_set.fields == ["phenotype", "response"]

    def test_validates_and_serializes_legacy_shapes(self):
        """Model validation preserves flat nested query serialization."""
        config_set = QueryConfigSet.model_validate(
            {"queries": [{"field": "phenotype", "value": "CD8", "operation": "ne"}]}
        )

        serialized = config_set.model_dump(mode="json")

        assert config_set.queries[0].operator.operation == Operation.NE
        assert list(serialized) == ["queries"]
        assert serialized["queries"][0]["field"] == "phenotype"
        assert serialized["queries"][0]["operation"] == "ne"
        assert "operator" not in serialized["queries"][0]

    def test_revalidates_unchecked_nested_queries(self):
        """Model validation revalidates unchecked nested query instances."""
        invalid_query = QueryConfig.model_construct(
            field="phenotype",
            operator=QueryOperator.model_construct(value=["CD8"], operation=Operation.EQ),
            kwargs={},
        )
        unchecked_set = QueryConfigSet.model_construct(queries=[invalid_query])

        with pytest.raises(ValidationError, match="require a scalar value"):
            QueryConfigSet.model_validate(unchecked_set)

    def test_accepts_keyword_queries_and_rejects_unknown_keyword(self):
        """Named construction remains compatible while unknown keys are rejected."""
        config_set = QueryConfigSet(queries=[{"field": "phenotype", "value": "CD8"}])

        assert config_set.fields == ["phenotype"]
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            QueryConfigSet(unknown="value")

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

    def test_is_mutable_pydantic_model_with_compatible_fields(self):
        """Normalizer containers stay mutable after Pydantic conversion."""
        normalizer = QueryConfigNormalizer(
            column="phenotype", base_config={"table": "cells"}
        )

        assert isinstance(normalizer, BaseModel)
        assert normalizer.column[0].fields == ["phenotype"]
        normalizer.base_config["layer"] = "raw"
        normalizer.groups.append(QueryConfigSet("response"))
        assert normalizer.base_config["layer"] == "raw"
        assert normalizer.groups[0].fields == ["response"]

    def test_model_validate_partitions_mapping_and_serializes(self):
        """Model validation partitions unknown mapping keys into base config."""
        normalizer = QueryConfigNormalizer.model_validate(
            {"column": "phenotype", "groups": {"response": True}, "table": "cells"}
        )

        serialized = normalizer.model_dump(mode="json")

        assert normalizer.base_config == {"table": "cells"}
        assert serialized["column"][0]["queries"][0]["field"] == "phenotype"
        assert serialized["groups"][0]["queries"][0]["value"] is True

    def test_model_validate_preserves_pydantic_option_validation(self):
        """Model validation retains Pydantic's standard argument checks."""
        with pytest.raises(PydanticUserError, match=r"by_alias.*by_name"):
            QueryConfigNormalizer.model_validate(
                {"column": "phenotype"}, by_alias=False, by_name=False
            )

    def test_constructor_rejects_unexpected_keywords(self):
        """Direct construction retains the strict keyword boundary."""
        with pytest.raises(TypeError, match="unexpected keyword argument 'table'"):
            QueryConfigNormalizer(table="cells")

    def test_model_validate_revalidates_unchecked_nested_query_sets(self):
        """Model validation revalidates unchecked child query sets."""
        invalid_query = QueryConfig.model_construct(
            field="phenotype",
            operator=QueryOperator.model_construct(value=["CD8"], operation=Operation.EQ),
            kwargs={},
        )
        unchecked_set = QueryConfigSet.model_construct(queries=[invalid_query])

        with pytest.raises(ValidationError, match="require a scalar value"):
            QueryConfigNormalizer.model_validate({"column": unchecked_set})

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
