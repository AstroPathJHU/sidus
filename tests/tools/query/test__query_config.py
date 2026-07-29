"""Tests for tools.elements._query_config."""

import numpy as np
import pytest
from anndata import AnnData
from anndata.acc import A
from pydantic import ValidationError

from sidus.tools.query._operator import Aggregator, LogicalOperation, Operation, QueryOperator
from sidus.tools.query._query_config import QueryConfig, QueryConfigNormalizer, QueryConfigSet


class TestQueryConfig:
    """Tests for `QueryConfig` normalization helpers."""

    @pytest.mark.parametrize(
        ("value", "expected_operation"),
        [
            ({"phenotype": None}, Operation.EQ),
            ({"phenotype": True}, Operation.EQ),
            ({"phenotype": ["CD8", "Treg"]}, Operation.IN),
            ({"value": ["CD8", "Treg"], "phenotype": ["CD8", "Treg"]}, Operation.IN),
        ],
        ids=(
            "infers no-op default",
            "infers EQ for scalar",
            "allows sequence value and infers IN",
            "allows sequence value and matching field alias",
        ),
    )
    def test_direct_constructor_infers_value_operator(self, value, expected_operation):
        """Values select their default operators, including the no-op default."""
        config = QueryConfig(field="phenotype", join="or", include=False, **value)
        value = value.get("phenotype") if isinstance(value, dict) else value
        assert config.value == value
        assert (
            config.operator
            == config.operator
            == QueryOperator(
                value=value,
                operation=expected_operation,
                join=LogicalOperation.OR,
                include=False,
            )
        )

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param(
                QueryOperator(value="CD8", aggregator=Aggregator.MEAN),
                {
                    "value": "CD8",
                    "operation": Operation.EQ,
                    "aggregator": Aggregator.MEAN,
                },
                id="nested operator with scalar value and aggregator",
            ),
            pytest.param(
                {"value": "CD8", "operation": "in"},
                {"value": ["CD8"], "operation": Operation.IN},
                id="dict with scalar value and IN operator",
            ),
        ],
    )
    def test_accepts_nested_operator(self, operator, expected):
        """Nested operator models and mappings are accepted."""
        before = operator if isinstance(operator, QueryOperator) else dict(operator)
        config = QueryConfig(field="phenotype", operator=operator)

        assert config.value == expected["value"]
        assert config.operator.operation == expected["operation"]
        assert config.operator.aggregator == expected.get("aggregator")
        assert operator == before

    def test_model_dump_and_to_dict(self):
        """Pydantic and compatibility serialization retain the flat wire shape.

        Should also drop None fields and keep kwargs.
        """
        config = QueryConfig(
            field="phenotype",
            value=None,
            operation="ne",
            join="or",
            include=False,
            aggregator="mean",
            layer_name="raw",
            kwargs={"x": 1},
        )

        assert config.model_dump()["operator"]["operation"] == Operation.NE
        assert config.model_dump(mode="json")["operator"]["operation"] == "ne"
        assert config.model_dump(mode="json")["operator"]["join"] == "or"
        assert config.model_dump(mode="json")["operator"]["aggregator"] == "mean"
        assert config.model_dump(mode="json")["layer_name"] == "raw"
        assert config.model_dump(mode="json")["kwargs"] == {"x": 1}
        assert config.to_dict() == {
            "field": "phenotype",
            "operation": Operation.NE,
            "join": LogicalOperation.OR,
            "include": False,
            "aggregator": Aggregator.MEAN,
            "layer_name": "raw",
            "x": 1,
        }
        assert QueryConfig(**config.to_dict()) == config

    def test_get_query_keys_accepts_table_and_returns_value(self):
        """`get_query_keys` returns the value for the query field in the table."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        config = QueryConfig(field="phenotype")

        assert config.get_query_keys(table, "test") == A.obs
        assert config.get_query_keys(table) == A.obs

    @pytest.mark.parametrize(
        ("flat_input", "error_msg"),
        [
            ({"value": "CD8"}, "cannot combine nested 'operator'"),
            ({"operation": "eq"}, "cannot combine nested 'operator'"),
            ({"value": "CD8", "phenotype": ["Treg"]}, "received both"),
            ({"phenotype": None}, "cannot combine nested 'operator'"),
            ({"phenotype": "CD8"}, "cannot combine nested 'operator'"),
        ],
    )
    def test_rejects_mixed_nested_and_field_alias_or_flat_operator_input(
        self, flat_input, error_msg
    ):
        """Nested and flat operator representations cannot be combined."""
        with pytest.raises(ValidationError, match=error_msg):
            QueryConfig(field="phenotype", operator={"value": "CD8"}, **flat_input)


class TestQueryConfigSet:
    """Tests for `QueryConfigSet` normalization helpers."""

    def test_constructor_normalizes_no_args_to_empty_queries(self):
        """None normalizes to an empty query set."""
        out = QueryConfigSet()
        assert not out

    def test_query_token_is_distinct_and_remains_distinct_in_lifecycle(self):
        """Equal independent user inputs remain separate validation sources."""
        config_set = QueryConfigSet("phenotype")
        #
        assert len(config_set) == 1
        assert isinstance(config_set[0], QueryConfig)
        assert config_set[0].field == "phenotype"
        assert config_set[0].value is None
        #
        second = QueryConfigSet("phenotype")
        assert config_set == second
        assert config_set.source_token != second.source_token
        #
        copied = QueryConfigNormalizer(column=[config_set]).column[0]
        assert copied.source_token == config_set.source_token
        assert copied is not config_set
        #
        out = QueryConfigSet(config_set)
        assert isinstance(out, QueryConfigSet)
        assert out == config_set

    def test_is_mutable_pydantic_root_model(self):
        """Root-model construction yields a mutable Pydantic model."""
        config_set = QueryConfigSet({"phenotype": "CD8"})

        assert isinstance(config_set[0], QueryConfig)
        assert config_set[0].field == "phenotype"
        config_set.root.append(QueryConfig(field="response", value=True))
        assert config_set.fields == ["phenotype", "response"]

    def test_can_extend_with_a_second_query_config_set(self):
        """QueryConfigSets can be extended with another QueryConfigSet."""
        first = QueryConfigSet({"phenotype": "CD8"})
        second = QueryConfigSet({"response": True})

        first.root.extend(second)
        assert first.fields == ["phenotype", "response"]
        # with an empty second set, the first set remains unchanged
        first.root.extend(QueryConfigSet())
        assert first.fields == ["phenotype", "response"]

    def test_accepts_standard_root_model_keyword_construction(self):
        """The RootModel keyword form validates an expanded root list."""
        query = QueryConfig(field="phenotype", value="CD8")
        assert QueryConfigSet(root=[query]).root == [query]
        # pass through returns unchanged query
        out = QueryConfigSet(query)
        assert out[0] == query

    def test_constructor_normalizes_mapping_values_and_submappings_to_queries(self):
        """A mapping maps each key to a QueryConfig from its value."""
        out = QueryConfigSet({"phenotype": ["CD8", "Treg"]})
        assert out[0].value == ["CD8", "Treg"]
        assert out[0].field == "phenotype"
        #
        out = QueryConfigSet(
            {
                "phenotype": {
                    "value": "CD8",
                    "var_column": "phenotype",
                    "operation": "ne",
                }
            }
        )
        assert out[0].value == "CD8"
        assert out[0].var_column == "phenotype"
        assert out[0].operator.operation == Operation.NE
        # serlialization returns the same mapping
        operator = {
            "value": "CD8",
            "operation": "ne",
            "join": "and",
            "aggregator": None,
            "include": True,
        }
        assert out.model_dump(mode="json") == [
            {
                "field": "phenotype",
                "layer_name": None,
                "var_column": "phenotype",
                "table_name": None,
                "table_key": None,
                "dtype": None,
                "instance_key": None,
                "kwargs": {},
                "operator": operator,
            }
        ]

    def test_constructor_flattens_sequence_entries_in_order(self):
        """Sequence entries are flattened and repeated fields are preserved."""
        out = QueryConfigSet(
            ["phenotype", {"phenotype": "CD8"}, {"response": True}, {"phenotype": None}],
        )

        assert out.fields == ["phenotype", "phenotype", "response", "phenotype"]
        assert out[0].value is None
        assert out[1].value == "CD8"
        assert out[2].value is True
        assert out[3].value is None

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
                    dict(serialized_query["operator"])
                    if "operator" in serialized_query
                    else None
                ),
            }
        ]
        if "operator" not in serialized_query:
            expected[0].pop("operator")

        out = QueryConfigSet(serialized)

        assert out[0].operator.operation == Operation.NE
        assert serialized == expected

    def test_is_table_valid_returns_false_under_conditions(self):
        """Table validity requires every query to resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        config_set = QueryConfigSet(["phenotype", "missing"])
        # missing field in table returns False
        assert not config_set.is_table_valid("test", table)
        # none table returns True for compatibility with other
        # annotated elements
        assert config_set.is_table_valid("shape", None)
        # table is not an AnnData object returns True for
        # compatibility with other annotated elements
        assert config_set.is_table_valid("shape", object())

    def test_update_queries_updates_known_fields_respects_on_queries(self):
        """Query-set updates preserve query count and update known fields."""
        config_set = QueryConfigSet([{"response": True}, {"phenotype": "CD8"}])
        on_queries = QueryConfigSet({"phenotype": "CD8"})

        out = config_set.update_queries("table_name", "cell_table")
        out = out.update_queries("table_key", "obs")
        assert out.source_token == config_set.source_token

        assert len(out) == len(config_set)
        assert [query.table_name for query in out] == ["cell_table", "cell_table"]
        assert [query.table_key for query in out] == ["obs", "obs"]
        assert [query.table_name for query in config_set] == [None, None]

        out = config_set.update_queries("operation", "ne", on_queries=on_queries)
        assert out.fields == ["response", "phenotype"]
        assert out[0].operator.operation == Operation.EQ
        assert out[1].operator.operation == Operation.NE
        assert config_set[1].operator.operation == Operation.EQ

        out = config_set.update_queries("aggregator", "any", on_queries=on_queries)
        assert out[0].operator.aggregator is None
        assert out[1].operator.aggregator == Aggregator.ANY

    def test_constructor_raises_type_error_when_invalid_type(self):
        """Invalid target configs raise TypeError with a helpful message."""
        with pytest.raises(TypeError, match="entries must be None, a string"):
            QueryConfigSet(123)

        # A nested field cannot silently replace its field-to-value key.
        with pytest.raises(ValidationError, match="received both named and alias 'field'"):
            QueryConfigSet.model_validate({"phenotype": {"field": "other"}})

        config_set = QueryConfigSet("phenotype")
        with pytest.raises(AttributeError, match="QueryConfig has no attribute 'unknown'"):
            config_set.update_queries("unknown", "value")


class TestQueryConfigNormalizer:
    """Tests for `QueryConfigNormalizer` field normalization."""

    def test_constructor_with_no_input_returns_empty_normalizer(self):
        """No input returns an empty normalizer."""
        out = QueryConfigNormalizer()

        assert not out.column
        assert not out.groups
        assert not out.base_config

    def test_is_mutable_pydantic_model_with_compatible_fields(self):
        """Normalizer containers stay mutable after Pydantic conversion."""
        normalizer = QueryConfigNormalizer(column="phenotype", base_config={"table": "cells"})
        #
        assert normalizer.column[0].fields == ["phenotype"]
        normalizer.base_config["layer"] = "raw"
        normalizer.groups.append(QueryConfigSet("response"))
        assert normalizer.base_config["layer"] == "raw"
        assert normalizer.groups[0].fields == ["response"]
        #
        normalizer = QueryConfigNormalizer(column="phenotype", table="cells")
        assert normalizer.column[0].root[0].field == "phenotype"
        assert normalizer.base_config == {"table": "cells"}

    def test_model_validate_partitions_mapping_and_serializes(self):
        """Model validation partitions unknown mapping keys into base config."""
        normalizer = QueryConfigNormalizer.model_validate(
            {
                "column": {"phenotype": ["CD8", "Treg"]},
                "groups": {"response": [1, 2, 3], "other": None},
                "table": "cell_table",
            }
        )
        assert normalizer.base_config == {"table": "cell_table"}
        assert len(normalizer.column) == 1
        assert len(normalizer.groups) == 1
        #
        assert normalizer.column[0].fields == ["phenotype"]
        assert normalizer.column[0][0].value == ["CD8", "Treg"]
        assert normalizer.groups[0].fields == ["response", "other"]
        assert [item.value for item in normalizer.groups[0]] == [[1, 2, 3], None]
        # check serlization
        serialized = normalizer.model_dump(mode="json")
        assert serialized["column"][0][0]["field"] == "phenotype"
        assert [item["field"] for item in serialized["groups"][0]] == ["response", "other"]
        assert serialized["column"][0][0]["operator"]["value"] == ["CD8", "Treg"]
        assert [item["operator"]["value"] for item in serialized["groups"][0]] == [
            [1, 2, 3],
            None,
        ]
        # Test that model_validate returns itself
        out = QueryConfigNormalizer.model_validate(normalizer)
        assert out == normalizer

    def test_constructor_rejects_invalid_outer_type(self):
        """Invalid outer target configs raise TypeError."""
        with pytest.raises(TypeError, match="must be None"):
            QueryConfigNormalizer(column=123)

        # Normalize requires mappings or existing normalizers.
        with pytest.raises(ValidationError, match="Input should be a valid dictionary"):
            QueryConfigNormalizer.model_validate(123)
