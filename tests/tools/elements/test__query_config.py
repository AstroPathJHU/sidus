"""Tests for tools.elements._query_config."""

# pylint: disable=protected-access, no-value-for-parameter

import numpy as np
import pytest
from anndata import AnnData

from sidus.shared.utils._tables import update_sidus_attrs
from sidus.tools.elements._query_config import (
    LogicalOperator,
    QueryConfig,
    QueryConfigNormalizer,
    QueryConfigSet,
    QueryOperator,
)


class TestQueryOperators:
    """Tests for query and logical operator normalization helpers."""

    @pytest.mark.parametrize(
        ("enum_cls", "raw_operator", "expected"),
        [
            (QueryOperator, "eq", QueryOperator.EQ),
            (QueryOperator, "==", QueryOperator.EQ),
            (QueryOperator, "IN", QueryOperator.IN),
            (QueryOperator, QueryOperator.GT, QueryOperator.GT),
            (LogicalOperator, "and", LogicalOperator.AND),
            (LogicalOperator, "&", LogicalOperator.AND),
            (LogicalOperator, "xor", LogicalOperator.XOR),
        ],
    )
    def test_operator_normalizes_when_valid_input(
        self, enum_cls, raw_operator, expected
    ):
        """String, alias, and enum inputs normalize to operators."""
        assert enum_cls(raw_operator) == expected

    def test_operator_format_converts_case_when_requested(self):
        """Format specs expose lower-case and upper-case operator names."""
        assert f"{QueryOperator.BETWEEN:lower}" == "between"
        assert f"{QueryOperator.BETWEEN:upper}" == "BETWEEN"
        assert f"{QueryOperator.BETWEEN}" == "between"

    def test_operator_raises_value_error_when_invalid_input(self):
        """Unknown operators raise with the invalid operator name."""
        with pytest.raises(ValueError, match="Invalid query operator"):
            QueryOperator("contains")

    @pytest.mark.parametrize("operator", ["not", "~"])
    def test_logical_not_operator_is_not_supported(self, operator):
        """Unary NOT is not a supported logical join operator."""
        with pytest.raises(ValueError, match="Invalid query operator"):
            LogicalOperator(operator)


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
            "join": LogicalOperator.AND,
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

        out = config.to_dict("operator", "include", "join")

        assert out == {"field": "phenotype", "value": "CD8"}

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), ("*", True), ("CD8", False)],
    )
    def test_is_noop_returns_true_when_query_is_unconstrained(
        self, value, expected
    ):
        """None and wildcard values are unconstrained queries."""
        assert QueryConfig(field="phenotype", value=value).is_noop() is expected

    def test_is_noop_handles_array_values(self):
        """Array-like values should not trigger ambiguous wildcard checks."""
        config = QueryConfig(field="score", value=np.array([1, 2]))

        assert not config.is_noop()

    def test_in_operator_wraps_scalar_value(self):
        """Explicit IN queries convert scalar values to one-item lists."""
        config = QueryConfig(field="phenotype", value="CD8", operator="in")

        assert config.operator == QueryOperator.IN
        assert config.value == ["CD8"]

    def test_invalid_join_operator_raises_value_error(self):
        """Removed or unknown join operators fail during normalization."""
        with pytest.raises(ValueError, match="Invalid query operator"):
            QueryConfig(field="score", value=1, join="not")

    def test_get_table_query_keys_resolves_obs_column(self):
        """get_table_query_keys resolves existing AnnData obs columns."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        assert (
            QueryConfig(field="phenotype").get_query_keys("test", table)
            == "obs"
        )

    def test_get_table_query_keys_resolves_var_column_value(self):
        """get_table_query_keys resolves configured var column values."""
        table = AnnData(np.zeros((2, 2)))
        table.var["gene_symbol"] = ["CD8A", "FOXP3"]

        out = QueryConfig(
            field="CD8A", var_column="gene_symbol"
        ).get_query_keys("test", table)

        assert out == "var"

    def test_get_table_query_keys_returns_none_when_table_name_differs(self):
        """Queries constrained to another table do not resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        out = QueryConfig(field="phenotype", table_name="other").get_query_keys(
            "test", table
        )

        assert out is None

    def test_get_table_query_keys_returns_none_when_dtype_differs(self):
        """Queries constrained to another datatype do not resolve."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        update_sidus_attrs(table, datatype_key="rna", modality_key="rna")

        out = QueryConfig(field="phenotype", dtype="protein").get_query_keys(
            "test", table
        )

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

    def test_get_table_query_keys_raises_when_strict_missing_target(self):
        """Strict lookup raises when the field is missing from the table."""
        table = AnnData(np.zeros((2, 1)))

        with pytest.raises(ValueError, match="not found"):
            QueryConfig(field="missing").get_query_keys(
                "test", table, strict=True
            )

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            ("eq", [False, True, False]),
            ("ne", [True, False, True]),
            ("gt", [False, False, True]),
            ("ge", [False, True, True]),
            ("lt", [True, False, False]),
            ("le", [True, True, False]),
        ],
    )
    def test_apply_returns_boolean_mask_when_operator_is_supported(
        self, operator, expected
    ):
        """Supported scalar operators return value-level boolean masks."""
        config = QueryConfig(field="score", value=2, operator=operator)

        out = config.apply(np.array([1, 2, 3]))

        np.testing.assert_array_equal(out, np.array(expected))

    def test_apply_returns_boolean_mask_when_operator_is_between(self):
        """BETWEEN applies inclusive lower and upper bounds."""
        config = QueryConfig(field="score", value=[2, 4], operator="between")

        out = config.apply(np.array([1, 2, 3, 4, 5]))

        np.testing.assert_array_equal(
            out, np.array([False, True, True, True, False])
        )

    @pytest.mark.parametrize(
        ("join", "expected"),
        [
            ("and", [False, False, True]),
            ("or", [True, True, True]),
            ("xor", [True, True, False]),
        ],
    )
    def test_apply_join_returns_joined_mask_when_binary_join(
        self, join, expected
    ):
        """Binary logical joins combine this and existing query masks."""
        config = QueryConfig(field="score", value=2, join=join)
        values = np.array([True, False, True])
        other = np.array([False, True, True])

        out = config.apply_join(values, other)

        np.testing.assert_array_equal(out, np.array(expected))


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
        assert [query.table_name for query in out.queries] == [
            "cell_table",
            "cell_table",
        ]
        assert [query.table_name for query in config_set.queries] == [
            None,
            None,
        ]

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
            {
                "phenotype": ["CD8", "Treg"],
                "response": [1, 2, 3],
                "other": None,
            },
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
