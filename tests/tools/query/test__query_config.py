"""Tests for tools.elements._query_config."""

import numpy as np
import pytest
from anndata import AnnData
from anndata.acc import A
from pydantic import ValidationError

from sidus.tools.query._predicates import select
from sidus.tools.query._query_config import Query, QueryNormalizer
from sidus.tools.query._types import AggregateOperator, Operator


class TestQuery:
    """Tests for `Query` normalization helpers."""

    def test_constructor_normalizes_no_args_to_empty_queries(self):
        """None normalizes to an empty query set."""
        out = Query()
        assert not out

    @pytest.mark.parametrize(
        ("value", "expected_operator"),
        [
            ({"phenotype": None}, Operator.EQ),
            ({"phenotype": True}, Operator.EQ),
            ({"phenotype": ["CD8", "Treg"]}, Operator.IN),
            ({"value": ["CD8", "Treg"], "phenotype": ["CD8", "Treg"]}, Operator.IN),
        ],
        ids=(
            "infers no-op default",
            "infers EQ for scalar",
            "allows sequence value and infers IN",
            "allows sequence value and matching field alias",
        ),
    )
    def test_direct_constructor_infers_value_operator(self, value, expected_operator):
        """Values select their default operators, including the no-op default."""
        config = Query(field="phenotype", **value)
        value = value.get("phenotype") if isinstance(value, dict) else value
        assert config.value == value
        assert (
            config.where.operator
            == expected_operator
            == Query(
                field="phenotype",
                value=value,
                operator=expected_operator,
            ).where.operator
        )

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            pytest.param(
                select(
                    field="phenotype",
                    value="CD8",
                    operator=Operator.EQ,
                    agg=AggregateOperator.MEAN,
                ),
                {
                    "value": "CD8",
                    "operator": Operator.EQ,
                    "aggregator": AggregateOperator.MEAN,
                },
                id="nested operator with scalar value and aggregator",
            ),
            pytest.param(
                {"value": "CD8", "operator": "in"},
                {"value": ["CD8"], "operator": Operator.IN},
                id="dict with scalar value and IN operator",
            ),
        ],
    )
    def test_accepts_nested_operator(self, operator, expected):
        """Nested operator models and mappings are accepted."""
        before = operator if isinstance(operator, Query) else dict(operator)
        config = Query(field="phenotype", **before)

        assert config.value == expected["value"]
        assert config.where.operator == expected["operator"]
        assert config.where.aggregator == expected.get("aggregator")
        assert operator == before

    def test_model_dump_and_to_dict(self):
        """Pydantic and compatibility serialization retain the flat wire shape.

        Should also drop None fields and keep kwargs.
        """
        config = Query(
            field="phenotype",
            value=None,
            operator="ne",
            join="or",
            include=False,
            aggregator="mean",
            layer_name="raw",
            kwargs={"x": 1},
        )

        assert config.model_dump()["operator"]["operator"] == Operator.NE
        assert config.model_dump(mode="json")["operator"]["operator"] == "ne"
        assert config.model_dump(mode="json")["operator"]["join"] == "or"
        assert config.model_dump(mode="json")["operator"]["aggregator"] == "mean"
        assert config.model_dump(mode="json")["layer_name"] == "raw"
        assert config.model_dump(mode="json")["kwargs"] == {"x": 1}

    def test_get_query_keys_accepts_table_and_returns_value(self):
        """`get_query_keys` returns the value for the query field in the table."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]
        config = Query(field="phenotype")

        assert config.column[0].get_query_keys(table, "test") == A.obs
        assert config.column[0].get_query_keys(table) == A.obs

    @pytest.mark.parametrize(
        ("flat_input", "error_msg"),
        [
            ({"value": "CD8"}, "cannot combine nested 'operator'"),
            ({"Operator": "eq"}, "cannot combine nested 'operator'"),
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
            Query(field="phenotype", operator={"value": "CD8"}, **flat_input)

    def test_query_token_is_distinct_and_remains_distinct_in_lifecycle(self):
        """Equal independent user inputs remain separate validation sources."""
        config_set = Query("phenotype")
        #
        assert len(config_set) == 1
        assert isinstance(config_set, Query)
        assert config_set.column[0].field == "phenotype"
        assert config_set.where[0].value is None
        #
        second = Query("phenotype")
        assert config_set == second
        assert config_set.source_token != second.source_token
        #
        copied = QueryNormalizer(query=[config_set]).query
        assert copied.source_token == config_set.source_token
        assert copied is not config_set
        #
        out = Query(config_set)
        assert isinstance(out, Query)
        assert out == config_set


class TestQueryNormalizer:
    """Tests for `QueryNormalizer` field normalization."""

    def test_constructor_with_no_input_returns_empty_normalizer(self):
        """No input returns an empty normalizer."""
        out = QueryNormalizer()

        assert not out.query
        assert not out.base_config

    def test_is_mutable_pydantic_model_with_compatible_fields(self):
        """Normalizer containers stay mutable after Pydantic conversion."""
        normalizer = QueryNormalizer(column="phenotype", base_config={"table": "cells"})
        #
        assert normalizer.query.where.column.field == "phenotype"
        normalizer.base_config["layer"] = "raw"
        normalizer.model_copy(query=Query("response"))
        assert normalizer.base_config["layer"] == "raw"
        assert normalizer.query.where.column.field == "response"
        #
        normalizer = QueryNormalizer(column="phenotype", table="cells")
        assert normalizer.query.where.column.field == "phenotype"
        assert normalizer.base_config == {"table": "cells"}

    def test_constructor_rejects_invalid_outer_type(self):
        """Invalid outer target configs raise TypeError."""
        with pytest.raises(TypeError, match="must be None"):
            QueryNormalizer(column=123)

        # Normalize requires mappings or existing normalizers.
        with pytest.raises(ValidationError, match="Input should be a valid dictionary"):
            QueryNormalizer.model_validate(123)
