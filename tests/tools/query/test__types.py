"""Tests for the query types in sidus.tools.query._types."""

import pytest

from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestQueryOperations:
    """Tests for query and logical operator normalization helpers."""

    @pytest.mark.parametrize(
        ("enum_cls", "raw_operator", "expected"),
        [
            (Operator, "eq", Operator.EQ),
            (Operator, "==", Operator.EQ),
            (Operator, "IN", Operator.IN),
            (Operator, Operator.GT, Operator.GT),
            (LogicalOperator, "and", LogicalOperator.AND),
            (LogicalOperator, "&", LogicalOperator.AND),
            (LogicalOperator, "xor", LogicalOperator.XOR),
            (AggregateOperator, "all", AggregateOperator.ALL),
        ],
        ids=[
            "operation - check the value of an enum",
            "operation - check a string value as the first alias",
            "operation - check a string value in upper case (case insensitive)",
            "operation - check an enum value",
            "logical - check the value of an enum",
            "logical - check a string value as the first alias",
            "logical - check a string value for the or not operator",
            "aggregator - check the value of an aggregator enum",
        ],
    )
    def test_operator_normalizes_when_valid_input(self, enum_cls, raw_operator, expected):
        """String, alias, and enum inputs normalize to operators."""
        assert enum_cls(raw_operator) == expected
