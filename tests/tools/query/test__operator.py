"""tests for sidus.tools._operator.py."""

import numpy as np
import pytest
from pydantic import ValidationError

from sidus.tools.query._operator import LogicalOperation, Operation, QueryOperator


class TestQueryOperations:
    """Tests for query and logical operator normalization helpers."""

    @pytest.mark.parametrize(
        ("enum_cls", "raw_operator", "expected"),
        [
            (Operation, "eq", Operation.EQ),
            (Operation, "==", Operation.EQ),
            (Operation, "IN", Operation.IN),
            (Operation, Operation.GT, Operation.GT),
            (LogicalOperation, "and", LogicalOperation.AND),
            (LogicalOperation, "&", LogicalOperation.AND),
            (LogicalOperation, "xor", LogicalOperation.XOR),
        ],
        ids=[
            "check the value of an enum",
            "check a string value as the first alias",
            "check a string value in upper case (case insensitive)",
            "check an enum value",
            "check the value of a logical enum",
            "check a string value as the first alias",
            "check a string value for the or not operator",
        ],
    )
    def test_operator_normalizes_when_valid_input(self, enum_cls, raw_operator, expected):
        """String, alias, and enum inputs normalize to operators."""
        assert enum_cls(raw_operator) == expected


class TestQueryOperatorConstruction:
    """Tests for query operator validation and mask application."""

    def test_normalizes_explicit_none_defaults(self):
        """Explicit None values use the inferred operation and default join."""
        operator = QueryOperator(value=["CD8"], operation=None, join=None)
        assert operator.operation == Operation.IN
        assert operator.join == LogicalOperation.AND

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), ("*", True), ("CD8", False), ([[np.array([1, 2])]], False)],
    )
    def test_is_noop_returns_expected_value_for_query_value(self, value, expected):
        """None and wildcard values are unconstrained queries."""
        assert QueryOperator(value=value).is_noop() is expected

    def test_normalizes_scalar_value_to_list_when_operation_is_in(self):
        """Explicit IN queries convert scalar values to one-item lists."""
        operator = QueryOperator(value="CD8", operation="in")
        assert operator.operation == Operation.IN
        assert operator.value == ["CD8"]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ({"value": "CD8", "unknown": True}, "Extra inputs are not permitted"),
            ({"value": "CD8", "operation": "not"}, "Invalid query operator 'not'"),
            ({"value": ["CD8", "CD4"], "operation": "eq"}, "a single scalar value"),
            ({"value": "high", "operation": "gt"}, "a single numeric value"),
            ({"value": ["CD8"], "operation": "between"}, "sequence of two"),
            ({"value": "1,2", "operation": "between"}, "sequence of two"),
            ({"value": [1], "operation": "between"}, "sequence of two"),
            ({"value": [1, 2, 3], "operation": "between"}, "sequence of two"),
        ],
    )
    def test_raises_expected_error_when_query_operator_is_invalid(self, value, expected):
        """Invalid query operators raise the expected error."""
        with pytest.raises(ValidationError, match=expected):
            QueryOperator(**value)

    @pytest.mark.parametrize("operation", ["bitwise_and", "bitwise_or"])
    def test_raises_not_implemented_error_when_operation_is_bitwise(self, operation):
        """Bitwise query operations are intentionally not implemented."""
        with pytest.raises(NotImplementedError, match="not implemented"):
            QueryOperator(value=1, operation=operation)


class TestQueryOperatorNumpy:
    """Tests for query operator mask application."""

    @pytest.mark.parametrize(
        ("operation", "expected"),
        [
            ("eq", [False, True, False]),
            ("ne", [True, False, True]),
            ("gt", [False, False, True]),
            ("ge", [False, True, True]),
            ("lt", [True, False, False]),
            ("le", [True, True, False]),
        ],
    )
    def test_apply_returns_expected_mask_for_scalar_operation(self, operation, expected):
        """Supported scalar operations return value-level boolean masks."""
        out = QueryOperator(value=2, operation=operation).apply(np.array([1, 2, 3]))

        np.testing.assert_array_equal(out, np.array(expected))

    def test_apply_returns_expected_mask_when_operation_is_between(self):
        """BETWEEN applies inclusive lower and upper bounds."""
        out = QueryOperator(value=[2, 4], operation="between").apply(np.array([1, 2, 3, 4, 5]))
        np.testing.assert_array_equal(out, np.array([False, True, True, True, False]))


class TestQueryOperatorJoins:
    """Tests for query operator join application."""

    @pytest.mark.parametrize(
        ("join", "expected"),
        [("and", [False, False, True]), ("or", [True, True, True]), ("xor", [True, True, False])],
    )
    def test_apply_join_returns_expected_mask_for_binary_join(self, join, expected):
        """Binary logical joins combine this and existing query masks."""
        values = np.array([True, False, True])
        other = np.array([False, True, True])
        out = QueryOperator(value=2, join=join).apply_join(values, other)
        np.testing.assert_array_equal(out, np.array(expected))
