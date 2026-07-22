"""tests for sidus.tools._operator.py."""

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from sidus.tools._operator import LogicalOperation, Operation, QueryOperator


class TestQueryOperators:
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

    @pytest.mark.parametrize("operator", ["not", "~"])
    def test_logical_not_operator_is_not_supported(self, operator):
        """Unary NOT is not a supported logical join operator."""
        with pytest.raises(ValueError, match="Invalid query operator"):
            LogicalOperation(operator)


class TestQueryOperator:
    """Tests for query operator validation and mask application."""

    def test_is_pydantic_model(self):
        """Query operators are Pydantic models for safe nested validation."""
        assert issubclass(QueryOperator, BaseModel)

    def test_model_dump_preserves_enums_and_json_uses_canonical_strings(self):
        """Model serialization retains Python enums and uses JSON values."""
        operator = QueryOperator(value="CD8", operation="eq", join="or")

        assert operator.model_dump() == {
            "value": "CD8",
            "operation": Operation.EQ,
            "join": LogicalOperation.OR,
            "include": True,
        }
        assert operator.model_dump(mode="json") == {
            "value": "CD8",
            "operation": "eq",
            "join": "or",
            "include": True,
        }

    def test_normalizes_explicit_none_defaults(self):
        """Explicit None values use the inferred operation and default join."""
        operator = QueryOperator(value=["CD8"], operation=None, join=None)

        assert operator.operation == Operation.IN
        assert operator.join == LogicalOperation.AND

    def test_rejects_extra_fields(self):
        """Unknown fields fail validation instead of being silently ignored."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            QueryOperator(value="CD8", unknown=True)

    def test_raises_validation_error_when_assigning_to_frozen_field(self):
        """Query operator fields cannot be changed after validation."""
        operator = QueryOperator(value="CD8")

        with pytest.raises(ValidationError, match="Instance is frozen"):
            operator.value = "CD4"

    def test_revalidates_unchecked_constructed_instance(self):
        """Model validation rejects invalid instances built without validation."""
        unchecked = QueryOperator.model_construct(
            value=["CD8"],
            operation=Operation.EQ,
            join=LogicalOperation.AND,
            include=True,
        )

        with pytest.raises(ValidationError, match="require a scalar value"):
            QueryOperator.model_validate(unchecked)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), ("*", True), ("CD8", False)],
    )
    def test_is_noop_returns_expected_value_for_query_value(self, value, expected):
        """None and wildcard values are unconstrained queries."""
        assert QueryOperator(value=value).is_noop() is expected

    def test_is_noop_returns_false_for_array_value(self):
        """Array-like values do not trigger an ambiguous wildcard check."""
        assert not QueryOperator(value=np.array([1, 2])).is_noop()

    def test_normalizes_scalar_value_to_list_when_operation_is_in(self):
        """Explicit IN queries convert scalar values to one-item lists."""
        operator = QueryOperator(value="CD8", operation="in")

        assert operator.operation == Operation.IN
        assert operator.value == ["CD8"]

    def test_raises_validation_error_when_join_operator_is_invalid(self):
        """Removed or unknown join operators fail during normalization."""
        with pytest.raises(ValidationError, match="Invalid query operator"):
            QueryOperator(value=1, join="not")

    def test_raises_validation_error_when_eq_value_is_a_sequence(self):
        """Explicit EQ queries require scalar values."""
        with pytest.raises(ValidationError, match="require a scalar value"):
            QueryOperator(value=["CD8"], operation="eq")

    @pytest.mark.parametrize("operation", ["gt", "ge", "lt", "le"])
    def test_raises_type_error_when_comparison_value_is_not_numeric(self, operation):
        """Comparison queries require numeric values."""
        with pytest.raises(TypeError, match="require a numeric value"):
            QueryOperator(value="high", operation=operation)

    @pytest.mark.parametrize("value", [[1], [1, 2, 3], [1, "high"], "1,2"])
    def test_raises_validation_error_when_between_value_is_invalid(self, value):
        """BETWEEN queries require exactly two numeric values."""
        with pytest.raises(ValidationError, match="sequence of two"):
            QueryOperator(value=value, operation="between")

    @pytest.mark.parametrize("operation", ["bitwise_and", "bitwise_or"])
    def test_raises_not_implemented_error_when_operation_is_bitwise(self, operation):
        """Bitwise query operations are intentionally not implemented."""
        with pytest.raises(NotImplementedError, match="not implemented"):
            QueryOperator(value=1, operation=operation)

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
        out = QueryOperator(value=[2, 4], operation="between").apply(
            np.array([1, 2, 3, 4, 5])
        )

        np.testing.assert_array_equal(out, np.array([False, True, True, True, False]))

    @pytest.mark.parametrize(
        ("join", "expected"),
        [
            ("and", [False, False, True]),
            ("or", [True, True, True]),
            ("xor", [True, True, False]),
        ],
    )
    def test_apply_join_returns_expected_mask_for_binary_join(self, join, expected):
        """Binary logical joins combine this and existing query masks."""
        values = np.array([True, False, True])
        other = np.array([False, True, True])

        out = QueryOperator(value=2, join=join).apply_join(values, other)

        np.testing.assert_array_equal(out, np.array(expected))
