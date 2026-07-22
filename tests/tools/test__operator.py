"""tests for sidus.tools._operator.py."""

import pytest

from sidus.tools._operator import LogicalOperation, Operation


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
