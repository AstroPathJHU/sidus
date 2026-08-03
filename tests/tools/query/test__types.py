"""Tests for operator construction in ``sidus.tools.query._types``.

Covers only how the three operator enums resolve loose input. ``islogical`` is
exercised indirectly, through the logical-grouping cases in ``test__expr.py``.
"""

import pytest

from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestOperatorConstruction:
    """Every operator enum resolves strings, aliases, and members alike."""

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
            "operator-from-value",
            "operator-from-alias",
            "operator-from-uppercase-value",
            "operator-from-member",
            "logical-from-value",
            "logical-from-alias",
            "logical-from-value-xor",
            "aggregate-from-value",
        ],
    )
    def test_operator_resolves_loose_input(self, enum_cls, raw_operator, expected):
        """A value, an alias, or an existing member all resolve to that member.

        Values are matched case-insensitively, so a query may spell an operator
        however the caller wrote it.
        """
        assert enum_cls(raw_operator) == expected
