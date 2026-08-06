"""Tests for operator construction in ``sidus.tools.query._types``.

Two seams: how the operator enums resolve raw input, and ``islogical``, which is
the only behavior this module adds on top of the shared enum bases.

``Operator`` and ``LogicalOperator`` share ``BaseStrEnumWithAlias``, so the
resolution rules are asserted once, on ``Operator``. ``AggregateOperator`` is a
plain ``BaseStrEnum`` with a different ``_missing_``, so it carries its own case.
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
            (AggregateOperator, "all", AggregateOperator.ALL),
        ],
        ids=[
            "from-value",
            "from-alias",
            "from-uppercase-value",
            "from-an-existing-member",
            "aggregate-has-no-aliases",
        ],
    )
    def test_operator_resolves_raw_input(self, enum_cls, raw_operator, expected):
        """A value, an alias, or an existing member all resolve to that member.

        Values are matched case-insensitively, so a query may spell an operator
        however the caller wrote it.
        """
        assert enum_cls(raw_operator) == expected


class TestIsLogical:
    """``islogical`` answers "is this key a grouping?" without raising."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(None, None, id="none"),
            pytest.param("phenotype", None, id="a-field-name-is-not-an-operator"),
            pytest.param("&", LogicalOperator.AND, id="alias"),
        ],
    )
    def test_islogical_resolves_or_declines(self, value, expected):
        """Unlike calling the enum, an unrecognized value is ``None``, not a raise.

        That is what lets :meth:`Select._logical_group` test a mapping key
        without catching ``ValueError``. The recognized-value case is exercised
        throughout ``test__expr.py``'s logical-grouping tests.
        """
        assert LogicalOperator.islogical(value) is expected
