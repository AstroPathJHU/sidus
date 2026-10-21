"""Tests for the operator vocabularies in ``sidus.tools._query._types``.

Covers value/alias resolution, inherited from ``sidus.shared._enums`` and pinned
here at its only tested seam, and ``islogical``, the one behavior this module adds.
"""

import pytest

from sidus.tools._query._types import AggregateOperator, JoinType, LogicalOperator, Operator


class TestOperatorConstruction:
    """Every operator enum resolves strings, aliases, and members alike."""

    @pytest.mark.parametrize(
        "enum_cls",
        [Operator, LogicalOperator, AggregateOperator, JoinType],
        ids=["comparison", "logical", "aggregate", "join"],
    )
    def test_every_member_resolves_when_spelled_as_value_alias_uppercase_or_member(
        self, enum_cls
    ):
        """Each member answers to its value, its alias when it carries one, uppercase, and itself.

        Asserted over the whole vocabulary rather than a sample, so adding a
        member without an alias, or with one that collides, fails here.
        """
        for member in enum_cls:
            assert enum_cls(member) is member
            assert enum_cls(member.value) is member
            assert enum_cls(member.value.upper()) is member
            assert enum_cls(getattr(member, "alias", member.value)) is member

    def test_an_alias_resolves_per_enum_when_the_spellings_collide(self):
        """``&`` names a member of both alias vocabularies.

        The enum a caller constructs decides which, never the symbol, so the
        same character is an elementwise comparison in a clause's operator and
        a boolean logical operation as a mapping key.
        """
        assert Operator("&") is Operator.BITWISE_AND
        assert LogicalOperator("&") is LogicalOperator.AND


class TestOperatorRejection:
    """An unknown operator fails differently depending on the enum's base."""

    @pytest.mark.parametrize(
        "enum_cls",
        [Operator, LogicalOperator, AggregateOperator, JoinType],
        ids=["comparison", "logical", "aggregate", "join"],
    )
    def test_raises_a_vocabulary_error_when_the_operator_is_unknown(self, enum_cls):
        """An alias enum names the value and lists both spellings of every member."""
        with pytest.raises(ValueError, match=f"Invalid {enum_cls.__name__} 'bogus'"):
            enum_cls("bogus")


class TestIsLogical:
    """``islogical`` answers "is this key a grouping?" without raising."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(None, None, id="none"),
            pytest.param("phenotype", None, id="a-field-name-is-not-an-operator"),
            pytest.param("&", LogicalOperator.AND, id="alias"),
            pytest.param("and", LogicalOperator.AND, id="canonical-value"),
            pytest.param("AND", LogicalOperator.AND, id="uppercase-value"),
            pytest.param(LogicalOperator.NOT, LogicalOperator.NOT, id="member"),
            pytest.param("~", LogicalOperator.NOT, id="not-alias"),
            pytest.param(Operator.BITWISE_AND, None, id="another-enums-member"),
        ],
    )
    def test_islogical_resolves_the_member_when_recognized_and_declines_otherwise(
        self, value, expected
    ):
        """Unlike calling the enum, an unrecognized value is ``None``, not a raise.

        ``Operator.BITWISE_AND`` declines despite sharing the ``&`` alias: this
        checks equality against ``LogicalOperator`` members, not aliases.
        """
        assert LogicalOperator.islogical(value) is expected
