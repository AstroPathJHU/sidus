"""Tests for the operator vocabularies in ``sidus.tools.query._types``.

Two seams: how the operator enums resolve raw input, and ``islogical``, the only
behavior this module adds on top of the shared enum bases in
``sidus.shared._enums``. Those bases have no test module of their own, so their
rules -- case-insensitive values, symbolic aliases, and the two different
``_missing_`` failure modes -- are pinned here.

``Operator`` and ``LogicalOperator`` share ``BaseStrEnumWithAlias``, so the
resolution rules are asserted across both, including the ``"&"`` and ``"|"``
spellings the two vocabularies share and resolve differently.
``AggregateOperator`` is a plain ``BaseStrEnum`` with a different ``_missing_``,
so it rides along in the same parametrizations and carries its own rejection
case. Grouping is therefore by behavior rather than by source order.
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
            (Operator, "not_isin", Operator.NOT_IN),
            (Operator, "btwn", Operator.BETWEEN),
            (LogicalOperator, "xor", LogicalOperator.XOR),
            (LogicalOperator, "~", LogicalOperator.NOT),
            (AggregateOperator, "all", AggregateOperator.ALL),
            (AggregateOperator, "MEAN", AggregateOperator.MEAN),
        ],
        ids=[
            "from-value",
            "from-alias",
            "from-uppercase-value",
            "from-an-existing-member",
            "a-word-alias-rather-than-a-symbol",
            "an-abbreviated-alias",
            "a-logical-value",
            "a-logical-alias",
            "aggregate-has-no-aliases",
            "aggregate-is-case-insensitive-too",
        ],
    )
    def test_operator_resolves_raw_input(self, enum_cls, raw_operator, expected):
        """A value, an alias, or an existing member all resolve to that member.

        Values are matched case-insensitively, so a query may spell an operator
        however the caller wrote it. An alias is not always punctuation --
        ``isin`` is aliased ``in`` and ``not_in`` is aliased ``not_isin``.
        """
        assert enum_cls(raw_operator) == expected

    @pytest.mark.parametrize(
        "enum_cls", [Operator, LogicalOperator], ids=["comparison", "logical"]
    )
    def test_every_member_resolves_from_both_spellings(self, enum_cls):
        """Each member answers to its value, its alias, and either uppercased.

        Asserted over the whole vocabulary rather than a sample, so adding a
        member without an alias, or with one that collides, fails here.
        """
        for member in enum_cls:
            assert enum_cls(member.value) is member
            assert enum_cls(member.group) is member
            assert enum_cls(member.value.upper()) is member

    @pytest.mark.parametrize(
        ("enum_cls", "symbol", "expected"),
        [
            (Operator, "&", Operator.BITWISE_AND),
            (Operator, "|", Operator.BITWISE_OR),
            (LogicalOperator, "&", LogicalOperator.AND),
            (LogicalOperator, "|", LogicalOperator.OR),
        ],
        ids=[
            "ampersand-is-bitwise",
            "pipe-is-bitwise",
            "ampersand-is-logical",
            "pipe-is-logical",
        ],
    )
    def test_an_alias_resolves_per_enum_when_the_spellings_collide(
        self, enum_cls, symbol, expected
    ):
        """``&`` and ``|`` name a member of both alias vocabularies.

        The enum a caller constructs decides which, never the symbol, so the
        same character is an elementwise comparison in a clause's operator and
        a boolean join as a mapping key.
        """
        assert enum_cls(symbol) is expected


class TestOperatorRejection:
    """An unknown operator fails differently depending on the enum's base."""

    @pytest.mark.parametrize(
        "enum_cls", [Operator, LogicalOperator], ids=["comparison", "logical"]
    )
    def test_raises_a_vocabulary_error_when_the_operator_is_unknown(self, enum_cls):
        """An alias enum names the value and lists both spellings of every member."""
        with pytest.raises(ValueError, match="Invalid query operator 'bogus'"):
            enum_cls("bogus")

    def test_raises_the_stock_enum_error_when_a_reduction_is_unknown(self):
        """``AggregateOperator`` declares no aliases, so it fails as a plain enum.

        Its base returns ``None`` from ``_missing_`` rather than raising, which
        is what leaves the stock message in place.
        """
        with pytest.raises(ValueError, match="is not a valid AggregateOperator"):
            AggregateOperator("bogus")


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
            pytest.param("^", LogicalOperator.XOR, id="xor-alias"),
            pytest.param(Operator.BITWISE_AND, None, id="another-enums-member"),
        ],
    )
    def test_islogical_resolves_or_declines(self, value, expected):
        """Unlike calling the enum, an unrecognized value is ``None``, not a raise.

        That is what lets ``_ParseQueryInput._walk_mapping`` in
        ``sidus.tools.query._parser`` test a mapping key without catching
        ``ValueError``. The recognized values are exercised end to end by the
        logical-grouping tests in ``test_dsl.py``.

        ``Operator.BITWISE_AND`` declines despite sharing the ``&`` alias: the
        test is equality against these values, and its own value is
        ``bitwise_and``.
        """
        assert LogicalOperator.islogical(value) is expected
