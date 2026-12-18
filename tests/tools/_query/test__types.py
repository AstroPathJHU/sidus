"""Tests for the operator vocabularies in ``sidus.tools._query._types``.

Covers value/alias resolution, inherited from ``sidus.shared._enums`` and pinned
here at its only tested seam, and the two behaviors this module adds: ``islogical``
and the dtype a reduced column takes.
"""

import numpy as np
import pytest
from pandas.api.types import pandas_dtype

from sidus.tools._query._types import AggregateOperator, JoinType, LogicalOperator, Operator


class TestOperatorConstruction:
    """Every operator enum resolves strings, aliases, and members alike."""

    @pytest.mark.parametrize(
        "enum_cls",
        [Operator, LogicalOperator, AggregateOperator, JoinType],
        ids=["comparison", "logical", "aggregate", "join"],
    )
    def test_every_member_resolves_when_spelled_any_way(self, enum_cls):
        """Each member answers to itself, its value, its uppercase value, and its alias."""
        for member in enum_cls:
            assert enum_cls(member) is member
            assert enum_cls(member.value) is member
            assert enum_cls(member.value.upper()) is member
            assert enum_cls(getattr(member, "alias", member.value)) is member


class TestOperatorRejection:
    """An unknown operator is refused with the vocabulary's name."""

    @pytest.mark.parametrize(
        "enum_cls",
        [Operator, LogicalOperator, AggregateOperator, JoinType],
        ids=["comparison", "logical", "aggregate", "join"],
    )
    def test_raises_a_vocabulary_error_when_the_operator_is_unknown(self, enum_cls):
        """An unknown value raises an error naming the enum and the value."""
        with pytest.raises(ValueError, match=f"Invalid {enum_cls.__name__} 'bogus'"):
            enum_cls("bogus")


class TestIsLogical:
    """``islogical`` answers "is this key a grouping?" without raising."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, None),
            ("phenotype", None),
            ("&", LogicalOperator.AND),
            ("and", LogicalOperator.AND),
            ("AND", LogicalOperator.AND),
        ],
        ids=["none", "a-field-name", "alias", "canonical-value", "uppercase-value"],
    )
    def test_islogical_resolves_when_recognized_and_is_none_otherwise(self, value, expected):
        """A value, alias, or uppercase value resolves; an unrecognized one is ``None``."""
        assert LogicalOperator.islogical(value) is expected


class TestReducedDtype:
    """``reduced_dtype`` fixes a reduced column's dtype by operator."""

    @pytest.mark.parametrize(
        ("op", "dtype", "expected"),
        [
            pytest.param("count", np.float64, np.int64, id="count-is-integer"),
            pytest.param("nunique", np.float64, np.int64, id="nunique-is-integer"),
            pytest.param("any", np.int64, np.bool_, id="any-is-boolean"),
            pytest.param("all", np.float64, np.bool_, id="all-is-boolean"),
            pytest.param("sum", np.int32, np.int64, id="sum-keeps-integers-integer"),
            pytest.param("sum", np.bool_, np.int64, id="sum-counts-booleans"),
            pytest.param("sum", np.float32, np.float64, id="sum-of-floats-is-float64"),
            pytest.param("sum", np.uint64, np.float64, id="sum-of-uint64-is-float64"),
            pytest.param("sum", "UInt64", np.float64, id="sum-of-nullable-uint64-is-float64"),
            pytest.param("mean", np.int64, np.float64, id="mean-is-float64"),
        ],
    )
    def test_reduced_dtype_follows_operator_when_reduced(self, op, dtype, expected):
        """``count`` and ``nunique`` give integers, ``any`` and ``all`` booleans.

        ``mean`` is a float; a ``NaN`` identity needs one, so ``sum`` alone keeps integers,
        all but ``uint64``, whose sum can pass the ``int64`` range.
        """
        reduced = AggregateOperator.reduced_dtype(AggregateOperator(op), pandas_dtype(dtype))
        assert reduced == expected
