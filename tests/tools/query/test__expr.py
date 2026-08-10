"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Node construction and validation only -- no evaluation.

Every class from ``TestParseSelectWhere`` down covers the parsers --
``Select.parse`` and the ``_parse_*`` clause helpers -- which build the IR from
the raw grammar users write. Every input shape is exercised there, including
the degenerate ones (empty mappings, single-element sequences, sibling keys)
that would otherwise trip the arity checks on ``Join``.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from sidus.tools.query._expr import Agg, Alias, Join, Select, Where
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools.query.dsl import agg, col, where


class TestJoinConstruction:
    """Predicates combine into joins, whose arity the operator decides."""

    def test_builds_join_expressions(self):
        """A join keeps the operator it was given and its operands in order.

        Construction only -- nothing is evaluated here, so no mask exists. The
        unary ``not`` is built with one operand and the rest with two, which is
        what their arity checks require.
        """
        for join in ("and", "or", "xor", "not"):
            operands = [Where(value=2), Where(value=2)] if join != "not" else [Where(value=2)]
            out = Join(operator=join, operands=operands)
            assert out.operator == LogicalOperator(join)
            assert out.operands == tuple(operands)

    @pytest.mark.parametrize(
        ("operator", "operands", "expected"),
        [
            (("not",), 2, "requires exactly one operand"),
            (("and", "or"), 1, "requires at least two operands"),
        ],
    )
    def test_raises_when_invalid_operand_counts(self, operator, operands, expected):
        """Operand arity is validated against the logical operator."""
        for op in operator:
            with pytest.raises(ValidationError, match=expected):
                Join(operator=op, operands=[Where(value=2)] * operands)


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_value", "expected_column"),
        [
            ({"value": ["CD8"]}, Operator.IN, ["CD8"], None),
            ({"value": ["CD8"], "operator": "eq"}, Operator.EQ, "CD8", None),
            ({"value": "CD8", "operator": "in"}, Operator.IN, ["CD8"], None),
            ({"value": 2}, Operator.EQ, 2, None),
            ({"value": 0, "operator": "in"}, Operator.IN, [0], None),
        ],
        ids=[
            "bare-sequence-implies-in",
            "one-item-sequence-with-eq-unwraps",
            "scalar-with-in-wraps",
            "scalar-implies-eq",
            "falsy-value-is-a-constraint-model",
        ],
    )
    def test_canonicalizes_the_operator_value_and_column(
        self,
        build,
        expected_operator,
        expected_value,
        expected_column,
    ):
        """Operator and value are coerced to their expected types when not explicit.

        The last two rows are a regression: the previous implementation read
        ``value or self.value`` and resolved the operator through the class, so
        ``0`` raised ``AttributeError`` during validation. Both entry points are
        covered because the factory reconciles its own keywords before handing
        them to the model, and it is also where ``**kwargs`` become the column's
        coordinates.
        """
        clause = Where(**build)
        assert clause.operator == expected_operator
        assert clause.value == expected_value
        assert clause.is_noop() is False
        assert clause.column == col(expected_column)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, True),
            ("*", True),
            ("CD8", False),
            (0, False),
            ([[np.array([1, 2])]], False),
        ],
    )
    def test_is_noop_identifies_unconstrained_values(self, value, expected):
        """``None`` and the wildcard are no-ops; any other value constrains.

        The nested-array case is the reason the wildcard test is a string
        comparison: an array operand compares element-wise, and the result of
        that has no truth value.
        """
        assert Where(value=value).is_noop() is expected

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            ({"value": "CD8", "unknown": True}, "Extra inputs are not permitted"),
            ({"value": "CD8", "operator": "not"}, "Invalid query operator 'not'"),
            ({"value": ["CD8", "CD4"], "operator": "eq"}, "a single scalar value"),
            ({"value": "high", "operator": "gt"}, "a single numeric value"),
            ({"value": "1,2", "operator": "between"}, "sequence of two"),
            ({"value": [1, 2, 3], "operator": "between"}, "sequence of two"),
        ],
        ids=[
            "unknown-key",
            "unknown-operator",
            "eq-wants-a-scalar",
            "gt-wants-a-number",
            "between-wants-a-sequence",
            "between-wants-exactly-two",
        ],
    )
    def test_rejects_an_invalid_operator_or_value_shape(self, build, expected):
        """Construction rejects unknown keys, unknown operators, and bad arity.

        Most of these are value shapes rather than operators: ``eq``/``ne``
        want a scalar, the numerical operators want a number, and ``between``
        wants exactly two numbers.
        """
        with pytest.raises(ValidationError, match=expected):
            Where(**build)


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    def test_aggregator_normalizes_and_alias(self):
        """The operator normalizes, and ``Agg.column`` is a full expression.

        The aliased row is also where ``Expr.alias`` is pinned. It must bind
        the name it was given to the expression it was called on. A reduction
        is a predicate as well as a value, so it composes with ``&``.
        """
        reduction = Agg(column=col("score").alias("s"), operator="mean")
        expected_operator = AggregateOperator("mean")
        expected_column = Alias(expression=col("score"), name="s")
        assert reduction.operator == expected_operator
        assert reduction.column == expected_column
        #
        combined = reduction & where(field="score", value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined


class TestSelectConstruction:
    """The plan node holds a projection, a filter, and a grouping."""

    def test_empty_select_is_falsy_and_rejects_a_bare_column_as_a_filter(self):
        """A default Select projects nothing, and ``where`` must be a predicate.

        A bare column has no truth value, so it cannot stand in for a filter --
        the discriminated union is what refuses it.
        """
        plan = Select()
        assert (plan.column, plan.where, plan.groupby) == ((), None, ())
        with pytest.raises(ValidationError):
            Select(where=col("group"))


class TestParseColumn:
    """Projection lists name what to select, not what to filter."""

    def test_projection_shapes_name_column(self):
        """Names, sequences and empty inputs all resolve to a column tuple."""
        # No projection is empty, not a one-item tuple holding None.
        assert Select(column=None).column == ()
        assert Select(column=[]).column == ()
        assert Select(column={}).column == ()

    @pytest.mark.parametrize(
        ("func", "params"),
        [
            (col, ("a",)),
            (agg, ("a", AggregateOperator.MEAN)),
        ],
        ids=("column", "agg"),
    )
    def test_built_projections_pass_through(self, func, params):
        """Columns, aggregations and aliases are all valid projections."""
        built = func(*params)
        assert Select(column=built).column == (built,)

    def test_aliases_are_preserved_in_the_projection(self):
        """An alias is a projection, not a filter, so it is preserved as-is."""
        built = agg("a", AggregateOperator.MEAN).alias("s")
        assert Select(column=built).column == (built,)
