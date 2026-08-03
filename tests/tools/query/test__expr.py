"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Node construction and validation only -- no evaluation. Structural guarantees
about the IR as a whole (backend neutrality, compiler completeness,
serialization) live in ``test__boundaries.py``.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Join,
    Select,
    Where,
    agg,
    and_,
    col,
    not_,
    or_,
    select,
    where,
)
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestWhereConstruction:
    """Tests for comparison construction and value canonicalization."""

    def test_normalizes_explicit_none_defaults(self):
        """Explicit None operators fall back to the value-inferred operator."""
        assert Where(value=["CD8"], operator=None).operator == Operator.IN
        assert Where(value=["CD8"]).operator == Operator.IN

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), ("*", True), ("CD8", False), ([[np.array([1, 2])]], False)],
    )
    def test_is_noop_returns_expected_value_for_query_value(self, value, expected):
        """None and wildcard values are unconstrained queries."""
        assert Where(value=value).is_noop() is expected

    def test_normalizes_scalar_value_to_list_when_operation_is_in(self):
        """Explicit IN queries convert scalar values to one-item lists."""
        clause = Where(value="CD8", operator="in")
        assert clause.operator == Operator.IN
        assert clause.value == ["CD8"]

    @pytest.mark.parametrize(
        ("value", "operator", "expected_operator", "expected_value"),
        [
            (["CD8"], None, Operator.IN, ["CD8"]),
            ("CD8", "in", Operator.IN, ["CD8"]),
            (["CD8"], "eq", Operator.EQ, "CD8"),
            (2, None, Operator.EQ, 2),
        ],
        ids=("bare sequence", "scalar with IN", "one-item sequence with EQ", "scalar"),
    )
    def test_canonicalizes_operator_and_value(
        self, value, operator, expected_operator, expected_value
    ):
        """Sequence-ness and operator arity are reconciled at construction."""
        clause = Where(value=value, operator=operator)
        assert clause.operator == expected_operator
        assert clause.value == expected_value

    def test_is_noop_handles_falsy_values(self):
        """A falsy-but-real value is a constraint, not a no-op.

        Regression: the previous implementation read ``value or self.value``
        and resolved the operator through the class, so ``0`` raised
        ``AttributeError`` during validation.
        """
        clause = Where(value=0, operator="in")
        assert clause.is_noop() is False
        assert clause.value == [0]

    def test_zero_survives_operator_inference_through_the_factory(self):
        """The same falsy case through the public factory."""
        assert where(field="score", value=0, operator="in").value == [0]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ({"value": "CD8", "unknown": True}, "Extra inputs are not permitted"),
            ({"value": "CD8", "operator": "not"}, "Invalid query operator 'not'"),
            ({"value": ["CD8", "CD4"], "operator": "eq"}, "a single scalar value"),
            ({"value": ["CD8", "CD4"], "operator": "ne"}, "a single scalar value"),
            ({"value": "high", "operator": "gt"}, "a single numeric value"),
            ({"value": ["CD8"], "operator": "between"}, "sequence of two"),
            ({"value": "1,2", "operator": "between"}, "sequence of two"),
            ({"value": [1], "operator": "between"}, "sequence of two"),
            ({"value": [1, 2, 3], "operator": "between"}, "sequence of two"),
        ],
    )
    def test_raises_expected_error_when_query_operator_is_invalid(self, value, expected):
        """Invalid query operators raise the expected error."""
        with pytest.raises(ValidationError, match=expected):
            Where(**value)

    @pytest.mark.parametrize(
        ("operation", "value"),
        [
            ("eq", 2),
            ("ne", 2),
            ("gt", 2),
            ("ge", 2),
            ("lt", 2),
            ("le", 2),
            ("in", [1, 3]),
            ("not_in", [1, 3]),
            ("between", [1, 2]),
        ],
    )
    def test_builds_where_expressions(self, operation, value):
        """Every supported operator constructs with a compatible value."""
        out = Where(value=value, operator=operation)
        assert out.value == value
        assert out.operator == Operator(operation)

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_build_noop_queries(self, value):
        """No-op values construct without imposing a constraint."""
        assert Where(value=value).is_noop() is True

    def test_factory_attaches_the_column(self):
        """``where()`` builds the column from its keyword arguments."""
        clause = where(field="gene", value="A", table_key="var")
        assert clause.column == col(field="gene", table_key="var")


class TestJoinConstruction:
    """Tests for boolean combination of predicates."""

    @pytest.mark.parametrize("join", ["and", "or", "xor", "not"])
    def test_builds_join_expressions(self, join):
        """Binary logical joins combine this and existing query masks."""
        operands = [Where(value=2), Where(value=2)] if join != "not" else [Where(value=2)]
        out = Join(operator=join, operands=operands)
        assert out.operator == LogicalOperator(join)
        assert out.operands == tuple(operands)

    @pytest.mark.parametrize(
        ("operator", "operands", "expected"),
        [
            ("not", 2, "requires exactly one operand"),
            ("and", 1, "requires at least two operands"),
            ("or", 1, "requires at least two operands"),
        ],
    )
    def test_rejects_invalid_operand_counts(self, operator, operands, expected):
        """Operand arity is validated against the logical operator."""
        with pytest.raises(ValidationError, match=expected):
            Join(operator=operator, operands=[Where(value=2)] * operands)

    def test_operators_build_joins(self):
        """``&``, ``|`` and ``~`` compose predicates."""
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert (left & right).operator == LogicalOperator.AND
        assert (left | right).operator == LogicalOperator.OR
        assert (~left).operator == LogicalOperator.NOT

    def test_helper_functions_match_operator_syntax(self):
        """``and_``/``or_``/``not_`` are equivalent to the dunder operators."""
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert and_(left, right) == (left & right)
        assert or_(left, right) == (left | right)
        assert not_(left) == (~left)

    def test_predicates_reject_truth_testing(self):
        """A bare ``and``/``or`` on a predicate is a mistake, not a mask."""
        with pytest.raises(TypeError, match="Use &"):
            bool(where(field="a", value=1))

    def test_nested_joins_preserve_concrete_operand_types(self):
        """A join of joins keeps its children discriminated."""
        inner = and_(where(field="a", value=1), where(field="b", value=2))
        outer = or_(inner, where(field="c", value=3))
        assert isinstance(outer.operands[0], Join)
        assert isinstance(outer.operands[1], Where)


class TestAggConstruction:
    """Tests for reduction expressions."""

    @pytest.mark.parametrize(
        ("aggregator", "column", "expected_column"),
        [
            (AggregateOperator.ALL, {"field": "a"}, "a"),
            (AggregateOperator.ANY, {"field": None}, None),
            (AggregateOperator.MEAN, {"field": "c"}, "c"),
        ],
    )
    def test_aggregator_builds_properly(self, aggregator, column, expected_column):
        """Aggregators build properly and handle column inputs correctly."""
        out = agg(**column, operator=aggregator)
        assert out.operator == AggregateOperator(aggregator)
        assert out.column.field == expected_column

    def test_agg_is_usable_as_a_predicate(self):
        """``ANY``/``ALL`` reductions compose with other predicates."""
        reduction = agg("group", AggregateOperator.ANY)
        combined = reduction & where(field="score", value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined

    def test_agg_accepts_an_aliased_column(self):
        """``Agg.column`` is a full expression, not only a bare column."""
        reduction = Agg(column=col("score").alias("s"), operator=AggregateOperator.MEAN)
        assert isinstance(reduction.column, Alias)

    def test_rejects_unknown_aggregator(self):
        """Unsupported reductions fail at construction."""
        with pytest.raises(ValidationError):
            agg("a", "median")


class TestAliasConstruction:
    """Tests for named expressions."""

    def test_alias_uses_keyword_construction(self):
        """``Expr.alias`` builds a valid node rather than raising a TypeError."""
        aliased = col("score").alias("s")
        assert isinstance(aliased, Alias)
        assert aliased.name == "s"
        assert aliased.expression == col("score")

    def test_alias_wraps_any_expression(self):
        """Aliases are not restricted to columns."""
        aliased = agg("score", AggregateOperator.MEAN).alias("avg")
        assert isinstance(aliased.expression, Agg)


class TestSelectConstruction:
    """Tests for the relational root node."""

    def test_empty_select_is_falsy_in_content(self):
        """A default Select projects nothing and filters nothing."""
        plan = Select()
        assert plan.columns == ()
        assert plan.where is None
        assert plan.groupby == ()

    def test_select_projects_the_aggregation_rather_than_flagging_it(self):
        """``agg=`` replaces the projected column instead of sitting beside it."""
        plan = select(field="score", agg=AggregateOperator.MEAN)
        assert len(plan.columns) == 1
        assert isinstance(plan.columns[0], Agg)
        assert plan.columns[0].column == col("score")

    def test_select_without_agg_projects_the_column(self):
        """The plain case still projects a bare column."""
        plan = select(field="score")
        assert plan.columns == (col("score"),)

    def test_select_builds_a_where_from_a_scalar_value(self):
        """A value keyword becomes a comparison on the projected column."""
        plan = select(field="group", value=["A", "B"])
        assert isinstance(plan.where, Where)
        assert plan.where.operator == Operator.IN
        assert plan.where.column == col("group")

    def test_select_accepts_a_prebuilt_predicate(self):
        """An explicit predicate is used as-is."""
        predicate = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(field="a", value=predicate).where == predicate

    def test_select_rejects_a_bare_column_as_a_filter(self):
        """``where`` must be a predicate, not an arbitrary expression."""
        with pytest.raises(ValidationError):
            Select(where=col("group"))


class TestColumnConstruction:
    """Tests for column references."""

    def test_col_factory_populates_every_field(self):
        """The factory is a faithful shorthand for the model."""
        column = col(
            field="gene",
            layer_name="raw",
            var_column="gene_id",
            table_name="cells",
            table_key="var",
            dtype="rna",
            instance_key="cell_id",
            namespace="ns",
        )
        assert column.field == "gene"
        assert column.layer_name == "raw"
        assert column.var_column == "gene_id"
        assert column.table_name == "cells"
        assert column.table_key == "var"
        assert column.dtype == "rna"
        assert column.instance_key == "cell_id"
        assert column.namespace == "ns"

    def test_rejects_unknown_fields(self):
        """Columns are strict, so typos fail loudly."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Column(field="a", unknown=True)

    def test_nodes_are_frozen(self):
        """Plans are immutable, so a compiled artifact stays valid."""
        with pytest.raises(ValidationError, match="frozen"):
            col("x").field = "y"

    def test_equal_columns_compare_equal(self):
        """Structural equality drives plan comparison and deduplication."""
        assert col("a", table_key="obs") == col("a", table_key="obs")
        assert col("a") != col("b")
