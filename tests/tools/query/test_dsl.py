"""Test the constructs module."""

import pytest

from sidus.tools.query._expr import Agg, Column, Join, Select, Where
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools.query.dsl import agg, and_, col, not_, or_, select, where


class TestColumnConstruction:
    """A column names a field plus the coordinates that locate it."""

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

    def test_column_key_resolves_var_column_override(self):
        """Var column input overrides when building the column key."""
        column = col("ENSG1", var_column="gene_id")
        assert column.column_key == "gene_id"

    def test_column_key_resolves_plain_key(self):
        """Plain key resolves when building the column key."""
        column = col("score", table_key="obs")
        assert column.column_key == "score"

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            pytest.param({"layer_name": "X", "table_key": "layers"}, None, id="primary-layer"),
            pytest.param(
                {"layer_name": "raw", "table_key": "layers"}, "raw", id="named-layer"
            ),
            pytest.param(
                {"layer_name": "raw", "table_key": "X"}, "raw", id="layer-under-another-key"
            ),
        ],
    )
    def test_column_key_resolves_the_lookup(self, column: Column, expected: str | None):
        """The key identifying a column is derived from its coordinates.

        The rule is backend-neutral on purpose: ``var``/``obs``/``layers``/``X``
        must mean the same thing everywhere, so a column query always addresses
        the same underlying data whichever backend resolves it. The primary
        layer resolves to ``None`` rather than to ``"X"``.
        """
        column = col(**column)
        assert column.column_key == expected

    def test_column_key_reports_a_malformed_lookup(self):
        """Coordinates that address nothing name themselves in the error."""
        column = col(table_key="A.obs")
        with pytest.raises(ValueError, match=r"'A.obs'"):
            _ = column.column_key


class TestJoinConstruction:
    """Predicates combine into joins, whose arity the operator decides."""

    @pytest.mark.parametrize(
        ("dunder", "expected"),
        [
            pytest.param(lambda a, b: a & b, LogicalOperator.AND, id="and"),
            pytest.param(lambda a, b: a | b, LogicalOperator.OR, id="or"),
            pytest.param(lambda a, _: ~a, LogicalOperator.NOT, id="not"),
        ],
    )
    def test_operators_and_helpers_build_the_same_join(self, dunder, expected):
        """``&``/``|``/``~`` compose predicates, and the helpers are equivalent.

        Joining a join keeps its children discriminated, so the tree stays made
        of concrete node types rather than collapsing to the base model.
        """
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert dunder(left, right).operator == expected
        if expected == LogicalOperator.NOT:
            assert not_(left) == dunder(left, right)
        elif expected == LogicalOperator.AND:
            assert and_(left, right) == dunder(left, right)
        elif expected == LogicalOperator.OR:
            assert or_(left, right) == dunder(left, right)
        #
        nested = or_(dunder(left, right), right)
        assert isinstance(nested.operands[0], Join)
        assert isinstance(nested.operands[1], Where)


class TestWhereConstruction:
    """Where can be constructed with a field."""

    def test_where_function_canonicalizes_the_operator_value_and_column(self):
        """Where can be constructed with a field."""
        clause = where(field="gene", value=0, operator="in", table_key="var")
        assert clause.column == col(field="gene", table_key="var")
        assert clause.operator == Operator.IN
        assert clause.value == [0]
        assert clause.is_noop() is False


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_column"),
        [
            pytest.param(("a", "all"), "all", "a", id="all"),
            pytest.param((None, "any"), "any", None, id="any-over-an-unnamed-column"),
            pytest.param(("c", "mean"), "mean", "c", id="operator-from-string"),
        ],
    )
    def test_aggregator_normalizes_and_accepts_any_value_expression(
        self, build, expected_operator, expected_column
    ):
        """The operator normalizes, and ``Agg.column`` is a full expression.

        A ``None`` field is legal: it reduces whatever the other coordinates
        address, such as a whole layer. The aliased is checked in the following
        test. A reduction is a predicate as well as a
        value, so every one of these composes with ``&``.
        """
        reduction = agg(*build)
        assert reduction.operator == expected_operator
        assert reduction.column == col(expected_column)
        #
        combined = reduction & where(field="score", value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined


class TestSelectConstruction:
    """The plan node holds a projection, a filter, and a grouping."""

    @pytest.mark.parametrize(
        "reduction",
        [
            pytest.param(None, id="no-agg-projects-the-column"),
            pytest.param(AggregateOperator.MEAN, id="agg-replaces-the-column"),
            pytest.param(
                ("score", AggregateOperator.MEAN), id="a-prebuilt-agg-passes-through"
            ),
        ],
    )
    def test_agg_is_projected_rather_than_flagged(self, reduction):
        """``agg=`` replaces the projected column instead of sitting beside it.

        ``SELECT mean(x)`` rather than ``SELECT x`` plus an aggregation flag.
        A caller already holding the reduction may supply it whole.
        """
        if reduction is None:
            expected = col("score")
        else:
            expected = Agg(column=col("score"), operator=AggregateOperator.MEAN)
        #
        if isinstance(reduction, tuple):
            reduction = agg(*reduction)
        #
        plan = select(field="score", agg=reduction)
        assert plan.column == (expected,)

    def test_value_builds_the_filter(self):
        """A literal becomes a comparison; a built predicate is the filter itself.

        Wrapping a ``Join`` in ``Where(value=<Join>)`` would be nonsense, so the
        prebuilt case bypasses comparison construction entirely.
        """
        plan = select(field="group", value=["A", "B"])
        expected = Where(column=col("group"), value=["A", "B"], operator="in")
        assert plan.where == expected

    def test_value_supplies_the_filter(self):
        """A literal becomes a comparison; a built predicate is the filter itself.

        Wrapping a ``Join`` in ``Where(value=<Join>)`` would be nonsense, so the
        prebuilt case bypasses comparison construction entirely.
        """
        plan = select(
            field="a",
            value=and_(where(field="a", value=1), where(field="b", value=2)),
        )
        expected = and_(where(field="a", value=1), where(field="b", value=2))
        assert plan.where == expected
