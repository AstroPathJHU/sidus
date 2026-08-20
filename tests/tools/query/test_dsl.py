"""Test the constructs module."""

import pytest

from sidus.tools.query._expr import Agg, Logical, Where
from sidus.tools.query._types import LogicalOperator
from sidus.tools.query.dsl import agg, alias, and_, col, logical, not_, or_, select, where


class TestColumnConstruction:
    """The ``col`` factory is a shorthand for the column model.

    What a column's field inputs then resolve to is the model's own behavior,
    and is covered by ``test__expr.py``.
    """

    def test_col_factory_populates_every_field(self):
        """The factory is a faithful shorthand for the model."""
        column = col(
            field="gene",
            layer_name="raw",
            id_column="gene_id",
            table_name="cells",
            table_key="var",
            dtype="rna",
            instance_key="cell_id",
            namespace="ns",
        )
        assert column.field == "gene"
        assert column.layer_name == "raw"
        assert column.id_column == "gene_id"
        assert column.table_name == "cells"
        assert column.table_key == "var"
        assert column.dtype == "rna"
        assert column.instance_key == "cell_id"
        assert column.namespace == "ns"


class TestAliasConstruction:
    """The ``alias`` factory is a shorthand for the ``Alias`` model."""

    def test_alias_wraps_an_expression_with_a_label(self):
        """The alias factory builds the Alias node the method form builds."""
        assert alias(col("score"), "avg") == col("score").alias("avg")


class TestLogicalConstruction:
    """Predicates combine into logical nodes, whose arity the operator decides."""

    def test_logical_factory_wraps_safe_join(self):
        """``logical`` delegates to :meth:`~.Logical.safe_join`, collapsing where it does.

        A ``None`` operand drops out and a lone survivor returns unwrapped; two
        real operands build an ordinary :class:`~.Logical`.
        """
        only = where(field="a", value=1)
        assert logical((only, None)) is only
        #
        left, right = where(field="a", value=1), where(field="b", value=2)
        combined = logical((left, right), "or")
        assert isinstance(combined, Logical)
        assert combined.operator == LogicalOperator.OR

    @pytest.mark.parametrize(
        "symbol",
        [pytest.param("&", id="and"), pytest.param("|", id="or"), pytest.param("~", id="not")],
    )
    def test_operators_and_helpers_build_the_same_logical(self, symbol):
        """``&``/``|``/``~`` compose predicates, and the helpers are equivalent.

        Nesting one logical node inside another keeps its children discriminated,
        so the tree stays made of concrete node types rather than collapsing to
        the base model.
        """
        left, right = where(field="a", value=1), where(field="b", value=2)
        dunders = {"&": left & right, "|": left | right, "~": ~left}
        helpers = {"&": and_(left, right), "|": or_(left, right), "~": not_(left)}
        assert dunders[symbol] == helpers[symbol]
        #
        nested = or_(dunders[symbol], right)
        assert isinstance(nested.operands[0], Logical)
        assert isinstance(nested.operands[1], Where)


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_column"),
        [
            pytest.param(("a", "all"), "all", "a", id="all"),
            pytest.param((None, "any"), "any", None, id="any-over-an-unnamed-column"),
        ],
    )
    def test_aggregator_forwards_to_the_agg_node(
        self, build, expected_operator, expected_column
    ):
        """``agg`` builds the same node as ``Agg`` given the same field and operator."""
        reduction = agg(*build)
        assert reduction == Agg(column=col(expected_column), operator=expected_operator)


class TestSelectConstruction:
    """The plan node holds a projection, a filter, and a grouping."""

    @pytest.mark.parametrize(
        "value_kind",
        [
            pytest.param("literal", id="literal-value"),
            pytest.param("logical", id="built-logical-value"),
        ],
    )
    def test_value_forwards_as_the_filter(self, value_kind):
        """A literal value builds a comparison; a built predicate is passed through as-is."""
        if value_kind == "literal":
            plan = select(field="group", value=["A", "B"])
            assert plan.where == Where(column=col("group"), value=["A", "B"], operator="in")
        else:
            built = and_(where(field="a", value=1), where(field="b", value=2))
            plan = select(field="a", value=built)
            assert plan.where.value == built


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    def test_where_forwards_to_the_where_node(self):
        """``where`` builds the same node as ``Where`` given the same arguments."""
        built = where(field="gene", value=0, operator="in", table_key="var")
        assert built == Where(
            column=col(field="gene", table_key="var"), value=0, operator="in"
        )
