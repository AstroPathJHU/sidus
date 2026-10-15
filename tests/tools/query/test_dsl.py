"""Test the constructs module."""

import pytest

from sidus.tools.query._expr import Agg, Join, Logical, Where
from sidus.tools.query._types import JoinType, LogicalOperator
from sidus.tools.query.dsl import (
    agg,
    alias,
    and_,
    col,
    join,
    logical,
    not_,
    or_,
    query,
    select,
    where,
)


class TestColumnConstruction:
    """The `col` factory is a shorthand for the column model.

    What a column's field inputs then resolve to is the model's own behavior,
    and is covered by `test__expr.py`.
    """

    def test_every_field_forwards_to_the_column_when_passed_to_col(self):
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
            region_key="region",
        )
        assert column.field == "gene"
        assert column.layer_name == "raw"
        assert column.id_column == "gene_id"
        assert column.table_name == "cells"
        assert column.table_key == "var"
        assert column.dtype == "rna"
        assert column.instance_key == "cell_id"
        assert column.namespace == "ns"
        assert column.region_key == "region"


class TestAliasConstruction:
    """The `alias` factory is a shorthand for the `Alias` model."""

    def test_the_alias_node_matches_the_method_form_when_built_by_the_factory(self):
        """The alias factory builds the Alias node the method form builds."""
        assert alias(col("score"), "avg") == col("score").alias("avg")


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_column"),
        [
            pytest.param(("a", "all"), "all", "a", id="all"),
            pytest.param((None, "any"), "any", None, id="any-over-an-unnamed-column"),
        ],
    )
    def test_agg_builds_the_same_node_when_given_the_same_field_and_reduction(
        self, build, expected_operator, expected_column
    ):
        """`agg` builds the same node as `Agg` given the same field and operator."""
        assert agg(*build) == Agg(column=col(expected_column), operator=expected_operator)


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    def test_where_builds_the_same_node_when_given_the_same_arguments(self):
        """`where` builds the same node as `Where` given the same arguments."""
        built = where(field="gene", value=0, operator="in", table_key="var")
        assert built == Where(
            column=col(field="gene", table_key="var"), value=0, operator="in"
        )


class TestLogicalConstruction:
    """Predicates combine into logical nodes, whose arity the operator decides."""

    def test_logical_delegates_to_safe_join_when_operands_collapse_or_combine(self):
        """`logical` delegates to :meth:`~.Logical.safe_join`, collapsing where it does.

        A `None` operand drops out and a lone survivor returns unwrapped; two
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
    def test_helpers_build_the_same_logical_when_dunders_compose_predicates(self, symbol):
        """`&`/`|`/`~` compose predicates, and the helpers are equivalent.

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


class TestJoinConstruction:
    """The `join` factory is a shorthand for the `Join` model."""

    def test_the_join_is_policy_only_when_how_is_given_alone(self):
        """`how` alone builds the same unresolved, policy-only join as the model."""
        built = join(how="left")
        assert built == Join(how="left")
        assert built.is_resolved is False

    def test_every_slot_forwards_in_signature_order_when_given_positionally(self):
        """The positional order is ``left, left_on, right, right_on, how``."""
        built = join(col("a"), "a", col("b", table_name="t"), "b", "left")
        assert built == Join(
            left=col("a"),
            left_on="a",
            right=col("b", table_name="t"),
            right_on="b",
            how="left",
        )
        assert built.is_resolved is True


class TestSelectConstruction:
    """The plan node holds a projection, a filter, a grouping, and an optional join."""

    def test_a_comparison_is_built_when_a_literal_value_is_the_filter(self):
        """A literal value builds a comparison."""
        plan = select(field="group", value=["A", "B"])
        assert plan.where == Where(column=col("group"), value=["A", "B"], operator="in")

    def test_a_built_predicate_passes_through_when_it_is_the_filter_value(self):
        """A built predicate is passed through as-is."""
        built = and_(where(field="a", value=1), where(field="b", value=2))
        plan = select(field="a", value=built)
        assert plan.where.value == built

    def test_a_policy_only_join_lands_on_the_plan_when_how_is_given(self):
        """`how` reaches `parse_inputs` and lands on the plan's join."""
        assert select("x", how="left").join.how is JoinType.LEFT

    def test_the_join_lands_on_the_plan_when_raw_join_grammar_is_given(self):
        """Raw join grammar reaches `parse_inputs` and lands on the plan's join."""
        plan = select(join={"left": {"field": "a"}, "right": {"field": "b"}})
        assert plan.join.left.field == "a"


class TestQueryConstruction:
    """The `query` factory is a keyword alias for `Query`, built on top of `select`."""

    def test_the_join_keywords_reach_select_when_passed_to_query(self):
        """`how` reaches `select` from `query` the same way it does directly."""
        assert query(how="left").join == join(how="left")
