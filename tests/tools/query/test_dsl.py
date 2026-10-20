"""Tests for the programmatic constructors in ``sidus.tools.query.dsl``.

Each factory is a shorthand for one ``_expr`` node, so a test pins only what the
factory adds: forwarding its arguments, a default, or the route into the parser.
Node behavior is ``test__expr.py``'s; grammar parsing is ``test__parser.py``'s.
"""

import pytest

from sidus.tools.query._expr import Agg, Join, Logical, Where
from sidus.tools.query._query import Query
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
    """The `col` factory is a shorthand for the column model."""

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

    def test_logical_collapses_or_combines_when_operands_drop_out_or_survive(self):
        """`logical` forwards to ``safe_join``: a lone survivor is itself, two operands combine."""
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert logical((left, None)) is left
        assert logical((left, right), "or") == Logical(operator="or", operands=(left, right))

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

    def test_every_slot_forwards_in_signature_order_when_given_positionally_or_how_alone(self):
        """The positional order is ``left, left_on, right, right_on, how``; ``how`` may be alone."""
        assert join(how="left") == Join(how="left")
        built = join(col("a"), "a", col("b", table_name="t"), "b", "left")
        assert built == Join(
            left=col("a"),
            left_on="a",
            right=col("b", table_name="t"),
            right_on="b",
            how="left",
        )


class TestSelectConstruction:
    """The plan node holds a projection, a filter, a grouping, and an optional join."""

    def test_a_comparison_is_built_when_field_and_value_are_given(self):
        """A literal value builds a comparison; a built predicate value is its right side as-is."""
        plan = select(field="group", value=["A", "B"])
        assert plan.where == Where(column=col("group"), value=["A", "B"], operator="in")
        built = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(field="a", value=built).where == Where(column=col("a"), value=built)

    def test_the_join_keywords_reach_the_plan_when_given_to_select(self):
        """``how`` and raw join grammar both reach ``parse_inputs`` and land on the plan's join."""
        assert select("x", how="left").join == Join(how="left")
        plan = select(join={"left": {"field": "a"}, "right": {"field": "b"}})
        assert plan.join == Join(left=col("a"), right=col("b"))


class TestQueryConstruction:
    """The `query` factory is a keyword alias for `Query`, built on top of `select`."""

    def test_the_factory_matches_the_constructor_when_given_the_same_keywords(self):
        """The module-level helper is a thin wrapper over the keyword form, joins included."""
        assert query(column="phenotype", how="left") == Query(column="phenotype", how="left")
