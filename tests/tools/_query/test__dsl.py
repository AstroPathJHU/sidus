"""Tests for the query factories in ``sidus.tools._query._dsl``.

Each factory is a shorthand for one ``_expr`` node, so a test pins only what the
factory adds: forwarding its arguments, a default, or the route into the parser.
Node behavior is ``test__expr.py``'s; grammar parsing is ``test__parser.py``'s.
"""

import pytest

from sidus.logging.exceptions import SidusValueError
from sidus.tools._query import (
    agg,
    alias,
    and_,
    col,
    groupby,
    indexed_by,
    join,
    logical,
    not_,
    or_,
    select,
    where,
)
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    GroupBy,
    IndexedBy,
    Join,
    Logical,
    Where,
)


class TestFactoryForwarding:
    """The node factories are shorthands for their models."""

    def test_factory_builds_model_node_when_given_its_inputs(self):
        """Each factory builds its model's node, positional arguments in signature order."""
        fields = {"field": "gene", "id_column": "gene_id", "layer_name": "raw"}
        fields |= {"table_key": "var", "table_name": "cells", "dtype": "rna"}
        fields |= {"instance_key": "cell_id", "namespace": "ns", "region_key": "region"}
        assert col(*fields.values()) == Column(**fields)
        #
        score = Column(field="score")
        assert alias(score, "avg") == Alias(expression=score, label="avg")
        #
        expected = Where(column=Column(field="gene", table_key="var"), value=0, operator="in")
        assert where("gene", 0, "in", table_key="var") == expected
        #
        left, right = Column(field="a"), Column(field="b", table_name="t")
        expected = Join(left=left, left_on="a", right=right, right_on="b", how="left")
        assert join(left, "a", right, "b", "left") == expected
        #
        expected = IndexedBy(column=Column(field="airr:umi"), indexed_by=("ci:VJ",), slots=0)
        assert indexed_by("airr:umi", "ci:VJ", 0) == expected


class TestAgg:
    """The ``agg`` factory adds a default reduction, nests a built one, places ``where``."""

    def test_agg_reduces_by_all_and_nests_once_when_defaulted_or_prebuilt(self):
        """The reduction defaults to ``all``; a built reduction nests once, never twice."""
        assert agg("a") == Agg(column=Column(field="a"), operator="all")
        nested = agg(agg("c", "mean"), "max")
        assert nested == Agg(column=Agg(column=col("c"), operator="mean"), operator="max")
        with pytest.raises(SidusValueError, match="prebuilt"):
            agg(nested, "mean")
        with pytest.raises(SidusValueError, match="prebuilt"):
            agg(agg("c", "mean"), "mean", layer_name="raw")

    def test_filter_reaches_reduction_when_given_as_where(self):
        """``where`` lands on the reduction built from fields or around a built reduction."""
        kept, umi = where("locus", "TRB"), col("umi", table_key="obsm")
        expected = Agg(column=umi, operator="sum", where=kept)
        assert agg("umi", "sum", kept, table_key="obsm") == expected
        inner = agg("umi", "sum")
        assert agg(inner, "mean", where=kept) == Agg(column=inner, operator="mean", where=kept)


class TestLogical:
    """The logical factories combine predicates under an operator."""

    def test_helpers_build_logical_when_given_predicates(self):
        """``logical`` forwards its operator; ``and_``, ``or_``, and ``not_`` each fix one."""
        left, right = where(field="a", value=1), where(field="b", value=2)
        pair = (left, right)
        assert logical(pair, "or") == Logical(operator="or", operands=pair)
        assert and_(left, right) == Logical(operator="and", operands=pair)
        assert or_(left, right) == Logical(operator="or", operands=pair)
        assert not_(left) == Logical(operator="not", operands=(left,))


class TestGroupby:
    """The ``groupby`` factory builds the grouping node from keys and the order inputs."""

    def test_groupby_carries_keys_and_options_when_given_or_defaults(self):
        """A key name becomes a column; groups, order, and pairing pass through or default."""
        keys = (Column(field="leiden"),)
        assert groupby("leiden") == GroupBy(keys=keys, groups=None, order="sorted")
        options = {"groups": ["0", "1"], "order": "first_seen", "pairing": "zip"}
        assert groupby("leiden", **options) == GroupBy(keys=keys, **options)


class TestSelect:
    """The ``select`` factory routes its comparison and join keywords onto the plan."""

    def test_select_builds_comparison_when_given_field_and_value(self):
        """A field and a literal value build the plan's comparison."""
        plan = select(field="group", value=["A", "B"])
        assert plan.where == Where(column=col("group"), value=["A", "B"], operator="in")

    def test_join_keywords_reach_plan_when_given_to_select(self):
        """``how`` and raw join grammar both land on the plan's join."""
        assert select("x", how="left").join == Join(how="left")
        plan = select(join={"left": {"field": "a"}, "right": {"field": "b"}})
        assert plan.join == Join(left=col("a"), right=col("b"))
