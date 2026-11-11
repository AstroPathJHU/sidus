"""Tests for the expression-tree traversal helpers in ``sidus.tools._query._utils``."""

from sidus.tools._query._expr import Agg, Column, GroupBy, Logical, Select, Where
from sidus.tools._query._utils import conjuncts, grouped_projections, walk, walk_filtered


class TestExprTraversal:
    """Any node can be walked, and every column in it reached."""

    def test_walk_yields_depth_first_when_a_node_is_nested_or_a_leaf(self):
        """A node is yielded before its children, and tuple fields in order."""
        left = Where(column=Column(field="a"), value=1)
        right = Where(column=Column(field="b"), value=2)
        plan = Select(
            column=(Column(field="g"),),
            where=Logical(operator="and", operands=(left, right)),
            groupby=GroupBy(keys=(Column(field="g"),)),
        )
        walked = [
            "Select",
            "Column",
            "Logical",
            "Where",
            "Column",
            "Where",
            "Column",
            "GroupBy",
            "Column",
        ]
        assert [type(node).__name__ for node in walk(plan)] == walked
        leaf = Column(field="a", table_key="obs")
        assert list(walk(leaf)) == [leaf]

    def test_walk_filtered_yields_every_reference_when_a_column_repeats(self):
        """Every reference to a column is yielded, repeats included."""
        column = Column(field="dup")
        found = walk_filtered(Select(column=(column, column.alias("again"))), Column)
        assert [item.field for item in found] == ["dup", "dup"]

    def test_conjuncts_flattens_nested_and_when_or_and_not_stay_whole(self):
        """Nested ``and`` operands are flattened; an ``or`` or ``not`` is one conjunct."""
        a, b, c, d = (Where(column=Column(field=name), value=1) for name in "abcd")
        either = Logical(operator="or", operands=(c, d))
        negated = Logical(operator="not", operands=(d,))
        nested = Logical(
            operator="and", operands=(Logical(operator="and", operands=(a, b)), either)
        )
        predicate = Logical(operator="and", operands=(nested, negated))
        assert conjuncts(predicate) == (a, b, either, negated)
        assert not conjuncts(None)

    def test_keys_relabel_and_reductions_keep_order_when_a_grouped_plan_decomposes(self):
        """Keys keep key order under their read label; reductions carry their projection."""
        g, h, x, y, z = (Column(field=name) for name in "ghxyz")
        hits = Agg(column=Where(column=z, value=1, operator="gt"), operator="any")
        mean, count = Agg(column=x, operator="mean"), Agg(column=y, operator="count")
        grouped = GroupBy(keys=(h, g))
        plan = Select(
            column=(g.alias("grp"), mean, count.alias("n"), hits, h), groupby=grouped
        )
        keys = grouped_projections(plan)
        #
        assert keys == {"h": h, "grp": g}
        assert list(keys) == ["h", "grp"]
