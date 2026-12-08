"""Tests for the expression-tree traversal helpers in ``sidus.tools._query._utils``."""

from sidus.tools._query._expr import Column, GroupBy, Logical, Select, Where
from sidus.tools._query._utils import conjuncts, walk, walk_filtered


class TestExprTraversal:
    """Any node can be walked, and every column in it reached."""

    def test_walk_yields_every_node_depth_first_when_a_plan_is_nested(self):
        """A node precedes its children and tuple fields keep order; a filter keeps repeats."""
        key = Column(field="g")
        left, right = Where(field="a", value=1), Where(field="b", value=2)
        both = Logical(operator="and", operands=(left, right))
        plan = Select(column=(key,), where=both, groupby=GroupBy(keys=(key,)))
        walked = ["Select", "Column", "Logical", "Where", "Column", "Where", "Column"]
        assert [type(node).__name__ for node in walk(plan)] == [*walked, "GroupBy", "Column"]
        assert [c.field for c in walk_filtered(plan, Column)] == ["g", "a", "b", "g"]

    def test_conjuncts_flattens_nested_and_when_or_and_not_stay_whole(self):
        """Nested ``and`` operands are flattened; an ``or`` or ``not`` is one conjunct."""
        a, b, c, d = (Where(column=Column(field=name), value=1) for name in "abcd")
        either = Logical(operator="or", operands=(c, d))
        negated = Logical(operator="not", operands=(d,))
        inner = Logical(operator="and", operands=(a, b))
        nested = Logical(operator="and", operands=(inner, either))
        predicate = Logical(operator="and", operands=(nested, negated))
        assert conjuncts(predicate) == (a, b, either, negated)
        assert not conjuncts(None)
