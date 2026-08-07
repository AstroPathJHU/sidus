"""tests for the composite constructs that build queries from user-facing shapes."""

import pytest

from sidus.tools.query._composite_constructs import select
from sidus.tools.query._constructs import agg, and_, col, where
from sidus.tools.query._expr import Agg, Where
from sidus.tools.query._types import AggregateOperator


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
        assert plan.columns == (expected,)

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
