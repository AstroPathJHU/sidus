"""Tests for the finishing step the engines share when they lower a grouped plan."""

import numpy as np
import pandas as pd
import pytest

from sidus.tools import groupby
from sidus.tools._query._types import AggregateOperator
from sidus.tools._query.backends._groupby_utils import finish_groups


class TestFinishGroups:
    """The plan's order, membership, and identities are imposed on a first-seen relation."""

    def test_groups_take_plan_order_and_identities_when_finished(self):
        """Unlisted groups take the plan's order; listed ones fix membership and identities."""
        key = pd.Categorical(["a", "b"], categories=["z", "b", "a"])
        relation = pd.DataFrame({"g": key, "x": [1.0, 2.0], "n": [1, 3], "f": [False, True]})
        operators = map(AggregateOperator, ["mean", "count", "any"])
        reducers = dict(zip("xnf", operators, strict=True))
        by_category = finish_groups(relation, groupby("g", order="sorted"), reducers)
        first_seen = finish_groups(relation, groupby("g", order="first_seen"), reducers)
        listed = finish_groups(relation, groupby("g", groups=["z", "a"]), reducers)
        keys_only = finish_groups(relation[["g"]], groupby("g", groups=["z"]), reducers={})
        #
        assert (by_category["g"].tolist(), by_category.index.tolist()) == (["b", "a"], [0, 1])
        assert first_seen["g"].tolist() == ["a", "b"]
        assert listed["g"].tolist() == ["z", "a"]
        assert list(listed["g"].cat.categories) == ["z", "b", "a"]
        np.testing.assert_array_equal(listed["x"], [np.nan, 1.0])
        assert (listed["n"].tolist(), listed["n"].dtype) == ([0, 1], np.int64)
        assert (listed["f"].tolist(), listed["f"].dtype) == ([False, False], np.bool_)
        assert (list(keys_only.columns), keys_only["g"].tolist()) == (["g"], ["z"])

    @pytest.mark.parametrize(
        ("pairing", "expected"),
        [
            ("grid", [("t", "c", 2), ("t", "f", 1), ("i", "c", 1), ("i", "f", 0)]),
            ("zip", [("t", "c", 2), ("i", "f", 0)]),
        ],
        ids=["grid", "zip"],
    )
    def test_listed_values_combine_by_pairing_when_keys_compose(self, pairing, expected):
        """``grid`` lists every combination, ``zip`` pairs by position; ``i, f`` is absent."""
        relation = pd.DataFrame({"r": ["t", "t", "i"], "p": ["c", "f", "c"], "n": [2, 1, 1]})
        listed = groupby("r", "p", groups=[["t", "i"], ["c", "f"]], pairing=pairing)
        out = finish_groups(relation, listed, {"n": AggregateOperator.COUNT})
        #
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_listed_sequence_finishes_when_over_100_reduced_columns(self):
        """150 ``sum`` columns finish unwarned under ``[z, a]``, ``z`` reading the identity."""
        labels = [f"c{j}" for j in range(150)]
        key = pd.DataFrame({"g": pd.Categorical(["a"], categories=["z", "a"])})
        relation = pd.concat([key, pd.DataFrame([np.arange(150)], columns=labels)], axis=1)
        reducers = dict.fromkeys(labels, AggregateOperator.SUM)
        out = finish_groups(relation, groupby("g", groups=["z", "a"]), reducers)
        #
        assert list(out.columns) == ["g", *labels]
        assert out["g"].tolist() == ["z", "a"]
        np.testing.assert_array_equal(out[labels].to_numpy(), [[0] * 150, list(range(150))])
        assert (out[labels].dtypes == np.int64).all()
