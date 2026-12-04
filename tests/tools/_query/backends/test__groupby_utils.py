"""Tests for the finishing step the engines share when they lower a grouped plan."""

import numpy as np
import pandas as pd
import pytest

from sidus.tools import groupby
from sidus.tools._query._types import AggregateOperator
from sidus.tools._query.backends._groupby_utils import finish_groups


class TestFinishGroups:
    """The plan's order, membership, and identities are imposed on a first-seen relation."""

    @staticmethod
    def _first_seen() -> pd.DataFrame:
        """A first-seen grouped relation keyed by a categorical whose order is z, b, a."""
        key = pd.Categorical(["a", "b"], categories=["z", "b", "a"])
        return pd.DataFrame({"g": key, "x": [1.0, 2.0], "n": [1, 3], "f": [False, True]})

    @pytest.mark.parametrize(
        ("order", "expected"),
        [("sorted", ["b", "a"]), ("first_seen", ["a", "b"])],
        ids=["category-order", "first-seen"],
    )
    def test_the_groups_take_the_plans_order_when_no_sequence_is_listed(self, order, expected):
        """``sorted`` follows the category order and omits the unobserved ``z``."""
        reducers = {
            "x": AggregateOperator.MEAN,
            "n": AggregateOperator.COUNT,
            "f": AggregateOperator.ANY,
        }
        out = finish_groups(self._first_seen(), groupby("g", order=order), reducers)
        #
        assert out["g"].tolist() == expected
        assert out.index.tolist() == [0, 1]

    def test_an_absent_listed_group_takes_each_reducers_identity(self):
        """A listed group fixes membership and order; the absent ``z`` reads the identities."""
        reducers = {
            "x": AggregateOperator.MEAN,
            "n": AggregateOperator.COUNT,
            "f": AggregateOperator.ANY,
        }
        out = finish_groups(self._first_seen(), groupby("g", groups=["z", "a"]), reducers)
        #
        assert out["g"].tolist() == ["z", "a"]
        assert list(out["g"].cat.categories) == ["z", "b", "a"]
        np.testing.assert_array_equal(out["x"], [np.nan, 1.0])
        assert (out["n"].tolist(), out["n"].dtype) == ([0, 1], np.int64)
        assert (out["f"].tolist(), out["f"].dtype) == ([False, False], np.bool_)
        keys_only = finish_groups(
            self._first_seen()[["g"]], groupby("g", groups=["z"]), reducers={}
        )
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
        """``grid`` lists every combination and ``zip`` pairs by position; ``i, f`` is absent."""
        relation = pd.DataFrame({"r": ["t", "t", "i"], "p": ["c", "f", "c"], "n": [2, 1, 1]})
        listed = groupby("r", "p", groups=[["t", "i"], ["c", "f"]], pairing=pairing)
        out = finish_groups(relation, listed, {"n": AggregateOperator.COUNT})
        #
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_a_listed_sequence_finishes_when_over_100_reduced_columns(self):
        """150 ``sum`` columns finish under ``[z, a]``; a pandas warning would error.

        Column ``cj`` holds ``j`` for the observed ``a``, so ``a`` reads ``0 .. 149`` and the
        absent ``z`` reads ``sum``'s identity, ``0``, in every column.
        """
        labels = [f"c{j}" for j in range(150)]
        relation = pd.concat(
            [
                pd.DataFrame({"g": pd.Categorical(["a"], categories=["z", "a"])}),
                pd.DataFrame([np.arange(150)], columns=labels),
            ],
            axis=1,
        )
        reducers = dict.fromkeys(labels, AggregateOperator.SUM)
        out = finish_groups(relation, groupby("g", groups=["z", "a"]), reducers)
        #
        assert list(out.columns) == ["g", *labels]
        assert out["g"].tolist() == ["z", "a"]
        np.testing.assert_array_equal(out[labels].to_numpy(), [[0] * 150, list(range(150))])
        assert (out[labels].dtypes == np.int64).all()
