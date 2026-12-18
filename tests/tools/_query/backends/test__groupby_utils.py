"""Tests for the steps the engines share to finish, project, and refuse a grouped plan."""

import numpy as np
import pandas as pd
import pytest

from sidus.logging.exceptions import CompileError
from sidus.tools import agg, groupby, select
from sidus.tools._query._types import AggregateOperator
from sidus.tools._query.backends._groupby_utils import (
    finish_groups,
    project_groups,
    refuse_unprojected,
)


class TestFinishGroups:
    """The plan's order, membership, and identities are imposed on a first-seen relation."""

    def test_groups_take_plan_order_and_identities_when_finished(self):
        """Unlisted groups take the plan's order; listed ones fix membership and identities."""
        key = pd.Categorical(["a", "b"], categories=["z", "b", "a"])
        relation = pd.DataFrame({"g": key, "x": [1.0, 2.0], "n": [1, 3], "f": [False, True]})
        operators = map(AggregateOperator, ["mean", "count", "any"])
        operands = [np.float64, np.int64, np.bool_]
        reducers = dict(enumerate(zip(operators, operands, strict=True), 1))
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
        out = finish_groups(relation, listed, {2: (AggregateOperator.COUNT, np.int64)})
        #
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_listed_sequence_finishes_when_over_100_reduced_columns(self):
        """150 ``sum`` columns finish unwarned under ``[z, a]``, ``z`` reading the identity."""
        labels = [f"c{j}" for j in range(150)]
        key = pd.DataFrame({"g": pd.Categorical(["a"], categories=["z", "a"])})
        relation = pd.concat([key, pd.DataFrame([np.arange(150)], columns=labels)], axis=1)
        reducers = dict.fromkeys(range(1, 151), (AggregateOperator.SUM, np.int64))
        out = finish_groups(relation, groupby("g", groups=["z", "a"]), reducers)
        #
        assert list(out.columns) == ["g", *labels]
        assert out["g"].tolist() == ["z", "a"]
        np.testing.assert_array_equal(out[labels].to_numpy(), [[0] * 150, list(range(150))])
        assert (out[labels].dtypes == np.int64).all()

    def test_operand_dtype_decides_over_reduced_dtype_when_summed(self):
        """A ``uint32`` operand's sum, reduced to ``uint64``, finishes in ``int64``."""
        relation = pd.DataFrame({"g": ["x", "y"], "u": np.array([3, 2**33 - 2], np.uint64)})
        sums = {1: (AggregateOperator.SUM, np.dtype(np.uint32))}
        out = finish_groups(relation, groupby("g"), sums)
        #
        assert out["u"].tolist() == [3, 2**33 - 2]
        assert out["u"].dtype == np.int64


class TestProjectGroups:
    """The projected columns come back in source order, under their names."""

    @pytest.mark.parametrize(
        ("picks", "names", "expected"),
        [
            ("vpmr", [["v0", "v1"], ["p"], ["m"], ["r"]], (1, 3, "c", 0.5, "t")),
            ("pvm", [["p"], ["v0", "v1"], ["m"]], ("c", 1, 3, 0.5)),
            ("rrvm", [["a"], ["b"], ["v0", "v1"], ["m"]], ("t", "t", 1, 3, 0.5)),
        ],
        ids=["projection-order", "omitted-key", "key-twice"],
    )
    def test_sources_select_by_position_when_projected(self, picks, names, expected):
        """Keys read their position; ``v``, a block, spans two columns before ``m``."""
        by = groupby("r", "p")
        nodes = dict(zip("rpvm", (*by.keys, agg("v", "sum"), agg("m", "mean")), strict=True))
        relation = pd.DataFrame([["t", "c", 1, 3, 0.5]])
        out = project_groups(relation, by, [nodes[pick] for pick in picks], names)
        #
        assert list(out.columns) == [name for group in names for name in group]
        assert list(out.itertuples(index=False, name=None)) == [expected]

    def test_omitted_key_still_groups_when_finished(self):
        """Listed groups over ``r`` and ``p`` survive projecting ``p`` and a count alone."""
        relation = pd.DataFrame({0: ["t", "t", "i"], 1: ["c", "f", "c"], 2: [2, 1, 1]})
        by = groupby("r", "p", groups=[["t", "i"], ["c", "f"]])
        finished = finish_groups(relation, by, {2: (AggregateOperator.COUNT, np.int64)})
        out = project_groups(finished, by, [by.keys[1], agg("n", "count")], [["p"], ["n"]])
        #
        assert list(out.columns) == ["p", "n"]
        expected = [("c", 2), ("f", 1), ("c", 1), ("f", 0)]
        assert list(out.itertuples(index=False, name=None)) == expected


class TestRefuseUnprojected:
    """A grouped plan must project a key or a reduction."""

    def test_plan_is_refused_when_it_projects_nothing(self):
        """A grouping with no projection is refused, naming the fix; a projected key passes."""
        refuse_unprojected(select(column="g", groupby=["g"]))
        with pytest.raises(CompileError, match="Project a grouping key or a reduction"):
            refuse_unprojected(select(groupby=["g", "h"]))
