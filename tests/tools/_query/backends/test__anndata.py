"""Behavior tests for the AnnData query engine: compiling, and restricting a plan."""

import numpy as np
import pytest

from sidus.logging.exceptions import QueryFormRefusalError
from sidus.tools._query import agg, col, select, where
from sidus.tools._query.backends._anndata import AnnDataEngine


class TestAnnDataEngine:
    """The engine compiles once, and restricts a plan by sample, region, and the other axis."""

    def test_artifact_runs_on_any_table_when_the_schema_is_shared(self, adata, adata_awkward):
        """A compiled predicate runs on any table that shares its compile-time schema."""
        compiled = AnnDataEngine(adata).compile(where("group", ["A"]))
        expected = [True, False, True, False]
        for table in (adata, adata_awkward):
            np.testing.assert_array_equal(np.asarray(compiled(table)), expected)

    @pytest.mark.parametrize(
        ("restrict", "value", "column"),
        [
            (AnnDataEngine.on_sampleid, "test", "sampleid"),
            (AnnDataEngine.on_region, "test_shapes", "regions"),
        ],
        ids=["sample", "region"],
    )
    def test_plan_is_restricted_when_key_carried(self, two_samples, restrict, value, column):
        """A sample or region filter is anded onto the plan's or is all of it; groups stay."""
        engine = AnnDataEngine(two_samples)
        plan = select(column="score", where=where("score", 1, ">"))
        grouped = select(column=agg("score", "sum"), groupby="group")
        assert restrict(engine, plan, value).where == plan.where & where(column, value)
        assert restrict(engine, select(column="score"), value).where == where(column, value)
        assert restrict(engine, grouped, value).groupby == grouped.groupby

    @pytest.mark.parametrize(
        ("drop", "sampleid", "filters"),
        [
            ([], None, None),
            ([], "absent", None),
            (["sampleid"], "test", None),
            ([], "test", {"sampleid": "other"}),
        ],
        ids=["no-sample", "sample-not-carried", "no-sample-column", "sample-filtered"],
    )
    def test_plan_unchanged_when_no_sample_applies(self, adata, drop, sampleid, filters):
        """No sample, an uncarried one, no sample column, or the plan's own filter: no-op."""
        adata.obs = adata.obs.drop(columns=drop)
        plan = select(column="score", where=filters)
        assert AnnDataEngine(adata).on_sampleid(plan, sampleid) == plan

    def test_plan_unchanged_when_no_region_key(self, two_samples):
        """A table without spatialdata attrs has no region key, so the plan is left be."""
        del two_samples.uns["spatialdata_attrs"]
        plan = select(column="score")
        assert AnnDataEngine(two_samples).on_region(plan, "test_shapes") == plan

    def test_other_axis_conjunct_cuts_the_relation_when_anded_onto_the_plan(self, both_axes):
        """A sample, frame, or reduced-store conjunct of the other axis cuts every form."""
        engine, kept = AnnDataEngine(both_axes), where("gene_id", ["ENSG1", "ENSG2"], "in")
        named = engine.select_data(select(where=where("score", 1, ">") & kept))
        np.testing.assert_array_equal(named, [[3, 5], [6, 8], [9, 11]])
        assert engine.select_masks(select(where=kept)) is None
        wide = engine.select_masks(select(where=where("loadings", 1, ">") & kept))
        np.testing.assert_array_equal(wide, [[False, False], [True, True]])
        plan = select(where=where("score", 1, ">") & agg(where("loadings", 1, ">"), "any"))
        np.testing.assert_array_equal(engine.select_data(plan), [[4, 5], [7, 8], [10, 11]])
        np.testing.assert_array_equal(engine.select_masks(plan), [False, True, True, True])
        assert list(engine.select_table(plan).var_names) == ["var2", "var3"]
        #
        engine = AnnDataEngine(both_axes, axis="var")
        plan = select(where=agg(where("awk:a", 5, "eq"), "any") & where("gene_id", "ENSG1"))
        np.testing.assert_array_equal(engine.select_data(plan), [[6]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, False])
        assert list(engine.select_table(plan).obs_names) == ["obs3"]
        plan = engine.on_sampleid(select(where=kept), "test")
        table = engine.select_table(plan)
        np.testing.assert_array_equal(engine.select_data(plan), [[0, 2], [3, 5]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, True])
        np.testing.assert_array_equal(table.X, [[0, 2], [3, 5]])
        assert list(table.obs["sampleid"].cat.categories) == ["test"]
        spanning = engine.on_sampleid(select(where=where(col(), 2, ">")), "test")
        np.testing.assert_array_equal(engine.select_masks(spanning), [[False] * 3, [True] * 3])

    def test_form_is_refused_when_it_cannot_hold_a_grouped_plan(self, adata):
        """The mask and subset-table forms name the data form as the remedy."""
        engine, plan = AnnDataEngine(adata), select(groupby="group", where={"group": "A"})
        with pytest.raises(QueryFormRefusalError, match="The masks form"):
            engine.select_masks(plan)
        with pytest.raises(QueryFormRefusalError, match="The subset-table form"):
            engine.select_table(plan)
