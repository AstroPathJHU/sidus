"""Behavior tests for the AnnData query engine: compiling, and restricting a plan."""

import numpy as np
import pytest

from sidus.logging.exceptions import CompileLookUpError
from sidus.tools._query import agg, col, select, where
from sidus.tools._query._types import ReadShape
from sidus.tools._query.backends._anndata import AnnDataEngine


class TestAnnDataEngine:
    """The engine compiles once, and restricts a plan by sample, region, and the other axis."""

    def test_artifact_runs_on_any_table_when_the_schema_is_shared(self, adata, adata_awkward):
        """A compiled predicate carries axis and shape and runs on any table sharing them."""
        compiled = AnnDataEngine(adata).compile(where("group", ["A"]))
        expected_data = ("obs", ReadShape.FLAT, "values")
        assert (compiled.axis, compiled.shape, compiled.return_type) == expected_data
        for table in (adata, adata_awkward):
            np.testing.assert_array_equal(
                np.asarray(compiled(table)), [True, False, True, False]
            )

    @pytest.mark.parametrize(
        ("method", "value", "column"),
        [("on_sampleid", "test", "sampleid"), ("on_region", "test_shapes", "regions")],
        ids=["sample", "region"],
    )
    def test_plan_is_restricted_when_key_carried(self, two_samples, method, value, column):
        """The sample or region filter is anded onto the plan's own, or is the whole filter."""
        restrict = getattr(AnnDataEngine(two_samples), method)
        plan = select(column="score", where=where("score", 1, ">"))
        assert restrict(plan, value).where == plan.where & where(column, value)
        assert restrict(select(column="score"), value).where == where(column, value)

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

    @pytest.mark.parametrize(
        ("drop", "region", "filters"),
        [
            (["spatialdata_attrs"], "test_shapes", None),
            ([], "absent_shapes", None),
            ([], None, None),
            ([], "test_shapes", {"regions": "other_shapes"}),
        ],
        ids=["no-region-key", "region-not-declared", "no-region", "region-filtered"],
    )
    def test_plan_unchanged_when_no_region_applies(self, two_samples, drop, region, filters):
        """No region key, an undeclared region, or the plan's region filter leaves it be."""
        for key in drop:
            del two_samples.uns[key]
        plan = select(column="score", where=filters)
        assert AnnDataEngine(two_samples).on_region(plan, region) == plan

    @pytest.mark.parametrize(
        ("method", "value"),
        [("on_sampleid", "test"), ("on_region", "test_shapes")],
        ids=["sample", "region"],
    )
    def test_every_form_reads_kept_rows_when_restricted(self, two_samples, method, value):
        """The matrix and copy hold the kept rows and the mask stays ``var``-length."""
        engine = AnnDataEngine(two_samples, axis="var")
        plan = getattr(engine, method)(select(where=where("feature_type", "rna")), value)
        table = engine.select_table(plan)
        np.testing.assert_array_equal(engine.select_data(plan), [[0, 2], [3, 5]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, True])
        np.testing.assert_array_equal(table.X, [[0, 2], [3, 5]])
        assert list(table.obs["sampleid"].cat.categories) == ["test"]

    def test_other_axis_conjunct_cuts_the_relation_when_anded_onto_the_plan(self, both_axes):
        """A frame or reduced store predicate of the other axis restricts every form."""
        engine = AnnDataEngine(both_axes)
        kept = where("gene_id", ["ENSG1", "ENSG2"], "in")
        named = engine.select_data(select(where=where("score", 1, ">") & kept))
        np.testing.assert_array_equal(named, [[3, 5], [6, 8], [9, 11]])
        plan = select(where=where("score", 1, ">") & agg(where("loadings", 1, ">"), "any"))
        np.testing.assert_array_equal(engine.select_data(plan), [[4, 5], [7, 8], [10, 11]])
        np.testing.assert_array_equal(engine.select_masks(plan), [False, True, True, True])
        assert list(engine.select_table(plan).var_names) == ["var2", "var3"]
        engine = AnnDataEngine(both_axes, axis="var")
        plan = select(where=agg(where("awk:a", 5, "eq"), "any") & where("gene_id", "ENSG1"))
        np.testing.assert_array_equal(engine.select_data(plan), [[6]])
        np.testing.assert_array_equal(engine.select_masks(plan), [True, False, False])
        assert list(engine.select_table(plan).obs_names) == ["obs3"]

    def test_dense_mask_covers_only_kept_rows_when_restricted(self, both_axes):
        """A spanning or wide mask covers only the rows a sample or var restriction keeps."""
        engine = AnnDataEngine(both_axes, axis="var")
        plan = engine.on_sampleid(select(where=where(col(), 2, ">")), "test")
        np.testing.assert_array_equal(engine.select_masks(plan), [[False] * 3, [True] * 3])
        kept = where("gene_id", ["ENSG1", "ENSG2"], "in")
        plan = select(where=where("loadings", 1, ">") & kept)
        out = AnnDataEngine(both_axes).select_masks(plan)
        np.testing.assert_array_equal(out, [[False, False], [True, True]])

    @pytest.mark.parametrize(
        ("axis", "filters", "sampleid"),
        [
            pytest.param("obs", {"feature_type": "rna"}, None, id="obs-var-meta"),
            pytest.param("var", {"score": 2}, None, id="var-obs-meta"),
            pytest.param("var", None, "test", id="var-sample"),
        ],
    )
    def test_mask_is_none_when_only_restricting(self, two_samples, axis, filters, sampleid):
        """A filter consumed whole as a restriction leaves nothing to mask on its axis."""
        engine = AnnDataEngine(two_samples, axis=axis)
        plan = select(where=filters)
        plan = plan if sampleid is None else engine.on_sampleid(plan, sampleid)
        assert engine.select_masks(plan) is None

    def test_conjunct_is_refused_when_it_mixes_both_axes(self, adata):
        """A conjunct reading ``var`` and ``obs`` columns together compiles and fails as is."""
        plan = select(where=where("feature_type", "rna") | where("score", 1, ">"))
        with pytest.raises(CompileLookUpError, match="was invalid for table key"):
            AnnDataEngine(adata).select_data(plan)
