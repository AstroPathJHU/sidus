"""Behavior tests for the query coordinator: how a resolved plan becomes an annotated frame."""

import re

import dask
import dask.dataframe as dd
import pandas as pd
import pytest
from pydantic import ValidationError

from sidus.logging.exceptions import CompileLookUpError, QueryCoordinationError
from sidus.testing import (
    AnnDataConfig,
    create_anndata,
    key_values,
    label_values,
    refuse_compute,
)
from sidus.tools._query import (
    agg,
    alias,
    and_,
    col,
    join,
    or_,
    select,
    where,
)
from sidus.tools._query._coordinator import QueryCoordinator
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine


class TestJoinFreeEntry:
    """A plan without a join runs on the spatial frame engine alone."""

    def test_left_engine_answers_alone_when_unjoined(self, gdf):
        """A projection is checked but never narrows the frame; a grouped plan is grouped."""
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf))
        cd8 = where("phenotype", "CD8")
        out = coordinator.execute(select(column=col("score"), where=cd8))
        assert isinstance(out, type(gdf))
        assert list(out.columns) == list(gdf.columns)
        assert out["score"].tolist() == [0.1, 0.9, 0.2]
        with pytest.raises(CompileLookUpError, match="could not be found"):
            coordinator.execute(select(column=col("missing")))
        plan = select(column=agg("count", "sum"), where=cd8, groupby="cluster")
        out = coordinator.execute(plan, sampleid="test", region="test_shapes")
        assert isinstance(out, pd.DataFrame)
        assert list(out.itertuples(index=False, name=None)) == [("c", 9), ("b", 1)]


class TestJoinedEntry:
    """A joined plan splits by side and merges the annotation relation onto the frame."""

    @pytest.mark.parametrize(
        ("cell_join", "scores", "clusters"),
        [
            ("inner", [0.1, 0.5, 0.9], ["a", "b", "c"]),
            ("left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], ["a", "b", "c", None, None, None]),
        ],
        ids=["inner", "left"],
        indirect=["cell_join"],
    )
    def test_labels_attach_when_joined(self, gdf, table, cell_join, scores, clusters):
        """The output is the whole frame, one key column, and the projected labels."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, type(gdf))
        assert list(out.columns) == [*gdf.columns.drop("cluster"), "cluster"]
        assert out["score"].tolist() == scores
        assert label_values(out["cluster"]) == clusters

    def test_dask_frame_stays_lazy_when_joined(self, ddf, table, cell_join):
        """The joined plan stays lazy: no compute on the frame side until the caller asks."""
        plan = select(
            column=col("cluster", table_name="t"),
            where=where(col("phenotype"), "CD8"),
            join=cell_join,
        )
        with dask.config.set(scheduler=refuse_compute):
            out = QueryCoordinator(SpatialFrameEngine(ddf), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, dd.DataFrame)
        assert out.npartitions == ddf.npartitions
        computed = out.compute()
        assert computed["cell_id"].tolist() == ["test_cell_1", "test_cell_3"]
        assert label_values(computed["cluster"]) == ["a", "c"]


class TestGroupedJoinedEntry:
    """A joined grouped plan groups the annotated frame after the merge."""

    def test_table_key_groups_when_joined(self, gdf, table, cell_join):
        """Cells 1-3 group by the table's cluster after the merge."""
        plan = select(
            column=agg("count", "sum"), groupby=col("cluster", table_name="t"), join=cell_join
        )
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, pd.DataFrame)
        assert list(out.itertuples(index=False, name=None)) == [("a", 1), ("b", 2), ("c", 3)]

    @pytest.mark.parametrize("cell_join", ["left"], ids=["left"], indirect=True)
    def test_integer_key_stays_exact_when_left_join_misses(self, gdf, cell_join):
        """Cells 4-6 drop; ``2**53 + 1`` has no float64 and survives only if never promoted."""
        cells = ["test_cell_1", "test_cell_2", "test_cell_3"]
        large = 2**53 + 1
        graded = create_anndata(
            AnnDataConfig(count=3, instance_ids=cells, obs_cols={"grade": [1, large, large]})
        )
        plan = select(
            column=agg("count", "sum"), groupby=col("grade", table_name="t"), join=cell_join
        )
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(graded)).execute(plan)
        assert out["grade"].dtype == pd.Int64Dtype()
        assert list(out.itertuples(index=False, name=None)) == [(1, 1), (large, 5)]

    @pytest.mark.parametrize(
        ("cell_join", "expected"),
        [
            pytest.param("inner", [("CD8", 2), ("Tumor", 1)], id="inner"),
            pytest.param("left", [("CD8", 2), ("Treg", 0), ("Tumor", 1)], id="left"),
        ],
        indirect=["cell_join"],
    )
    def test_count_skips_unmatched_when_reduced(self, gdf, table, cell_join, expected):
        """Under ``left`` an unmatched cell adds no count; the frame key keeps its alias."""
        label = col("cluster", table_name="t")
        columns = [col("phenotype").alias("pheno"), agg(label, "count")]
        plan = select(column=columns, groupby="phenotype", join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert list(out.columns) == ["pheno", "cluster"]
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_label_reusing_binding_is_refused_when_grouped(self, gdf, table, cell_join):
        """The binding is read beside the table side, so a label reusing its name collides."""
        cluster = col("cluster", table_name="t")
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        aliased_key = [alias(cluster, "cell_id"), agg("count", "sum")]
        reduced_binding = agg(col("cell_id", table_name="t"), "count")
        for columns in (aliased_key, reduced_binding):
            plan = select(column=columns, groupby=cluster, join=cell_join)
            with pytest.raises(ValidationError, match="is projected more than once"):
                coordinator.execute(plan)

    def test_spot_filter_counts_once_when_grouped(self, gdf, spot_table, cell_join):
        """Cell 1 matches two ``b`` spots and still counts once, under no grain check."""
        plan = select(
            column=agg("count", "sum"),
            where=where(col("cluster", table_name="t"), "b"),
            groupby="phenotype",
            join=cell_join,
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(spot_table))
        out = coordinator.execute(plan)
        assert list(out.itertuples(index=False, name=None)) == [("CD8", 1), ("Tumor", 2)]

    def test_each_side_filters_its_relation_when_grouped(self, gdf, table, cell_join):
        """The frame's mean score is 0.45 over all six cells, keeping cells 2, 3, and 5."""
        plan = select(
            column=agg("count", "sum"),
            where=and_(
                where(col("score"), agg("score", "mean"), ">"),
                where(col("cluster", table_name="t"), ["b", "c"]),
            ),
            groupby=col("phenotype", table_name="t"),
            join=cell_join,
        )
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert list(out.itertuples(index=False, name=None)) == [("Treg", 3), ("Tumor", 2)]


class TestBindingKeyProjection:
    """The annotation sub-plan always projects the binding key, once."""

    def test_key_comes_out_once_when_projected_or_aliased(self, gdf, table, cell_join):
        """A projected key comes out once as the key; an aliased one is a label beside it."""
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        key = col("cell_id", table_name="t")
        plain = select(column=[key, col("cluster", table_name="t")], join=cell_join)
        out = coordinator.execute(plain)
        assert list(out.columns) == [*gdf.columns.drop("cluster"), "cluster"]
        assert label_values(out["cluster"]) == ["a", "b", "c"]
        out = coordinator.execute(select(column=alias(key, "cid"), join=cell_join))
        assert label_values(out["cid"]) == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2", "test_cell_3"]


class TestWhereSplitting:
    """Each relation applies the conjuncts that read it; none may read both."""

    def test_each_side_filters_when_conjuncts_split(self, gdf, table, cell_join):
        """A frame conjunct filters the frame and a table conjunct the annotation."""
        plan = select(
            column=col("cluster", table_name="t"),
            where=and_(
                where(col("phenotype"), "CD8"),
                where(col("cluster", table_name="t"), ["a", "b"]),
            ),
            join=cell_join,
        )
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert key_values(out, "cell_id") == ["test_cell_1"]
        assert label_values(out["cluster"]) == ["a"]

    def test_key_attaches_once_when_filtering(self, gdf, spot_table, cell_join):
        """A where-only side attaches the key alone, deduplicated, so cell 1 binds once."""
        plan = select(where=where(col("cluster", table_name="t"), "b"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(spot_table))
        out = coordinator.execute(plan)
        assert out["score"].tolist() == [0.1, 0.5]
        assert not {*out.columns} - {*gdf.columns, "cell_id"}

    def test_predicate_is_refused_when_it_reads_both_sides(self, gdf, table, cell_join):
        """An ``or`` spanning the frame and the table cannot split."""
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        label = col("cluster", table_name="t")
        spanning = or_(where(col("phenotype"), "CD8"), where(label, "a"))
        with pytest.raises(QueryCoordinationError, match="reads both the spatial frame"):
            coordinator.execute(select(column=label, where=spanning, join=cell_join))


class _DaskTableEngine(AnnDataEngine):
    """A table engine returning its relation as a two-partition dask frame."""

    def select_data(self, expr):
        """The relation as a dask frame, which the coordinator must materialize itself."""
        return dd.from_pandas(super().select_data(expr), npartitions=2)


class TestGrainRule:
    """A labeled annotation relation is unique on its binding, checked before the merge."""

    def test_finer_grain_is_refused_when_labeled(self, ddf, spot_table, cell_join):
        """A finer grain raises before any compute, naming what repeats."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(ddf), AnnDataEngine(spot_table))
        with (
            dask.config.set(scheduler=refuse_compute),
            pytest.raises(QueryCoordinationError, match="with no filtering applied"),
        ):
            coordinator.execute(plan)

    def test_repeat_is_refused_when_absent_from_frame(self, gdf, cell_join):
        """The rule is a property of the relation: no frame-key pushdown narrows it first."""
        cells = ["test_cell_9", "test_cell_9"]
        table = create_anndata(
            AnnDataConfig(count=2, instance_ids=cells, obs_cols={"cluster": ["a", "b"]})
        )
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        with pytest.raises(QueryCoordinationError, match="repeat"):
            coordinator.execute(plan)

    @pytest.mark.parametrize(
        ("sample", "region", "match"),
        [
            ("test", None, "filtered to sample 'test'"),
            (None, "test_shapes", "filtered to region 'test_shapes'"),
            ("other", "other_shapes", "with no filtering applied"),
        ],
        ids=["sample", "region", "neither-carried"],
    )
    def test_restriction_is_named_when_applied(self, gdf, cell_join, sample, region, match):
        """The grain message names a sample or region restriction only when one applied."""
        cells = ["test_cell_1", "test_cell_1", "test_cell_2"]
        table = create_anndata(
            AnnDataConfig(count=3, instance_ids=cells, obs_cols={"cluster": ["a", "b", "c"]})
        )
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        with pytest.raises(QueryCoordinationError, match=match):
            coordinator.execute(plan, sampleid=sample, region=region)

    def test_reuse_across_regions_passes_when_restricted_to_one(self, gdf, cell_join):
        """Restricting to one region precedes the check, so another region's reuse passes."""
        cells = ["test_cell_1", "test_cell_2"] * 2
        table = create_anndata(
            AnnDataConfig(count=4, instance_ids=cells, obs_cols={"cluster": list("abxy")})
        )
        table.obs["regions"] = pd.Categorical(["test_shapes"] * 2 + ["other_shapes"] * 2)
        table.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        with pytest.raises(QueryCoordinationError, match="repeat"):
            coordinator.execute(plan)
        out = coordinator.execute(plan, region="test_shapes")
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "b"]

    def test_declared_grain_is_violated_when_binding_is_the_pair(self, gdf):
        """A binding equal to ``(region_key, instance_key)`` is the declared grain itself."""
        right = col("cell_id", table_name="t")
        pair = join(col("cell_id"), ("region", "cell_id"), right, ("regions", "cell_id"))
        plan = select(column=col("cluster", table_name="t"), join=pair)
        coordinator = QueryCoordinator(
            SpatialFrameEngine(gdf),
            AnnDataEngine(
                create_anndata(
                    AnnDataConfig(
                        count=3,
                        instance_ids=["test_cell_1", "test_cell_1", "test_cell_2"],
                        obs_cols={"cluster": ["a", "b", "c"]},
                    )
                )
            ),
        )
        expected = re.escape("but carries repeated ['regions', 'cell_id']")
        with pytest.raises(QueryCoordinationError, match=expected):
            coordinator.execute(plan)

    def test_grain_reads_the_tuple_when_binding_is_compound(self, gdf):
        """A component repeating alone passes; the whole tuple repeating is refused."""
        cells = ["test_cell_1", "test_cell_1", "test_cell_2"]
        phenotypes, counts = ["CD8", "Tumor", "Tumor"], [1, 1, 2]
        obs_cols = {"phenotype": phenotypes, "count": counts, "cluster": ["a", "b", "c"]}
        table = create_anndata(AnnDataConfig(count=3, instance_ids=cells, obs_cols=obs_cols))
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        right, label = col("cell_id", table_name="t"), col("cluster", table_name="t")
        distinct = ("cell_id", "phenotype")
        plan = select(column=label, join=join(col("cell_id"), distinct, right, distinct))
        out = coordinator.execute(plan)
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "c"]
        #
        repeated = ("cell_id", "count")
        plan = select(column=label, join=join(col("cell_id"), repeated, right, repeated))
        with pytest.raises(QueryCoordinationError, match="repeat"):
            coordinator.execute(plan)

    def test_grain_passes_when_where_selects_one_row(self, gdf, spot_table, cell_join):
        """Restricting to one spot per cell satisfies the rule and attaches the labels."""
        plan = select(
            column=col("spot_id", table_name="t"),
            where=where(col("cluster", table_name="t"), "a"),
            join=cell_join,
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(spot_table))
        out = coordinator.execute(plan)
        assert key_values(out, "cell_id") == ["test_cell_2", "test_cell_3"]
        assert label_values(out["spot_id"]) == ["test_spot_3", "test_spot_5"]

    def test_null_table_keys_drop_when_checked(self, gdf, cell_join):
        """Two null keys are not a repeat, and a null key never binds a frame row."""
        cells = ["test_cell_1", None, None]
        table = create_anndata(
            AnnDataConfig(count=3, instance_ids=cells, obs_cols={"cluster": ["a", "b", "c"]})
        )
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert out["score"].tolist() == [0.1]
        assert label_values(out["cluster"]) == ["a"]

    def test_dask_relation_computes_once_when_merged(self, ddf, table, cell_join, mocker):
        """The relation is materialized once for the check and the merge; the frame stays lazy."""
        spy = mocker.spy(dd.DataFrame, "compute")
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(ddf), _DaskTableEngine(table)).execute(plan)
        assert spy.call_count == 1
        assert isinstance(out, dd.DataFrame)
        assert label_values(out.compute()["cluster"]) == ["a", "b", "c"]
