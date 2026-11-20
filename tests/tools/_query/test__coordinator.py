"""Behavior tests for the query coordinator: how a resolved plan becomes an annotated frame."""

import re

import dask
import dask.dataframe as dd
import pandas as pd
import pytest
from pydantic import ValidationError

from sidus.logging.exceptions import CompileError, CompileLookUpError, QueryCoordinationError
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
    groupby,
    join,
    or_,
    select,
    where,
)
from sidus.tools._query._coordinator import QueryCoordinator
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine
from sidus.utils._utils import _safe_compute


class TestJoinFreeEntry:
    """A plan without a join runs on the spatial frame engine alone."""

    def test_projection_is_checked_but_never_narrows_when_unjoined(self, frame):
        """A frame-side projection must exist, yet the whole filtered frame is returned."""
        coordinator = QueryCoordinator(SpatialFrameEngine(frame))
        out = coordinator.execute(select(column=col("score"), where=where("phenotype", "CD8")))
        assert isinstance(out, type(frame))
        assert list(out.columns) == list(frame.columns)
        assert _safe_compute(out)["score"].tolist() == [0.1, 0.9, 0.2]
        with pytest.raises(CompileLookUpError, match="could not be found"):
            coordinator.execute(select(column=col("missing")))

    @pytest.mark.parametrize(
        ("column_table", "where_table"),
        [("t", None), (None, "t")],
        ids=["projection", "filter"],
    )
    def test_table_read_is_refused_when_unjoined(self, gdf, column_table, where_table):
        """Without a join there is no annotation relation, so a table-side read is refused."""
        plan = select(
            column=col("score", table_name=column_table),
            where=where(col("phenotype", table_name=where_table), "CD8"),
        )
        with pytest.raises(CompileError, match="addressed at the table 't'"):
            QueryCoordinator(SpatialFrameEngine(gdf)).execute(plan)

    def test_frame_engine_groups_when_unjoined(self, frame):
        """With no table engine, the frame engine alone groups the filtered rows."""
        plan = select(
            column=agg("count", "sum"), where=where("phenotype", "CD8"), groupby="cluster"
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(frame))
        out = coordinator.execute(plan, sampleid="test", region="test_shapes")
        #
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
    def test_labels_attach_when_joined(self, frame, table, cell_join, scores, clusters):
        """The output is the whole frame, one key column, and the projected labels."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, type(frame))
        computed = _safe_compute(out)
        assert list(computed.columns) == [*frame.columns.drop("cluster"), "cluster"]
        assert computed["score"].tolist() == scores
        assert label_values(computed["cluster"]) == clusters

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

    @pytest.mark.parametrize("cell_join", ["inner", "left"], indirect=True)
    def test_table_key_groups_when_joined(self, frame, table, cell_join):
        """Cells 1-3 key by the table's cluster; an unmatched cell names no group and drops."""
        plan = select(
            column=agg("count", "sum"), groupby=col("cluster", table_name="t"), join=cell_join
        )
        out = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, pd.DataFrame)
        assert list(out.itertuples(index=False, name=None)) == [("a", 1), ("b", 2), ("c", 3)]

    @pytest.mark.parametrize("cell_join", ["left"], indirect=True)
    def test_integer_key_stays_exact_when_left_join_misses(self, frame, cell_join):
        """Cells 4-6 drop; ``2**53 + 1`` has no float64 and survives only if never promoted."""
        cells = ["test_cell_1", "test_cell_2", "test_cell_3"]
        large = 2**53 + 1
        graded = create_anndata(
            AnnDataConfig(count=3, instance_ids=cells, obs_cols={"grade": [1, large, large]})
        )
        plan = select(
            column=agg("count", "sum"), groupby=col("grade", table_name="t"), join=cell_join
        )
        out = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(graded)).execute(plan)
        assert out["grade"].dtype == pd.Int64Dtype()
        assert list(out.itertuples(index=False, name=None)) == [(1, 1), (large, 5)]

    def test_listed_groups_follow_table_categories_when_joined(self, frame, table, cell_join):
        """The key takes the table's categories; the filtered-out ``b`` is an identity row."""
        cluster = col("cluster", table_name="t")
        plan = select(
            column=agg("count", "sum"),
            where=where(cluster, ["a", "c"]),
            groupby=groupby(cluster, groups=["c", "b", "a"]),
            join=cell_join,
        )
        out = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        assert list(out["cluster"].cat.categories) == ["a", "b", "c"]
        assert list(out.itertuples(index=False, name=None)) == [("c", 3), ("b", 0), ("a", 1)]

    @pytest.mark.parametrize(
        ("cell_join", "expected"),
        [
            pytest.param("inner", [("CD8", 2), ("Tumor", 1)], id="inner"),
            pytest.param("left", [("CD8", 2), ("Treg", 0), ("Tumor", 1)], id="left"),
        ],
        indirect=["cell_join"],
    )
    def test_count_skips_unmatched_when_reduced(self, frame, table, cell_join, expected):
        """Under ``left`` an unmatched cell adds no count; the frame key keeps its alias.

        The alias names the key whether the projection or the grouping carries it.
        """
        label = col("cluster", table_name="t")
        columns = [col("phenotype").alias("pheno"), agg(label, "count")]
        plan = select(column=columns, groupby="phenotype", join=cell_join)
        keyed = select(
            column=agg(label, "count"), groupby=col("phenotype").alias("pheno"), join=cell_join
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))
        out = coordinator.execute(plan)
        assert list(out.columns) == ["pheno", "cluster"]
        assert list(out.itertuples(index=False, name=None)) == expected
        pd.testing.assert_frame_equal(coordinator.execute(keyed), out)

    def test_block_operand_is_refused_when_grouped(self, gdf, table, cell_join):
        """A layer read is a block, refused beside the binding key before any read."""
        layer = col(layer_name="normalized", table_name="t")
        plan = select(column=agg(layer, "mean"), groupby="phenotype", join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        with pytest.raises(CompileError, match="holds one value per row"):
            coordinator.execute(plan)

    def test_label_reusing_binding_is_refused_when_grouped(self, gdf, table, cell_join):
        """The binding is read beside the table side, so a label reusing its name collides."""
        cluster = col("cluster", table_name="t")
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        aliased_key = [alias(cluster, "cell_id"), agg("count", "sum")]
        reduced_binding = agg(col("cell_id", table_name="t"), "count")
        for columns in (aliased_key, reduced_binding):
            plan = select(column=columns, groupby=cluster, join=cell_join)
            with pytest.raises(ValidationError, match="'cell_id' is projected more than"):
                coordinator.execute(plan)

    def test_spot_filter_counts_once_when_grouped(self, frame, spot_table, cell_join):
        """Cell 1 matches two ``b`` spots and still counts once, under no grain check."""
        plan = select(
            column=agg("count", "sum"),
            where=where(col("cluster", table_name="t"), "b"),
            groupby="phenotype",
            join=cell_join,
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(spot_table))
        out = coordinator.execute(plan)
        assert list(out.itertuples(index=False, name=None)) == [("CD8", 1), ("Tumor", 2)]

    def test_each_side_filters_its_relation_when_grouped(self, frame, table, cell_join):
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
        out = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        assert list(out.itertuples(index=False, name=None)) == [("Treg", 3), ("Tumor", 2)]


class TestBindingKeyProjection:
    """The annotation sub-plan always projects the binding key, once."""

    @pytest.fixture(autouse=True)
    def setup(self, frame, table):
        """A coordinator over either frame and the three-cell table."""
        # pylint: disable=attribute-defined-outside-init
        self.frame = frame
        self.coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))

    def test_key_is_projected_once_when_plan_projects_or_aliases_it(self, cell_join):
        """A projected key is the key and comes out once; an aliased one is a label beside it."""
        key = col("cell_id", table_name="t")
        plain = select(column=[key, col("cluster", table_name="t")], join=cell_join)
        out = _safe_compute(self.coordinator.execute(plain))
        assert list(out.columns) == [*self.frame.columns.drop("cluster"), "cluster"]
        assert label_values(out["cluster"]) == ["a", "b", "c"]
        aliased = select(column=alias(key, "cid"), join=cell_join)
        out = _safe_compute(self.coordinator.execute(aliased))
        assert label_values(out["cid"]) == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2", "test_cell_3"]

    def test_every_key_is_projected_when_binding_is_compound(self):
        """A compound binding projects one column per name and matches on the pair."""
        keys = ("cell_id", "phenotype")
        compound = join(col("cell_id"), keys, col("cell_id", table_name="t"), keys)
        plan = select(column=col("cluster", table_name="t"), join=compound)
        out = _safe_compute(self.coordinator.execute(plan))
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "b"]


class TestWhereSplitting:
    """Each relation applies the conjuncts that read it; none may read both."""

    def test_each_side_filters_when_conjuncts_split(self, frame, table, cell_join):
        """A frame conjunct filters the frame and a table conjunct the annotation."""
        plan = select(
            column=col("cluster", table_name="t"),
            where=and_(
                where(col("phenotype"), "CD8"),
                where(col("cluster", table_name="t"), ["a", "b"]),
            ),
            join=cell_join,
        )
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert key_values(out, "cell_id") == ["test_cell_1"]
        assert label_values(out["cluster"]) == ["a"]

    @pytest.mark.parametrize(
        ("grain", "cell_join", "scores"),
        [
            pytest.param("table", "inner", [0.5], id="cells-inner"),
            pytest.param("table", "left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], id="cells-left"),
            pytest.param("spot_table", "inner", [0.1, 0.5], id="spots-inner-any-semantics"),
            pytest.param(
                "spot_table", "left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], id="spots-left"
            ),
        ],
        indirect=["cell_join"],
    )
    def test_key_attaches_once_when_filtering(self, request, frame, grain, cell_join, scores):
        """A where-only side attaches the key alone, deduplicated, under either ``how``."""
        relation = request.getfixturevalue(grain)
        plan = select(where=where(col("cluster", table_name="t"), "b"), join=cell_join)
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(relation)).execute(plan)
        )
        assert out["score"].tolist() == scores
        assert not {*out.columns} - {*frame.columns, "cell_id"}

    @pytest.mark.parametrize(
        ("cell_join", "scores"),
        [("inner", [0.9]), ("left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2])],
        ids=["inner", "left"],
        indirect=["cell_join"],
    )
    def test_ragged_any_filters_when_joined(self, frame, adata_awkward, cell_join, scores):
        """An ``any`` over a ragged table predicate filters the frame to the cells it matches."""
        plan = select(where=agg(where(col("awk:a", table_name="t"), 5), "any"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(adata_awkward))
        out = _safe_compute(coordinator.execute(plan))
        assert out["score"].tolist() == scores
        assert not {*out.columns} - {*frame.columns, "cell_id"}

    def test_bare_ragged_filter_is_refused_when_joined(self, gdf, adata_awkward, cell_join):
        """The binding key the coordinator projects is flat, so a bare ragged filter is refused."""
        plan = select(where=where(col("awk:a", table_name="t"), 5), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(adata_awkward))
        with pytest.raises(CompileError, match="mask of an incompatible shape"):
            coordinator.execute(plan)

    def test_predicate_is_refused_when_it_reads_both_sides(self, gdf, table, cell_join):
        """An ``or`` spanning sides, or a frame column against a table one, cannot split."""
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        label = col("cluster", table_name="t")
        spanning = or_(where(col("phenotype"), "CD8"), where(label, "a"))
        compared = where(col("phenotype"), col("phenotype", table_name="t"))
        with pytest.raises(QueryCoordinationError, match="reads both the spatial frame"):
            coordinator.execute(select(column=label, where=spanning, join=cell_join))
        with pytest.raises(QueryCoordinationError, match="reads both the spatial frame"):
            coordinator.execute(select(column=label, where=compared, join=cell_join))


class TestGrainAssertion:
    """A caller's ``instance_key`` assertion is verified against the table's declared keys."""

    @pytest.fixture(autouse=True)
    def setup(self, gdf, table):
        """A coordinator over the cell polygons and the three-cell table."""
        # pylint: disable=attribute-defined-outside-init
        self.coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))

    @pytest.mark.parametrize(
        "instance_key", ["cell_id", ("regions", "cell_id")], ids=["str", "tuple"]
    )
    def test_plan_runs_when_assertion_matches_declared_keys(self, cell_join, instance_key):
        """A ``str`` names the instance key; a tuple names the region-key/instance-key pair."""
        asserting = col("cluster", table_name="t", instance_key=instance_key)
        out = self.coordinator.execute(select(column=asserting, join=cell_join))
        assert label_values(out["cluster"]) == ["a", "b", "c"]

    @pytest.mark.parametrize(
        ("slot", "instance_key"),
        [
            pytest.param("projection", "spot_id", id="str-in-the-projection"),
            pytest.param("filter", ("sampleid", "cell_id"), id="tuple-in-the-filter"),
            pytest.param("right", "spot_id", id="str-on-the-join"),
        ],
    )
    def test_plan_is_refused_when_assertion_mismatches(self, slot, instance_key):
        """Every table-side assertion is checked, naming the asserted and the declared keys."""
        asserted = {slot: instance_key}
        plan = select(
            column=col("cluster", table_name="t", instance_key=asserted.get("projection")),
            where=where(
                col("cluster", table_name="t", instance_key=asserted.get("filter")),
                ["a", "b", "c"],
            ),
            join=join(
                col("cell_id"),
                "cell_id",
                col("cell_id", table_name="t", instance_key=asserted.get("right")),
                "cell_id",
            ),
        )
        expected = re.escape(
            f"{instance_key!r}, but table 't' declares instance key 'cell_id'"
        )
        with pytest.raises(QueryCoordinationError, match=expected):
            self.coordinator.execute(plan)


class _DaskTableEngine(AnnDataEngine):
    """A table engine returning its relation as a two-partition dask frame."""

    def select_data(self, expr):
        """The relation as a dask frame, which the coordinator must materialize itself."""
        return dd.from_pandas(super().select_data(expr), npartitions=2)


class TestGrainRule:
    """A labeled annotation relation is unique on its binding, checked before the merge."""

    @pytest.fixture
    def repeated_cells(self):
        """A ``cell_id``-grained table whose first cell repeats: cells 1, 1, 2."""
        cells = ["test_cell_1", "test_cell_1", "test_cell_2"]
        return create_anndata(
            AnnDataConfig(count=3, instance_ids=cells, obs_cols={"cluster": ["a", "b", "c"]})
        )

    @pytest.mark.parametrize("cell_join", ["inner", "left"], indirect=True)
    def test_finer_grain_is_refused_when_labeled(self, frame, spot_table, cell_join):
        """A finer grain raises before any compute under either ``how``, naming what repeats."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(spot_table))
        expected = r"bound on 'cell_id'; with no restriction, 2 binding value\(s\) repeat"
        with (
            dask.config.set(scheduler=refuse_compute),
            pytest.raises(QueryCoordinationError, match=expected),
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
        with pytest.raises(QueryCoordinationError, match=r"repeat \(e.g. 'test_cell_9'\)"):
            coordinator.execute(plan)

    @pytest.mark.parametrize(
        ("sampleid", "region", "constrained", "restriction"),
        [
            pytest.param(None, None, None, "with no restriction", id="none"),
            pytest.param("test", None, None, "with restriction to sample 'test'", id="sample"),
            pytest.param(
                None,
                "test_shapes",
                None,
                "with restriction to region 'test_shapes'",
                id="region",
            ),
            pytest.param(
                "test",
                "test_shapes",
                None,
                "with restriction to sample 'test' and region 'test_shapes'",
                id="sample-and-region",
            ),
            pytest.param(
                "other", "other_shapes", None, "with no restriction", id="neither-carried"
            ),
            pytest.param(
                "test",
                "test_shapes",
                where(col("sampleid", table_name="t"), "test")
                & where(col("regions", table_name="t"), "test_shapes"),
                "with no restriction",
                id="both-user-constrained",
            ),
        ],
    )
    def test_message_names_applied_restrictions_when_grain_repeats(
        self, gdf, repeated_cells, cell_join, sampleid, region, constrained, restriction
    ):
        """The restrictions named are those the engine applied, never a user's own filter."""
        plan = select(column=col("cluster", table_name="t"), where=constrained, join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(repeated_cells))
        expected = re.escape(f"carries repeated 'cell_id' {restriction}; 1 value(s) repeat")
        with pytest.raises(QueryCoordinationError, match=expected):
            coordinator.execute(plan, sampleid=sampleid, region=region)

    def test_reuse_across_regions_passes_when_restricted_to_one(self, frame, cell_join):
        """The region restriction precedes the check, so another region's reuse is no repeat."""
        cells = ["test_cell_1", "test_cell_2"] * 2
        table = create_anndata(
            AnnDataConfig(count=4, instance_ids=cells, obs_cols={"cluster": list("abxy")})
        )
        table.obs["regions"] = pd.Categorical(["test_shapes"] * 2 + ["other_shapes"] * 2)
        table.uns["spatialdata_attrs"]["region"] = ["test_shapes", "other_shapes"]
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))
        with pytest.raises(QueryCoordinationError, match="2 value\\(s\\) repeat"):
            coordinator.execute(plan)
        out = _safe_compute(coordinator.execute(plan, region="test_shapes"))
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "b"]

    def test_declared_grain_is_violated_when_binding_is_the_pair(self, gdf, repeated_cells):
        """A binding equal to ``(region_key, instance_key)`` is the declared grain itself."""
        right = col("cell_id", table_name="t")
        pair = join(col("cell_id"), ("region", "cell_id"), right, ("regions", "cell_id"))
        plan = select(column=col("cluster", table_name="t"), join=pair)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(repeated_cells))
        expected = re.escape("but carries repeated ('regions', 'cell_id')")
        with pytest.raises(QueryCoordinationError, match=expected):
            coordinator.execute(plan)

    def test_grain_reads_the_tuple_when_binding_is_compound(self, frame):
        """A component repeating alone passes; the whole tuple repeating is refused."""
        cells = ["test_cell_1", "test_cell_1", "test_cell_2"]
        obs_cols = {"phenotype": ["CD8", "Tumor", "Tumor"], "count": [1, 1, 2]}
        obs_cols["cluster"] = ["a", "b", "c"]
        table = create_anndata(AnnDataConfig(count=3, instance_ids=cells, obs_cols=obs_cols))
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))
        right, label = col("cell_id", table_name="t"), col("cluster", table_name="t")
        distinct, repeated = ("cell_id", "phenotype"), ("cell_id", "count")
        plan = select(column=label, join=join(col("cell_id"), distinct, right, distinct))
        out = _safe_compute(coordinator.execute(plan))
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "c"]
        plan = select(column=label, join=join(col("cell_id"), repeated, right, repeated))
        expected = re.escape("1 binding value(s) repeat (e.g. ('test_cell_1', 1))")
        with pytest.raises(QueryCoordinationError, match=expected):
            coordinator.execute(plan)

    def test_grain_passes_when_where_selects_one_row(self, frame, spot_table, cell_join):
        """An explicit restriction to one spot per cell satisfies the rule and attaches labels."""
        plan = select(
            column=col("spot_id", table_name="t"),
            where=where(col("cluster", table_name="t"), "a"),
            join=cell_join,
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(spot_table))
        out = _safe_compute(coordinator.execute(plan))
        assert key_values(out, "cell_id") == ["test_cell_2", "test_cell_3"]
        assert label_values(out["spot_id"]) == ["test_spot_3", "test_spot_5"]

    @pytest.mark.parametrize(
        ("cell_join", "scores", "clusters"),
        [
            ("inner", [0.1], ["a"]),
            ("left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], ["a", None, None, None, None, None]),
        ],
        ids=["inner", "left"],
        indirect=["cell_join"],
    )
    def test_null_table_keys_drop_when_checked(self, frame, cell_join, scores, clusters):
        """Two null keys are not a repeat, and a null key never binds a frame row."""
        cells = ["test_cell_1", None, None]
        table = create_anndata(
            AnnDataConfig(count=3, instance_ids=cells, obs_cols={"cluster": ["a", "b", "c"]})
        )
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert out["score"].tolist() == scores
        assert label_values(out["cluster"]) == clusters

    @pytest.mark.parametrize(
        ("how", "scores", "clusters"),
        [
            ("inner", [0.1, 0.9, 0.3, 0.7, 0.2], ["x", "x", "y", "z", "x"]),
            ("left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], ["x", None, "x", "y", "z", "x"]),
        ],
        ids=["inner-drops-the-row", "left-keeps-a-null-label"],
    )
    def test_null_frame_keys_bind_nothing_when_joined(self, frame, how, scores, clusters):
        """A null frame key binds nothing: dropped under ``inner``, null-labeled under ``left``."""
        nulled = frame.assign(phenotype=frame["phenotype"].mask(frame["score"] == 0.5))
        obs_cols = {"phenotype": ["CD8", "Treg", "Tumor"], "cluster": ["x", "y", "z"]}
        table = create_anndata(AnnDataConfig(count=3, obs_cols=obs_cols))
        right = col("phenotype", table_name="t")
        binding = join(col("phenotype"), "phenotype", right, "phenotype", how=how)
        plan = select(column=col("cluster", table_name="t"), join=binding)
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(nulled), AnnDataEngine(table)).execute(plan)
        )
        assert out["score"].tolist() == scores
        assert label_values(out["cluster"]) == clusters

    def test_dask_relation_computes_once_when_merged(self, ddf, table, cell_join, mocker):
        """The relation is materialized once for the check and the merge; the frame stays lazy."""
        spy = mocker.spy(dd.DataFrame, "compute")
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(ddf), _DaskTableEngine(table)).execute(plan)
        assert spy.call_count == 1
        assert isinstance(out, dd.DataFrame)
        assert label_values(out.compute()["cluster"]) == ["a", "b", "c"]


class TestCoordinationErrors:
    """Every contract violation raises through one coordination family, by case."""

    @pytest.mark.parametrize(
        "given",
        [(), ("left", "left_on"), ("right", "right_on")],
        ids=["policy-only", "left-only", "right-only"],
    )
    def test_partial_join_is_refused_when_executed(self, gdf, table, given):
        """A partial join is refused, never completed: completion is the resolver's job."""
        slots = {
            "left": col("cell_id"),
            "left_on": "cell_id",
            "right": col("cell_id", table_name="t"),
            "right_on": "cell_id",
        }
        partial = join(**{slot: slots[slot] for slot in given}, how="left")
        plan = select(column=col("cluster", table_name="t"), join=partial)
        with pytest.raises(QueryCoordinationError, match="never completes a join"):
            QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)

    @pytest.mark.parametrize(
        ("left_table", "right_table"),
        [("t", "t"), (None, None), ("t", None)],
        ids=["left-pinned", "right-unpinned", "swapped"],
    )
    def test_join_is_refused_when_off_contract(self, gdf, table, left_table, right_table):
        """``left`` reads the frame and ``right`` a pinned table; sides are never swapped."""
        left = col("cell_id", table_name=left_table)
        right = col("cell_id", table_name=right_table)
        plan = select(
            column=col("cluster", table_name="t"), join=join(left, "cell_id", right, "cell_id")
        )
        with pytest.raises(QueryCoordinationError, match="breaks the side contract"):
            QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)

    @pytest.mark.parametrize(
        ("projected", "filtered"), [("u", "t"), ("t", "u")], ids=["projection", "filter"]
    )
    def test_refused_when_another_table(self, gdf, table, cell_join, projected, filtered):
        """Every table-side column reads the join's table; another table is never assumed."""
        plan = select(
            column=col("cluster", table_name=projected),
            where=where(col("cluster", table_name=filtered), "a"),
            join=cell_join,
        )
        with pytest.raises(QueryCoordinationError, match="not the join's table 't'"):
            QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)

    def test_joined_plan_is_refused_when_an_engine_cannot_run_it(self, gdf, table, cell_join):
        """A joined plan needs a table engine and a frame engine that can merge."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        with pytest.raises(QueryCoordinationError, match="built without a table engine"):
            QueryCoordinator(SpatialFrameEngine(gdf)).execute(plan)
        with pytest.raises(QueryCoordinationError, match="cannot merge"):
            QueryCoordinator(AnnDataEngine(table), AnnDataEngine(table)).execute(plan)

    def test_frame_key_is_refused_before_compute_when_missing(self, frame, table):
        """The frame-side key is checked against the frame's metadata, never its values."""
        left = alias(col("cell_id"), "cell_ref")
        binding = join(left, "cell_ref", col("cell_id", table_name="t"), "cell_id")
        plan = select(column=col("cluster", table_name="t"), join=binding)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))
        with (
            dask.config.set(scheduler=refuse_compute),
            pytest.raises(QueryCoordinationError, match="'cell_ref' is not a column or index"),
        ):
            coordinator.execute(plan)
