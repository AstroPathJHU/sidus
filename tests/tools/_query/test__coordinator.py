"""Behavior tests for the query coordinator: how a resolved plan becomes an annotated frame."""

import re

import dask
import dask.dataframe as dd
import pandas as pd
import pytest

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

    def test_the_whole_filtered_frame_is_returned_when_the_plan_has_no_join(self, frame):
        """The frame side is filter-only: no projection narrows it, no region restricts it."""
        plan = select(column=col("score"), where=where(col("phenotype"), "CD8"))
        coordinator = QueryCoordinator(SpatialFrameEngine(frame))
        out = coordinator.execute(plan)
        assert isinstance(out, type(frame))
        assert list(out.columns) == list(frame.columns)
        assert _safe_compute(out)["score"].tolist() == [0.1, 0.9, 0.2]
        regioned = coordinator.execute(plan, region="test_shapes")
        assert _safe_compute(regioned)["score"].tolist() == [0.1, 0.9, 0.2]

    @pytest.mark.parametrize(
        ("column_table", "where_table"),
        [
            pytest.param("t", None, id="projection"),
            pytest.param(None, "t", id="filter"),
        ],
    )
    def test_the_plan_is_refused_when_it_addresses_a_table_without_a_join(
        self, frame, column_table, where_table
    ):
        """Without a join there is no annotation relation, so a table-side read is refused."""
        plan = select(
            column=col("score", table_name=column_table),
            where=where(col("phenotype", table_name=where_table), "CD8"),
        )
        with pytest.raises(CompileError, match="addressed at the table 't'"):
            QueryCoordinator(SpatialFrameEngine(frame)).execute(plan)

    def test_the_frame_projection_is_refused_when_its_column_does_not_exist(self, frame):
        """A frame-side projection is validated to exist even though it never narrows."""
        plan = select(column=col("missing"))
        with pytest.raises(CompileLookUpError, match="could not be found"):
            QueryCoordinator(SpatialFrameEngine(frame)).execute(plan)

    def test_the_plan_is_refused_at_entry_when_it_groups(self, gdf, table, cell_join):
        """A grouped plan is refused joined or not, never run ungrouped by the sub-plans."""
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        plan = select(column="score", where=where("phenotype", "CD8"), groupby="phenotype")
        label = col("cluster", table_name="t")
        joined = select(column=label, join=cell_join, groupby="phenotype")
        for grouped in (plan, joined):
            with pytest.raises(NotImplementedError, match=r"'groupby'.*phenotype"):
                coordinator.execute(grouped)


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
    def test_the_labels_are_merged_onto_the_whole_frame_when_the_plan_joins(
        self, frame, table, cell_join, scores, clusters
    ):
        """The output is the whole frame, one key column, and the projected labels."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, type(frame))
        computed = _safe_compute(out)
        assert list(computed.columns) == [*frame.columns, "cluster"]
        assert computed["score"].tolist() == scores
        assert label_values(computed["cluster"]) == clusters

    def test_nothing_is_computed_when_a_dask_frame_is_joined(self, ddf, table, cell_join):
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


class TestBindingKeyProjection:
    """The annotation sub-plan always projects the binding key, once."""

    @pytest.fixture(autouse=True)
    def setup(self, frame, table):
        """A coordinator over either frame and the three-cell table."""
        # pylint: disable=attribute-defined-outside-init
        self.frame = frame
        self.coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))

    def test_the_key_is_not_projected_twice_when_the_plan_already_projects_it(self, cell_join):
        """A projected key is the key: the relation carries it once beside the labels."""
        columns = [col("cell_id", table_name="t"), col("cluster", table_name="t")]
        out = _safe_compute(self.coordinator.execute(select(column=columns, join=cell_join)))
        assert list(out.columns) == [*self.frame.columns, "cluster"]
        assert label_values(out["cluster"]) == ["a", "b", "c"]

    def test_the_key_is_projected_beside_its_alias_when_the_plan_aliases_it(self, cell_join):
        """An alias is a label, not the key, so both the alias and the key come out."""
        plan = select(column=alias(col("cell_id", table_name="t"), "cid"), join=cell_join)
        out = _safe_compute(self.coordinator.execute(plan))
        assert label_values(out["cid"]) == ["test_cell_1", "test_cell_2", "test_cell_3"]
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2", "test_cell_3"]

    def test_every_key_is_projected_when_the_binding_is_compound(self):
        """A compound binding projects one column per name and matches on the pair."""
        keys = ("cell_id", "phenotype")
        compound = join(col("cell_id"), keys, col("cell_id", table_name="t"), keys)
        plan = select(column=col("cluster", table_name="t"), join=compound)
        out = _safe_compute(self.coordinator.execute(plan))
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "b"]


class TestWhereSplitting:
    """Each relation applies the conjuncts that read it; none may read both."""

    def test_each_side_filters_its_own_relation_when_the_conjuncts_are_split(
        self, frame, table, cell_join
    ):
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
            pytest.param("cells", "inner", [0.5], id="cells-inner"),
            pytest.param("cells", "left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], id="cells-left"),
            pytest.param("spots", "inner", [0.1, 0.5], id="spots-inner-any-semantics"),
            pytest.param("spots", "left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], id="spots-left"),
        ],
        indirect=["cell_join"],
    )
    def test_only_the_key_is_attached_once_per_row_when_the_table_side_only_filters(
        self, frame, table, spot_table, grain, cell_join, scores
    ):
        """A where-only side attaches the key alone, deduplicated, under either ``how``."""
        relation = {"cells": table, "spots": spot_table}[grain]
        plan = select(where=where(col("cluster", table_name="t"), "b"), join=cell_join)
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(relation)).execute(plan)
        )
        assert out["score"].tolist() == scores
        assert not {*out.columns} - {*frame.columns, "cell_id"}

    @pytest.mark.parametrize(
        ("cell_join", "scores"),
        [
            pytest.param("inner", [0.9], id="inner"),
            pytest.param("left", [0.1, 0.5, 0.9, 0.3, 0.7, 0.2], id="left"),
        ],
        indirect=["cell_join"],
    )
    def test_a_ragged_filter_selects_by_membership_when_it_is_reduced_with_any(
        self, frame, adata_awkward, cell_join, scores
    ):
        """An ``any`` over a ragged table predicate filters the frame to the cells it matches."""
        reduced = agg(where(col("awk:a", table_name="t"), 5), "any")
        plan = select(where=reduced, join=cell_join)
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(adata_awkward)).execute(
                plan
            )
        )
        assert out["score"].tolist() == scores
        assert not {*out.columns} - {*frame.columns, "cell_id"}

    def test_the_plan_is_refused_when_a_ragged_filter_is_not_reduced(
        self, gdf, adata_awkward, cell_join
    ):
        """The binding key the coordinator projects is flat, so a bare ragged filter is refused."""
        plan = select(where=where(col("awk:a", table_name="t"), 5), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(adata_awkward))
        with pytest.raises(CompileError, match="mask of an incompatible shape"):
            coordinator.execute(plan)

    def test_the_plan_is_refused_when_a_predicate_reads_both_relations(
        self, gdf, table, cell_join
    ):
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
        "instance_key",
        [pytest.param("cell_id", id="str"), pytest.param(("regions", "cell_id"), id="tuple")],
    )
    def test_the_plan_runs_when_the_assertion_matches_the_declared_keys(
        self, cell_join, instance_key
    ):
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
    def test_the_plan_is_refused_when_the_assertion_mismatches_the_declared_keys(
        self, slot, instance_key
    ):
        """Every table-side assertion is checked, naming the declared and the asserted keys."""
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
            f"asserts instance key {instance_key!r}, but table 't' declares instance key "
            "'cell_id' and region key 'regions'"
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
    def test_the_plan_is_refused_before_any_compute_when_a_labeled_binding_repeats(
        self, frame, spot_table, cell_join
    ):
        """A finer grain raises under either ``how``, naming what repeats and the remedies."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(spot_table))
        named = re.escape(
            "Table 't' is grained by 'spot_id' (region key 'regions') but bound on 'cell_id'; "
            "with no restriction, 2 binding value(s) repeat (e.g. 'test_cell_1')."
        )
        remedies = re.escape(
            "Bind on the table's grain key, restrict with a 'where' that selects one row per "
            "instance, or aggregate the table to the binding before loading."
        )
        with (
            dask.config.set(scheduler=refuse_compute),
            pytest.raises(QueryCoordinationError, match=f"{named}.*{remedies}"),
        ):
            coordinator.execute(plan)

    def test_the_plan_is_refused_when_only_keys_absent_from_the_frame_repeat(
        self, frame, cell_join
    ):
        """The rule is a property of the relation: no frame-key pushdown narrows it first."""
        cells = ["test_cell_9", "test_cell_9"]
        table = create_anndata(
            AnnDataConfig(count=2, instance_ids=cells, obs_cols={"cluster": ["a", "b"]})
        )
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))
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
    def test_the_message_names_the_restrictions_applied_when_the_declared_grain_repeats(
        self, gdf, repeated_cells, cell_join, sampleid, region, constrained, restriction
    ):
        """The restrictions named are those the engine applied, never a user's own filter."""
        plan = select(column=col("cluster", table_name="t"), where=constrained, join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(repeated_cells))
        expected = re.escape(f"carries repeated 'cell_id' {restriction}; 1 value(s) repeat")
        with pytest.raises(QueryCoordinationError, match=expected):
            coordinator.execute(plan, sampleid=sampleid, region=region)

    def test_ids_reused_across_regions_pass_when_the_relation_is_restricted_to_one(
        self, frame, cell_join
    ):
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

    def test_the_declared_grain_is_reported_violated_when_the_compound_binding_is_the_pair(
        self, gdf, repeated_cells
    ):
        """A binding equal to ``(region_key, instance_key)`` is the declared grain itself."""
        right = col("cell_id", table_name="t")
        pair = join(col("cell_id"), ("region", "cell_id"), right, ("regions", "cell_id"))
        plan = select(column=col("cluster", table_name="t"), join=pair)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(repeated_cells))
        expected = re.escape(
            "declares grain 'cell_id' (region key 'regions') but carries repeated "
            "('regions', 'cell_id')"
        )
        with pytest.raises(QueryCoordinationError, match=expected):
            coordinator.execute(plan)

    def test_distinct_tuples_pass_when_a_compound_binding_repeats_one_component(self, frame):
        """The compound tuple is the binding; a component repeating on its own is no violation."""
        table = create_anndata(
            AnnDataConfig(
                count=3,
                instance_ids=["test_cell_1", "test_cell_1", "test_cell_2"],
                obs_cols={"phenotype": ["CD8", "Tumor", "Tumor"], "cluster": ["a", "b", "c"]},
            )
        )
        keys = ("cell_id", "phenotype")
        compound = join(col("cell_id"), keys, col("cell_id", table_name="t"), keys)
        plan = select(column=col("cluster", table_name="t"), join=compound)
        out = _safe_compute(
            QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table)).execute(plan)
        )
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "c"]

    def test_the_plan_is_refused_when_a_compound_binding_tuple_repeats(self, gdf):
        """A repeated tuple raises, naming the tuple of plain scalars as the example key."""
        table = create_anndata(
            AnnDataConfig(
                count=3,
                instance_ids=["test_cell_1", "test_cell_1", "test_cell_2"],
                obs_cols={"count": [1, 1, 2], "cluster": ["a", "b", "c"]},
            )
        )
        keys = ("cell_id", "count")
        compound = join(col("cell_id"), keys, col("cell_id", table_name="t"), keys)
        plan = select(column=col("cluster", table_name="t"), join=compound)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        expected = re.escape(
            "bound on ('cell_id', 'count'); with no restriction, 1 binding value(s) "
            "repeat (e.g. ('test_cell_1', 1))"
        )
        with pytest.raises(QueryCoordinationError, match=expected):
            coordinator.execute(plan)

    def test_the_relation_passes_when_a_where_leaves_one_row_per_key(
        self, frame, spot_table, cell_join
    ):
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
    def test_null_annotation_keys_are_dropped_before_the_check_when_the_table_carries_them(
        self, frame, cell_join, scores, clusters
    ):
        """Two null keys are not a repeat, and a null key never binds a frame row."""
        table = create_anndata(
            AnnDataConfig(
                count=3,
                instance_ids=["test_cell_1", None, None],
                obs_cols={"cluster": ["a", "b", "c"]},
            )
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
    def test_frame_side_null_keys_are_untouched_when_the_annotation_keys_are_whole(
        self, frame, how, scores, clusters
    ):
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

    def test_the_relation_is_computed_once_and_the_frame_never_when_the_table_engine_is_dask(
        self, ddf, table, cell_join, mocker
    ):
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
        [
            pytest.param((), id="policy-only"),
            pytest.param(("left", "left_on"), id="left-only"),
            pytest.param(("right", "right_on"), id="right-only"),
        ],
    )
    def test_the_plan_is_refused_when_its_join_is_partial(self, gdf, table, given):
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
        [
            pytest.param("t", "t", id="left-pinned"),
            pytest.param(None, None, id="right-unpinned"),
            pytest.param("t", None, id="swapped"),
        ],
    )
    def test_the_plan_is_refused_when_its_join_breaks_the_side_contract(
        self, gdf, table, left_table, right_table
    ):
        """``left`` reads the frame and ``right`` a pinned table; sides are never swapped."""
        left = col("cell_id", table_name=left_table)
        right = col("cell_id", table_name=right_table)
        plan = select(
            column=col("cluster", table_name="t"), join=join(left, "cell_id", right, "cell_id")
        )
        with pytest.raises(QueryCoordinationError, match="breaks the side contract"):
            QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)

    @pytest.mark.parametrize(
        ("column_table", "where_table"),
        [
            pytest.param("u", "t", id="projection"),
            pytest.param("t", "u", id="filter"),
        ],
    )
    def test_the_plan_is_refused_when_a_table_side_column_names_another_table(
        self, gdf, table, cell_join, column_table, where_table
    ):
        """Every table-side column reads the join's table; another table is never assumed."""
        plan = select(
            column=col("cluster", table_name=column_table),
            where=where(col("cluster", table_name=where_table), "a"),
            join=cell_join,
        )
        with pytest.raises(QueryCoordinationError, match="not the join's table 't'"):
            QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)

    def test_the_plan_is_refused_when_it_joins_without_a_table_engine(self, gdf, cell_join):
        """A coordinator built for one relation cannot execute a joined plan."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        with pytest.raises(QueryCoordinationError, match="built without a table engine"):
            QueryCoordinator(SpatialFrameEngine(gdf)).execute(plan)

    def test_the_plan_is_refused_when_the_frame_engine_cannot_merge(self, table, cell_join):
        """Join execution is the frame engine's capability, checked before anything runs."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(AnnDataEngine(table), AnnDataEngine(table))
        with pytest.raises(QueryCoordinationError, match="cannot merge"):
            coordinator.execute(plan)

    def test_the_plan_is_refused_before_any_compute_when_the_frame_lacks_the_binding_key(
        self, frame, table
    ):
        """The frame-side key is checked against the frame's metadata, never its values."""
        left = alias(col("cell_id"), "cell_ref")
        binding = join(left, "cell_ref", col("cell_id", table_name="t"), "cell_id")
        plan = select(column=col("cluster", table_name="t"), join=binding)
        coordinator = QueryCoordinator(SpatialFrameEngine(frame), AnnDataEngine(table))
        with (
            dask.config.set(scheduler=refuse_compute),
            pytest.raises(
                QueryCoordinationError,
                match="'cell_ref' is not a column or index level of the spatial frame",
            ),
        ):
            coordinator.execute(plan)
