"""Behavior tests for the query coordinator: how a resolved plan becomes an annotated frame."""

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest

from sidus.logging.exceptions import CompileError, CompileLookUpError, JoinQueryGrainError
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
    select,
    where,
)
from sidus.tools._query._coordinator import QueryCoordinator
from sidus.tools._query.backends._anndata import AnnDataEngine
from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine


class _DaskTableEngine(AnnDataEngine):
    """A table engine returning its relation as a two-partition dask frame."""

    def select_data(self, expr):
        """The relation as a dask frame, which the coordinator must materialize itself."""
        return dd.from_pandas(super().select_data(expr), npartitions=2)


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
        plan = select(column=["cluster", agg("count", "sum")], where=cd8, groupby="cluster")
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

    @pytest.mark.parametrize("cell_join", ["left"], ids=["left"], indirect=True)
    def test_indexed_read_attaches_one_value_when_joined(self, gdf, chain_table, cell_join):
        """A ``slots=0`` table-side read crosses as one column, an unmatched cell missing."""
        read = col("airr:locus", table_name="t", indexed_by="chain_indices:VJ", slots=0)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(chain_table))
        out = coordinator.execute(select(column=read, join=cell_join))
        label = "airr:locus[chain_indices:VJ]"
        assert list(out.columns) == [*gdf.columns, label]
        assert label_values(out[label]) == ["TRA", None, "IGK", None, None, None]

    def test_filtered_reduction_crosses_whole_when_joined(self, gdf, chain_table, cell_join):
        """A ragged sum under a ragged filter is one value per cell; a flat one, one scalar."""
        tra = where(col("airr:locus", table_name="t"), "TRA")
        group = col("grp", table_name="t")
        per_cell = agg(col("airr:umi_count", table_name="t"), "sum", where=tra)
        in_a = agg(group, "count", where=where(group, "a")).alias("in_a")
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(chain_table))
        out = coordinator.execute(select(column=[per_cell, in_a], join=cell_join))
        assert out["airr:umi_count"].tolist() == [1, 4, 0, 0]
        assert out["in_a"].tolist() == [2, 2, 2, 2]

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

    @pytest.mark.parametrize(
        ("columns", "labels", "expected"),
        [
            pytest.param(
                [agg("count", "sum"), alias(col("cluster", table_name="t"), "kind")],
                ["count", "kind"],
                [(1, "a"), (2, "b"), (3, "c")],
                id="key-projected",
            ),
            pytest.param(agg("count", "sum"), ["count"], [(1,), (2,), (3,)], id="key-omitted"),
        ],
    )
    def test_projection_returns_when_table_key_groups(
        self, gdf, table, cell_join, columns, labels, expected
    ):
        """Cells 1-3 group by the table's cluster; only the projection comes back, in order."""
        cluster = col("cluster", table_name="t")
        plan = select(column=columns, groupby=cluster, join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == labels
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_indexed_table_key_is_named_by_its_index_when_grouped(
        self, gdf, chain_table, cell_join
    ):
        """Cells 1 and 3 group by their first ``VJ`` locus, under the read's label."""
        key = col("airr:locus", table_name="t", indexed_by="chain_indices:VJ", slots=0)
        plan = select(column=[key, agg("count", "sum")], groupby=key, join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(chain_table))
        out = coordinator.execute(plan)
        assert list(out.columns) == ["airr:locus[chain_indices:VJ]", "count"]
        assert list(out.itertuples(index=False, name=None)) == [("IGK", 3), ("TRA", 1)]

    @pytest.mark.parametrize(
        ("field", "groups", "match"),
        [
            ("f", None, "a grouping key is a column"),
            ("cluster", [["zz"]], "outside a categorical key"),
        ],
        ids=["float", "foreign"],
    )
    def test_table_key_is_named_when_refused(self, gdf, cell_join, field, groups, match):
        """A float table key, or a value outside its categories, names the table's field."""
        cells = ["test_cell_1", "test_cell_2", "test_cell_3"]
        obs_cols = {"f": [0.5, 1.5, 2.5], "cluster": ["a", "b", "c"]}
        table = create_anndata(AnnDataConfig(count=3, instance_ids=cells, obs_cols=obs_cols))
        key = col(field, table_name="t")
        grouping = groupby(key, groups=groups)
        plan = select(column=[key, agg("count", "sum")], groupby=grouping, join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        with pytest.raises(CompileError, match=match) as raised:
            coordinator.execute(plan)
        assert f"'{field}'" in str(raised.value)

    def test_table_read_is_named_when_refused(self, gdf, cell_join, chain_table):
        """A ragged key or operand, a whole matrix, or a string ``min`` names the plan's label."""
        chain_table.obs["name"] = ["p", "q", "r", "s"]
        locus, umi = col("airr:locus", table_name="t"), col("airr:umi_count", table_name="t")
        matrix, name = col(table_key="layers", table_name="t"), col("name", table_name="t")
        vj = col("airr:locus", table_name="t", indexed_by="chain_indices:VJ")
        cases = (
            ([locus, agg("count", "sum")], r"cannot be merged with.*'airr:locus'"),
            ([vj, agg("count", "sum")], r"merged with.*'airr:locus\[chain_indices:VJ\]'"),
            (["phenotype", agg(umi, "sum")], r"cannot be merged with.*'airr:umi_count'"),
            (["phenotype", agg(umi.alias("umi"), "sum")], r"cannot be merged with.*'umi'"),
            (["phenotype", agg(matrix, "sum")], r"cannot be merged with.*'X'"),
            (["phenotype", agg(name, "min")], r"'name'.*not numeric"),
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(chain_table))
        for columns, match in cases:
            plan = select(column=columns, groupby=columns[0], join=cell_join)
            with pytest.raises(CompileError, match=match):
                coordinator.execute(plan)

    @pytest.mark.parametrize("cell_join", ["left"], ids=["left"], indirect=True)
    @pytest.mark.parametrize(
        ("big", "stored", "nullable"),
        [
            pytest.param(2**53 + 1, np.int64, "Int64", id="int64"),
            pytest.param(2**63, np.uint64, "UInt64", id="uint64"),
        ],
    )
    def test_int_key_stays_exact_when_left_misses(self, gdf, cell_join, big, stored, nullable):
        """Cells 4-6 drop; ``big`` has no float64, nor ``2**63`` an int64, so neither cast."""
        cells = ["test_cell_1", "test_cell_2", "test_cell_3"]
        grade = np.array([1, big, big], dtype=stored)
        config = AnnDataConfig(count=3, instance_ids=cells, obs_cols={"grade": grade})
        graded = create_anndata(config)
        key = col("grade", table_name="t")
        plan = select(column=[key, agg("count", "sum")], groupby=key, join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(graded)).execute(plan)
        assert out["grade"].dtype == nullable
        assert list(out.itertuples(index=False, name=None)) == [(1, 1), (big, 5)]

    @pytest.mark.parametrize(
        ("cell_join", "kept"),
        [pytest.param("inner", 3, id="inner"), pytest.param("left", 6, id="left")],
        indirect=["cell_join"],
    )
    def test_binding_key_groups_matched_cells(self, gdf, table, cell_join, kept):
        """The table's key groups the cells it holds, in its dtype; the frame's, every kept cell."""
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        counts = [(f"test_cell_{n}", n) for n in range(1, 7)]
        table_key, total = col("cell_id", table_name="t"), agg("count", "sum")
        plan = select(column=[table_key, total], groupby=table_key, join=cell_join)
        out = coordinator.execute(plan)
        assert out["cell_id"].dtype == table.obs["cell_id"].dtype
        assert list(out.itertuples(index=False, name=None)) == counts[:3]
        plan = select(column=["cell_id", total], groupby="cell_id", join=cell_join)
        out = coordinator.execute(plan)
        assert list(out.itertuples(index=False, name=None)) == counts[:kept]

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

    @pytest.mark.parametrize("cell_join", ["left"], ids=["left"], indirect=True)
    def test_nested_filtered_sum_crosses_when_grouped(self, gdf, chain_table, cell_join):
        """Each cell's filtered total crosses, then sums by phenotype, beside other filters.

        A ``TRA`` total leaves cells 5 and 6 adding nothing; a plan keeping cells 2-3 and a
        filter keeping cells 1-2 sum only cell 2's total of 4.
        """
        umi, group = col("airr:umi_count", table_name="t"), col("grp", table_name="t")
        tra_igh = where(col("airr:locus", table_name="t"), ["TRA", "IGH"])
        per_cell = agg(umi, "sum", where=tra_igh)
        reduction = agg(per_cell, "sum", where=where(group, "a"))
        plan_filter = agg(where(umi, 3, ">="), "any")
        columns = ["phenotype", reduction]
        plan = select(column=columns, where=plan_filter, groupby="phenotype", join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(chain_table))
        out = coordinator.execute(plan)
        expected = [("CD8", 0), ("Treg", 0), ("Tumor", 4)]
        assert list(out.itertuples(index=False, name=None)) == expected
        tra = where(col("airr:locus", table_name="t"), "TRA")
        nested = ["phenotype", agg(agg(umi, "sum", where=tra), "sum")]
        out = coordinator.execute(select(column=nested, groupby="phenotype", join=cell_join))
        expected = [("CD8", 1), ("Treg", 0), ("Tumor", 4)]
        assert list(out.itertuples(index=False, name=None)) == expected

    @pytest.mark.parametrize("cell_join", ["left"], ids=["left"], indirect=True)
    def test_flat_operand_crosses_when_grouped_and_filtered(self, gdf, cell_join):
        """An int sum stays exact above ``2**53``; a ``uint64`` one is the nearest ``float64``.

        Grade ``a`` keeps ``u`` 2 and ``2**63`` of cells 1 and 3, both ``CD8``.
        """
        cells = ["test_cell_1", "test_cell_2", "test_cell_3"]
        obs_cols = {
            "grp": ["a", "b", "a"],
            "n": [2, 5, 2**53 + 1],
            "u": np.array([2, 5, 2**63], dtype=np.uint64),
        }
        graded = create_anndata(AnnDataConfig(count=3, instance_ids=cells, obs_cols=obs_cols))
        n, in_a = col("n", table_name="t"), where(col("grp", table_name="t"), "a")
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(graded))
        reductions = [agg(n, "sum", where=in_a), agg(n, "count", where=in_a).alias("kept")]
        plan = select(column=["phenotype", *reductions], groupby="phenotype", join=cell_join)
        expected = [("CD8", 2**53 + 3, 2), ("Treg", 0, 0), ("Tumor", 0, 0)]
        assert list(coordinator.execute(plan).itertuples(index=False, name=None)) == expected
        total = agg(col("u", table_name="t"), "sum", where=in_a)
        plan = select(column=["phenotype", total], groupby="phenotype", join=cell_join)
        out = coordinator.execute(plan)
        expected = [("CD8", 9223372036854775808.0), ("Treg", 0.0), ("Tumor", 0.0)]
        assert list(out.itertuples(index=False, name=None)) == expected
        assert out["u"].dtype == np.float64

    @pytest.mark.parametrize(
        ("on", "key", "expected"),
        [
            ("t", "grp", [("a", 0), ("b", 8)]),
            (None, "phenotype", [("CD8", 0), ("Treg", 8), ("Tumor", 0)]),
        ],
        ids=["table-key", "frame-key"],
    )
    def test_scalar_sees_plan_filter_when_grouped(self, gdf, cell_join, on, key, expected):
        """``n > 10`` keeps cells 2-4, so ``mean(n)`` is 30; only cell 4 (``v`` 8) is kept."""
        obs_cols = {"n": [10, 20, 30, 40], "v": [1, 2, 4, 8], "grp": ["a", "a", "b", "b"]}
        cells = ["test_cell_1", "test_cell_2", "test_cell_3", "test_cell_4"]
        table = create_anndata(AnnDataConfig(count=4, instance_ids=cells, obs_cols=obs_cols))
        n, by = col("n", table_name="t"), col(key, table_name=on)
        reduction = agg(col("v", table_name="t"), "sum", where=where(n, agg(n, "mean"), ">"))
        plan = select(
            column=[by, reduction], where=where(n, 10, ">"), groupby=by, join=cell_join
        )
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_filter_hides_by_tuple_when_binding_is_compound(self, gdf):
        """The ``(cell 1, CD8)`` row is rejected; ``(cell 1, Tumor)`` binds no frame row."""
        cells = ["test_cell_1", "test_cell_1", "test_cell_2"]
        obs_cols = {"phenotype": ["CD8", "Tumor", "Tumor"], "n": [1, 2, 4]}
        table = create_anndata(AnnDataConfig(count=3, instance_ids=cells, obs_cols=obs_cols))
        n, pair = col("n", table_name="t"), ("cell_id", "phenotype")
        binding = join(col("cell_id"), pair, col("cell_id", table_name="t"), pair)
        reduction = agg(n, "sum", where=where(n, 1, ">"))
        plan = select(column=["phenotype", reduction], groupby="phenotype", join=binding)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert list(out.itertuples(index=False, name=None)) == [("CD8", 0), ("Tumor", 4)]

    def test_frame_side_reduction_stays_whole_when_filtered(self, gdf, table, cell_join):
        """Of cells 1-3, only cell 3 scores above 0.5, so only cluster ``c`` sums its count."""
        frame_side = agg("count", "sum", where=where(col("score"), 0.5, ">"))
        cluster = col("cluster", table_name="t")
        plan = select(column=[cluster, frame_side], groupby=cluster, join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert list(out.itertuples(index=False, name=None)) == [("a", 0), ("b", 0), ("c", 3)]

    @pytest.mark.parametrize(
        ("keys", "labels", "expected"),
        [
            pytest.param(
                [alias(col("cluster", table_name="t"), "kind")],
                ["kind", "n"],
                [("a", 0), ("b", 2), ("c", 0)],
                id="aliased",
            ),
            pytest.param(
                [col("cluster", table_name="t")],
                ["cluster", "n"],
                [("a", 0), ("b", 2), ("c", 0)],
                id="plain",
            ),
            pytest.param([], ["n"], [(0,), (2,), (0,)], id="omitted"),
        ],
    )
    def test_frame_filter_reads_the_frame_when_a_table_key_shares_its_name(
        self, gdf, table, cell_join, keys, labels, expected
    ):
        """Cell 2 is the frame's only ``a``; its count of 2 sums under the table's ``b``."""
        cluster = col("cluster", table_name="t")
        in_a = agg("count", "sum", where=where(col("cluster"), "a")).alias("n")
        plan = select(column=[*keys, in_a], groupby=cluster, join=cell_join)
        out = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table)).execute(plan)
        assert list(out.columns) == labels
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_labels_return_when_they_name_a_table_read_and_grouped(
        self, gdf, table, cell_join
    ):
        """A key labeled like the binding, or a reduction like the key or binding, returns."""
        cluster = col("cluster", table_name="t")
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        aliased_key = [alias(cluster, "cell_id"), agg("count", "sum")]
        out = coordinator.execute(select(column=aliased_key, groupby=cluster, join=cell_join))
        assert list(out.columns) == ["cell_id", "count"]
        assert list(out.itertuples(index=False, name=None)) == [("a", 1), ("b", 2), ("c", 3)]
        columns = [
            alias(cluster, "kind"),
            agg(col("phenotype", table_name="t"), "nunique").alias("cluster"),
            agg(col("cell_id", table_name="t"), "count"),
        ]
        out = coordinator.execute(select(column=columns, groupby=cluster, join=cell_join))
        assert list(out.columns) == ["kind", "cluster", "cell_id"]
        expected = [("a", 1, 1), ("b", 1, 1), ("c", 1, 1)]
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_spot_filter_counts_once_when_grouped(self, gdf, spot_table, cell_join):
        """Cell 1 matches two ``b`` spots and still counts once, under no grain check."""
        plan = select(
            column=["phenotype", agg("count", "sum")],
            where=where(col("cluster", table_name="t"), "b"),
            groupby="phenotype",
            join=cell_join,
        )
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(spot_table))
        out = coordinator.execute(plan)
        assert list(out.itertuples(index=False, name=None)) == [("CD8", 1), ("Tumor", 2)]

    def test_each_side_filters_its_relation_when_grouped(self, gdf, table, cell_join):
        """The frame's mean score is 0.45 over all six cells, keeping cells 2, 3, and 5."""
        phenotype = col("phenotype", table_name="t")
        plan = select(
            column=[phenotype, agg("count", "sum")],
            where=and_(
                where(col("score"), agg("score", "mean"), ">"),
                where(col("cluster", table_name="t"), ["b", "c"]),
            ),
            groupby=phenotype,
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


class TestGrainRule:
    """A labeled annotation relation is unique on its binding, checked before the merge."""

    def test_finer_grain_is_refused_when_labeled(self, ddf, spot_table, cell_join):
        """A finer grain raises before any compute, naming what repeats."""
        plan = select(column=col("cluster", table_name="t"), join=cell_join)
        coordinator = QueryCoordinator(SpatialFrameEngine(ddf), AnnDataEngine(spot_table))
        with (
            dask.config.set(scheduler=refuse_compute),
            pytest.raises(JoinQueryGrainError, match="with no filtering applied"),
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
        with pytest.raises(JoinQueryGrainError, match="repeat"):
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
        with pytest.raises(JoinQueryGrainError, match=match):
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
        with pytest.raises(JoinQueryGrainError, match="repeat"):
            coordinator.execute(plan)
        out = coordinator.execute(plan, region="test_shapes")
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "b"]

    def test_column_region_key_restricts_the_relation_when_it_names_another_column(
        self, gdf, cell_join
    ):
        """A table column's ``region_key`` restricts the table in place of its declared one."""
        cells = ["test_cell_1", "test_cell_2"] * 2
        table = create_anndata(
            AnnDataConfig(count=4, instance_ids=cells, obs_cols={"cluster": list("abxy")})
        )
        table.obs["zone"] = pd.Categorical(["test_shapes"] * 2 + ["other_shapes"] * 2)
        coordinator = QueryCoordinator(SpatialFrameEngine(gdf), AnnDataEngine(table))
        zoned = select(
            column=col("cluster", table_name="t", region_key="zone"), join=cell_join
        )
        with pytest.raises(JoinQueryGrainError, match="repeat"):
            coordinator.execute(zoned)
        out = coordinator.execute(zoned, region="test_shapes")
        assert key_values(out, "cell_id") == ["test_cell_1", "test_cell_2"]
        assert label_values(out["cluster"]) == ["a", "b"]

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
        with pytest.raises(JoinQueryGrainError, match="repeat"):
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
