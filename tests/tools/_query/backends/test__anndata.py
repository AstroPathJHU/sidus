"""Behavior tests for the AnnData query engine: compiling, restricting, and indexed reads."""

import awkward as ak
import numpy as np
import pytest

from sidus.logging.exceptions import (
    CompileError,
    CompileIncompatibleFilterError,
    QueryFormRefusalError,
)
from sidus.testing import AnnDataConfig, create_anndata, label_values
from sidus.tools._query import agg, and_, col, indexed_by, not_, or_, select, where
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
        """A sample or region filter joins the plan's, past a reduction's own; groups stay."""
        engine = AnnDataEngine(two_samples)
        plan = select(column="score", where=where("score", 1, ">"))
        grouped = select(column=agg("score", "sum"), groupby="group")
        filtered = select(where=where(agg("score", "sum", where(column, value)), 2, ">"))
        assert restrict(engine, plan, value).where == plan.where & where(column, value)
        assert restrict(engine, filtered, value).where == filtered.where & where(column, value)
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

    def test_plan_is_restricted_only_by_a_named_region_key_when_attrs_are_absent(
        self, two_samples
    ):
        """Without spatialdata attrs the plan is left be, unless a column names its key."""
        del two_samples.uns["spatialdata_attrs"]
        engine, plan = AnnDataEngine(two_samples), select(column="score")
        named = select(column=col("score", region_key="regions"))
        assert engine.on_region(plan, "test_shapes") == plan
        assert engine.on_region(named, "test_shapes").where == where("regions", "test_shapes")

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

    def test_grouped_plan_returns_its_projection_when_entries_are_aliased(self, adata):
        """Entries return in projection order under their aliases; ``flag`` still groups."""
        engine, mean = AnnDataEngine(adata), agg("score", "mean")
        columns = [mean.alias("avg"), col("group").alias("cluster")]
        out = engine.select_data(select(column=columns, groupby=["flag", "group"]))
        #
        assert list(out.columns) == ["avg", "cluster"]
        expected = [(2.0, "B"), (4.0, "C"), (2.0, "A")]
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_form_is_refused_when_it_cannot_hold_a_grouped_plan(self, adata):
        """The mask and subset-table forms name the data form as the remedy."""
        engine, plan = AnnDataEngine(adata), select(groupby="group", where={"group": "A"})
        with pytest.raises(QueryFormRefusalError, match="The masks form"):
            engine.select_masks(plan)
        with pytest.raises(QueryFormRefusalError, match="The subset-table form"):
            engine.select_table(plan)


class TestReductionFilter:
    """An ungrouped reduction reads only the entries of its operand its own filter keeps."""

    @pytest.mark.parametrize(
        ("field", "kept", "expected"),
        [
            pytest.param("score", ("group", "A"), 4, id="flat"),
            pytest.param("score", ("group", "Z"), 0, id="flat-none-kept"),
            pytest.param("var2", ("group", "A"), 8, id="pinned-feature"),
            pytest.param(None, ("group", "A"), [3, 0, 21, 0], id="spanning-by-row"),
            pytest.param(None, (None, 4, ">"), [0, 5, 21, 30], id="spanning-by-entry"),
            pytest.param("X_pca", ("group", "A"), [1, 0, 9, 0], id="wide-by-row"),
            pytest.param("X_pca", ("X_pca", 2, ">"), [0, 3, 9, 13], id="wide-by-entry"),
            pytest.param("full:a", ("group", "A"), [1, 0, 15, 0], id="ragged-by-row"),
            pytest.param("full:a", ("full:a", 2, ">"), [0, 3, 15, 0], id="ragged-by-record"),
        ],
    )
    def test_sum_reads_kept_entries_when_filtered(self, wide, field, kept, expected):
        """Each read shape sums the entries its filter keeps; a row keeping none sums 0."""
        out = AnnDataEngine(wide).execute(agg(field, "sum", where(*kept)))
        np.testing.assert_array_equal(out, expected)

    @pytest.mark.parametrize(
        ("operand", "op", "expected"),
        [
            ((col, "awk:a"), "sum", [0, 0, 4, 0]),
            ((where, "awk:a", 4, ">"), "any", [False, False, False, False]),
            ((where, "awk:a", 5, "<"), "all", [False, False, True, False]),
        ],
        ids=["sum", "any", "all"],
    )
    def test_nothing_kept_when_filter_missing(self, adata_awkward, operand, op, expected):
        """A missing filter value keeps nothing and a kept missing value is skipped."""
        build, *args = operand
        reduced = agg(build(*args), op, where("awk:c", 0, ">"))
        np.testing.assert_array_equal(AnnDataEngine(adata_awkward).execute(reduced), expected)

    @pytest.mark.parametrize(
        ("operand", "kept", "error", "match"),
        [
            ((col, "score"), ("full:a", 2, ">"), CompileIncompatibleFilterError, "it reads"),
            ((col, "X_pca"), ("X_umap", 2, ">"), CompileIncompatibleFilterError, "it reads"),
            ((col, "score"), ("gene_id", "ENSG1"), CompileError, "opposite the plan's"),
            ((agg, "score", "mean"), ("group", "A"), CompileIncompatibleFilterError, "scalar"),
        ],
        ids=["shape", "other-store", "opposite-axis", "scalar-operand"],
    )
    def test_compile_refuses_filter_when_unreachable(self, wide, operand, kept, error, match):
        """A filter of another shape or axis, or over a scalar operand, is refused."""
        build, *args = operand
        with pytest.raises(error, match=match):
            AnnDataEngine(wide).compile(agg(build(*args), "sum", where(*kept)))

    def test_filter_is_refused_at_run_when_list_structures_differ(self, wide):
        """A ragged filter over a ragged field of another list structure fails as it runs."""
        reduced = agg("full:a", "sum", where("regular:a", 2, ">"))
        compiled = AnnDataEngine(wide).compile(reduced)
        with pytest.raises(CompileError, match="list structures differ"):
            compiled(wide)

    def test_data_form_applies_filter_when_mask_and_table_ignore_it(self, wide):
        """The filter sees the plan's kept rows; the mask and subset-table forms ignore it."""
        engine, kept = AnnDataEngine(wide), where("full:a", 2, ">")
        plan = select(column=agg("full:a", "sum", kept), where=where("score", 1, ">"))
        np.testing.assert_array_equal(engine.select_data(plan), [3, 15, 0])
        np.testing.assert_array_equal(engine.select_masks(plan), [False, True, True, True])
        table = engine.select_table(plan)
        assert list(table.obs_names) == ["obs2", "obs3", "obs4"]
        assert ak.to_list(ak.num(table.obsm["full"])) == [2, 3, 0]
        assert engine.select_masks(select(column=agg("full:a", "sum", kept))) is None


class TestIndexedRead:
    """A ragged field read through stored chain indices, in index order."""

    @pytest.mark.parametrize(
        ("field", "arms", "slots", "expected"),
        [
            ("umi_count", "VJ", None, [[1, None], [None, None], [6, None], [None] * 2]),
            ("umi_count", "VJ", 0, [1, None, 6, None]),
            ("umi_count", "VJ", slice(0, 1), [[1], [None], [6], [None]]),
            ("umi_count", "VJ", (1, 0), [[None, 1], [None, None], [None, 6], [None] * 2]),
            ("umi_count", "VJ VDJ", 2, [2, 3, 5, None]),
            ("umi_count", "VJ VDJ", slice(0, 4, 2), [[1, 2], [None, 3], [6, 5], [None] * 2]),
            ("umi_count", "VJ VDJ", (2, 0), [[2, 1], [3, None], [5, 6], [None] * 2]),
            ("umi_count", "VJ", 5, [None] * 4),
            ("umi_count", "VJ VDJ", (4,), [[None]] * 4),
            (
                "locus",
                "VJ VDJ",
                None,
                [
                    ["TRA", None, "TRB", None],
                    [None, None, "TRB", None],
                    ["IGK", None, "IGH", None],
                    [None] * 4,
                ],
            ),
        ],
        ids=[
            "one-arm-every-slot",
            "one-arm-int",
            "one-arm-slice",
            "one-arm-sequence",
            "two-arms-int",
            "two-arms-slice",
            "two-arms-sequence",
            "int-past-end",
            "sequence-past-end",
            "strings-two-arms",
        ],
    )
    def test_values_read_by_slot_when_indexed(self, chain_table, field, arms, slots, expected):
        """Arms join arm then slot; an int reads one value per row; missing slots stay None."""
        fields = tuple(f"chain_indices:{arm}" for arm in arms.split())
        read = col(f"airr:{field}", indexed_by=fields, slots=slots)
        assert AnnDataEngine(chain_table).select_data(select(column=read)).tolist() == expected

    def test_positions_read_and_mark_as_stored_when_reordered(self, chain_table):
        """Positions read in stored order, twice when repeated, from the end when negative."""
        chain_table.obsm["ix"] = ak.zip({"i": [[1, 0], [1, 1], [-1], []]}, depth_limit=1)
        engine = AnnDataEngine(chain_table)
        read = engine.select_data(select(column=col("airr:umi_count", indexed_by="ix:i")))
        mark = engine.select_masks(select(where=indexed_by("airr:umi_count", "ix:i")))
        assert read.tolist() == [[2, 1], [4, 4], [6], []]
        assert mark.tolist() == [[True, True], [False, True], [False, True], []]

    def test_read_and_mark_raise_index_error_when_stored_position_past_end(self, chain_table):
        """A stored position past its row's records raises awkward's error, read or marked."""
        chain_table.obsm["ix"] = ak.zip({"i": [[2], [0], [0], []]}, depth_limit=1)
        engine = AnnDataEngine(chain_table)
        read = select(column=col("airr:umi_count", indexed_by="ix:i"))
        mark = select(where=indexed_by("airr:umi_count", "ix:i"))
        with pytest.raises(IndexError, match="index out of range"):
            engine.select_data(read)
        with pytest.raises(IndexError, match="index out of range"):
            engine.select_masks(mark)

    def test_reduction_groups_when_key_or_operand_is_indexed(self, chain_table):
        """An indexed read reduces to one value per row, groups by a flat key or is the key."""
        both = ("chain_indices:VJ", "chain_indices:VDJ")
        engine, umi = AnnDataEngine(chain_table), col("airr:umi_count", indexed_by=both)
        out = engine.select_data(select(column=agg(umi, "sum")))
        np.testing.assert_array_equal(out, [3, 3, 11, 0])
        out = engine.select_data(select(column=["grp", agg(umi, "sum")], groupby="grp"))
        assert list(out.itertuples(index=False, name=None)) == [("a", 6), ("b", 11)]
        key = col("airr:locus", indexed_by=both)
        out = engine.select_data(select(column=[key, agg(umi, "sum")], groupby=key))
        expected = [("IGH", 5), ("IGK", 6), ("TRA", 1), ("TRB", 5)]
        assert list(out.itertuples(index=False, name=None)) == expected
        arms = "chain_indices:VJ,chain_indices:VDJ"
        assert list(out.columns) == [f"airr:locus[{arms}]", f"airr:umi_count[{arms}]"]
        first = col("airr:umi_count", indexed_by="chain_indices:VJ", slots=0)
        key = col("airr:locus", indexed_by="chain_indices:VJ", slots=0)
        out = engine.select_data(select(column=[key, agg(first, "sum")], groupby=key))
        assert list(out.itertuples(index=False, name=None)) == [("IGK", 6), ("TRA", 1)]
        labels = ["airr:locus[chain_indices:VJ]", "airr:umi_count[chain_indices:VJ]"]
        assert list(out.columns) == labels

    def test_string_extremes_skip_missing_when_indexed_by_int_slot(self, chain_table):
        """Slot 0 of ``VJ`` reads ``TRA``, missing, ``IGK``, missing; extremes skip the missing."""
        first = col("airr:locus", indexed_by="chain_indices:VJ", slots=0)
        engine = AnnDataEngine(chain_table)
        out = [engine.select_data(select(column=agg(first, op))) for op in ("min", "max")]
        assert out == ["IGK", "TRA"]

    def test_trailing_nul_key_stays_distinct_when_indexed_by_int_slot(self):
        """``e`` and ``e\\x00`` read through ``slots=0`` group apart, each keeping its NULs."""
        airr = ak.zip({"locus": [["e"], ["e\x00"], ["e"]], "umi": [[1], [2], [4]]})
        arms = ak.zip({"VJ": ak.values_astype(ak.Array([[0]] * 3), np.int64)}, depth_limit=1)
        table = create_anndata(AnnDataConfig(count=3, obsm={"airr": airr, "ci": arms}))
        key = col("airr:locus", indexed_by="ci:VJ", slots=0)
        umi = col("airr:umi", indexed_by="ci:VJ", slots=0)
        plan = select(column=[key, agg(umi, "sum")], groupby=key)
        out = AnnDataEngine(table).select_data(plan)
        assert list(out.itertuples(index=False, name=None)) == [("e", 5), ("e\x00", 2)]

    def test_rows_cut_and_columns_project_when_indexed_read_is_flat(self, chain_table):
        """A flat filter cuts an indexed read's rows; an int-slot read projects with others.

        The ``VJ`` and ``VDJ`` reads of one field project side by side, each under its label.
        """
        engine = AnnDataEngine(chain_table)
        umi, vj = col("airr:umi_count", indexed_by="chain_indices:VJ"), "chain_indices:VJ"
        vdj = "chain_indices:VDJ"
        out = engine.select_data(select(column=umi, where=where("grp", "b")))
        assert out.tolist() == [[6, None], [None, None]]
        first = where(col("airr:locus", indexed_by=vj, slots=0), "TRA")
        plan = select(column=col("airr:umi_count", indexed_by=vj, slots=0), where=first)
        assert engine.select_data(plan).tolist() == [1]
        second = col("airr:locus", indexed_by=(vj, vdj), slots=2)
        out = engine.select_data(select(column=[second, col("grp")]))
        assert label_values(out[f"airr:locus[{vj},{vdj}]"]) == ["TRB", "TRB", "IGH", None]
        assert out["grp"].tolist() == ["a", "a", "b", "b"]
        arms = [col("airr:umi_count", indexed_by=arm, slots=0) for arm in (vj, vdj)]
        out = engine.select_data(select(column=arms))
        assert label_values(out[f"airr:umi_count[{vj}]"]) == [1, None, 6, None]
        assert label_values(out[f"airr:umi_count[{vdj}]"]) == [2, 3, 5, None]

    def test_filter_shapes_each_form_when_indexed_read_is_ragged(self, chain_table):
        """Data selects within the read, the mask has the index's structure, a cut refuses."""
        both = ("chain_indices:VJ", "chain_indices:VDJ")
        engine = AnnDataEngine(chain_table)
        trb = where(col("airr:locus", indexed_by=both), "TRB")
        plan = select(column=col("airr:umi_count", indexed_by=both), where=trb)
        assert engine.select_data(plan).tolist() == [[2], [3], [], []]
        expected = [[False, None, True, None], [None, None, True, None]]
        assert engine.select_masks(plan).tolist() == [
            *expected,
            [False, None, False, None],
            [None] * 4,
        ]
        with pytest.raises(QueryFormRefusalError, match="IndexedBy"):
            engine.select_table(plan)

    @pytest.mark.parametrize(
        ("addressing", "index"),
        [
            pytest.param({"field": "airr:umi_count"}, "grp", id="flat-index"),
            pytest.param({"field": "airr:umi_count"}, "chain_indices", id="wide-index"),
            pytest.param({"field": "grp"}, "chain_indices:VJ", id="flat-operand"),
            pytest.param({"layer_name": "normalized"}, "chain_indices:VJ", id="layer-operand"),
            pytest.param({"field": "chain_indices"}, "chain_indices:VJ", id="wide-operand"),
        ],
    )
    def test_read_or_mark_is_refused_when_not_ragged(self, chain_table, addressing, index):
        """Only a ragged field is read or marked through ragged index fields."""
        engine = AnnDataEngine(chain_table)
        for plan in (
            col(indexed_by=index, **addressing),
            indexed_by(col(**addressing), index),
        ):
            with pytest.raises(CompileError, match="an indexed read takes a ragged field"):
                engine.compile(plan)

    def test_pairing_is_refused_when_index_order_meets_store_order(self, chain_table):
        """A read in index order never pairs with a store-order one, naming each unpaired."""
        chain_table.obsm["ix"] = ak.zip({"i": [[1, 0], [0, 1], [1, 0], []]}, depth_limit=1)
        umi, tra = col("airr:umi_count", indexed_by="ix:i"), where("airr:locus", "TRA")
        locus, trb = col("airr:locus", indexed_by="ix:i"), where("airr:locus", "TRB")
        both = select(column=[umi, locus.alias("chain")], where=tra)
        cases = (
            (agg(umi, "sum", tra), ["airr:umi_count"]),
            (select(column=umi, where=tra), ["airr:umi_count"]),
            (select(column=agg(umi, "sum"), groupby="airr:locus"), ["airr:umi_count"]),
            (and_(where(locus, "TRA"), trb), ["airr:locus"]),
            (where(umi, col("airr:umi_count"), ">"), ["airr:umi_count"]),
            (both, ["airr:umi_count", "chain"]),
        )
        for plan, unpaired in cases:
            with pytest.raises(CompileError, match="list structures differ") as err:
                AnnDataEngine(chain_table).compile(plan)
            assert all(name in str(err.value) for name in unpaired)


class TestIndexedBy:
    """A mask true at the records of a ragged store that the chain indices name."""

    @pytest.mark.parametrize(
        ("arms", "slots", "expected"),
        [
            (("VJ",), None, [[True, False], [False, False], [False, True], []]),
            (("VJ", "VDJ"), None, [[True, True], [True, False], [True, True], []]),
            (("VJ", "VDJ"), 2, [[False, True], [True, False], [True, False], []]),
            (("VJ", "VDJ"), slice(0, 4, 2), [[True, True], [True, False], [True, True], []]),
            (("VJ", "VDJ"), (2, 5), [[False, True], [True, False], [True, False], []]),
            (("VJ",), 5, [[False, False], [False, False], [False, False], []]),
        ],
        ids=["one-arm", "two-arms", "int", "slice", "sequence-past-end", "int-past-end"],
    )
    def test_mask_marks_records_when_indexed(self, chain_table, arms, slots, expected):
        """The mask form returns the mark in the store's list structure."""
        mark = indexed_by("airr:umi_count", tuple(f"chain_indices:{a}" for a in arms), slots)
        assert AnnDataEngine(chain_table).select_masks(select(where=mark)).tolist() == expected

    def test_plan_filter_selects_or_refuses_when_beside_store_or_flat_key(self, chain_table):
        """It selects records, cuts before grouping and the table; a flat key refuses it."""
        engine = AnnDataEngine(chain_table)
        vj = indexed_by("airr:umi_count", "chain_indices:VJ")
        out = engine.select_data(select(column="airr:locus", where=vj))
        assert out.tolist() == [["TRA"], [], ["IGK"], []]
        reduced = agg("airr:umi_count", "sum")
        plan = select(column=["airr:locus", reduced], groupby="airr:locus", where=vj)
        out = engine.select_data(plan)
        assert list(out.itertuples(index=False, name=None)) == [("IGK", 6), ("TRA", 1)]
        stored = chain_table.obsm["chain_indices"].tolist()
        table = engine.select_table(select(where=vj))
        assert table.obsm["airr"]["umi_count"].tolist() == [[1], [], [6], []]
        assert table.obsm["chain_indices"].tolist() == stored
        plan = select(column=agg("airr:umi_count", "sum"), groupby="grp", where=vj)
        with pytest.raises(CompileIncompatibleFilterError, match="incompatible shape"):
            engine.select_data(plan)

    def test_reduction_reads_marked_records_when_filtered_by_mark(self, chain_table):
        """Ungrouped, beside a flat key, and nested, a reduction reads only marked records."""
        engine = AnnDataEngine(chain_table)
        vj = indexed_by("airr:umi_count", "chain_indices:VJ")
        out = engine.select_data(select(column=agg("airr:umi_count", "sum", vj)))
        np.testing.assert_array_equal(out, [1, 0, 6, 0])
        reduced = agg("airr:umi_count", "sum", vj)
        out = engine.select_data(select(column=["grp", reduced], groupby="grp"))
        assert list(out.itertuples(index=False, name=None)) == [("a", 1), ("b", 6)]
        out = engine.select_data(select(column=["grp", agg(reduced, "sum")], groupby="grp"))
        assert list(out.itertuples(index=False, name=None)) == [("a", 1), ("b", 6)]

    def test_mark_combines_when_joined_with_other_predicates(self, chain_table):
        """``and_``, ``or_``, and ``not_`` combine the mark with ragged and flat predicates."""
        engine = AnnDataEngine(chain_table)
        vj = indexed_by("airr:umi_count", "chain_indices:VJ")
        trb, grp = where("airr:locus", "TRB"), where("grp", "a")
        plans = [and_(vj, grp), or_(vj, trb), not_(vj)]
        expected = [
            [[True, False], [False, False], [False, False], []],
            [[True, True], [True, False], [False, True], []],
            [[False, True], [True, True], [True, False], []],
        ]
        assert [engine.select_masks(select(where=p)).tolist() for p in plans] == expected
