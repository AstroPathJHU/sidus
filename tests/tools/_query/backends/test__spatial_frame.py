"""Behavior tests for the spatial frame query backend: what compiles, computes, and merges."""

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from dask.dataframe.dask_expr._shuffle import Shuffle

from sidus.logging.exceptions import (
    CompileError,
    MergeKeyTypeError,
    QueryFormRefusalError,
    SidusValueError,
)
from sidus.testing import SpatialFrameTestData, computed_values, label_values, refuse_compute
from sidus.tools._query import (
    agg,
    alias,
    and_,
    col,
    groupby,
    not_,
    or_,
    select,
    where,
)
from sidus.tools._query._expr import GroupBy
from sidus.tools._query._types import JoinType
from sidus.tools._query.backends._spatial_frame import SpatialFrameEngine


class TestColumnSelection:
    """Columns resolve to the frame's columns or its index, or fail naming why not."""

    def test_column_reads_values_when_named_or_aliased(self, frame):
        """A plain, ``obs``-keyed, or aliased field reads the column; the alias names it."""
        engine = SpatialFrameEngine(frame)
        expected = [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]
        aliased = alias(col("score"), "s")
        assert computed_values(engine.execute(col("score"))) == expected
        assert computed_values(engine.execute(col("score", table_key="obs"))) == expected
        assert computed_values(engine.execute(aliased)) == expected
        out = engine.execute(select(column=aliased))
        assert out.name == "s"
        assert computed_values(out) == expected

    def test_index_is_read_when_field_names_it_and_no_column_does(self, gdf):
        """A field naming the index reads it as a named series; a same-named column wins."""
        out = SpatialFrameEngine(gdf).execute(col("cell_id"))
        assert out.name == "cell_id"
        assert out.tolist() == SpatialFrameTestData.CELL_IDS
        gdf["cell_id"] = ["c1", "c2", "c3", "c4", "c5", "c6"]
        out = SpatialFrameEngine(gdf).execute(col("cell_id"))
        assert out.tolist() == ["c1", "c2", "c3", "c4", "c5", "c6"]

    @pytest.mark.parametrize(
        ("field", "facet", "match"),
        [
            pytest.param("score", {"layer_name": "raw"}, "layer_name", id="layer-name"),
            pytest.param("score", {"id_column": "gene"}, "id_column", id="id-column"),
            pytest.param("score", {"table_key": "obsm"}, "table_key", id="table-key"),
            pytest.param("score", {"indexed_by": "ci:VJ"}, "indexed_by", id="indexed-by"),
            pytest.param("score", {"indexed_by": "ci:VJ", "slots": 0}, "slots", id="slots"),
            pytest.param("missing", {}, "could not be found", id="unknown-field"),
        ],
    )
    def test_column_is_refused_when_frame_cannot_resolve_it(self, gdf, field, facet, match):
        """An AnnData-only facet or an unknown field raises."""
        with pytest.raises(CompileError, match=match):
            SpatialFrameEngine(gdf).compile(col(field, **facet))


class TestWhereEvaluation:
    """Comparisons over a frame column produce a row mask."""

    @pytest.mark.parametrize(
        ("field", "value", "operator", "out"),
        [
            ("score", 0.5, "gt", [False, False, True, False, True, False]),
            ("score", 0.5, "ge", [False, True, True, False, True, False]),
            ("score", 0.5, "le", [True, True, False, True, False, True]),
            ("phenotype", ["CD8", "Treg"], "isin", [True, False, True, True, False, True]),
            ("score", (0.3, 0.7), "between", [False, True, False, True, True, False]),
            ("count", 1, "bitwise_and", [True, False, True, False, True, False]),
            ("count", 0, "bitwise_or", [True, True, True, True, True, True]),
        ],
        ids=["gt", "ge", "le", "in", "between", "and", "or"],
    )
    def test_operator_yields_its_mask_when_evaluated(self, frame, field, value, operator, out):
        """Each operator produces the mask its name promises."""
        mask = SpatialFrameEngine(frame).execute(where(field, value, operator))
        assert computed_values(mask) == out

    def test_right_side_is_evaluated_when_it_is_an_expression(self, frame):
        """A column compares row-wise against a column and broadcasts against a reduction."""
        engine = SpatialFrameEngine(frame)
        out = engine.execute(where(col("count"), col("count"), ">="))
        assert computed_values(out) == [True, True, True, True, True, True]
        out = engine.execute(where(col("score"), agg("score", "mean"), ">"))
        assert computed_values(out) == [False, True, True, False, True, False]

    @pytest.mark.parametrize(
        ("field", "value"),
        [("nullable_int", 1), ("nullable_str", "a"), ("categorical", "a"), ("float_nan", 1.0)],
        ids=["nullable-int", "nullable-str", "categorical", "float-nan"],
    )
    @pytest.mark.parametrize(
        ("operator", "expected"), [("ne", [3]), ("not_in", [3])], ids=["ne", "not-in"]
    )
    def test_missing_row_is_never_selected_when_compared(
        self, missing_frame, field, value, operator, expected
    ):
        """No comparison selects a missing value, whatever the dtype's raw answer there."""
        engine = SpatialFrameEngine(missing_frame)
        plan = select(column="full", where=where(field, value, operator))
        assert computed_values(engine.select_data(plan)) == expected

    def test_every_row_is_kept_when_the_predicate_is_a_noop(self, missing_frame):
        """The no-op is an all-``True`` mask, the missing row included."""
        plan = select(where=where("nullable_int", None))
        mask = SpatialFrameEngine(missing_frame).select_masks(plan)
        assert computed_values(mask) == [True, True, True]


class TestLogicalEvaluation:
    """Predicates combine with a connective or invert."""

    def test_masks_combine_or_invert_when_connective_applied(self, frame):
        """``and`` keeps rows both select, ``or`` rows either selects, and ``not`` inverts."""
        engine = SpatialFrameEngine(frame)
        cd8, low = where("phenotype", "CD8"), where("score", 0.5, "<")
        both = computed_values(engine.execute(and_(cd8, low)))
        either = computed_values(engine.execute(or_(cd8, low)))
        negated = computed_values(engine.execute(not_(cd8)))
        assert both == [True, False, False, False, False, True]
        assert either == [True, False, True, True, False, True]
        assert negated == [False, True, False, True, True, False]

    @pytest.mark.parametrize(
        ("other", "expected"),
        [((2, "eq"), [True, False, True]), ((2, "ne"), [False, True, False])],
        ids=["unknown-conjunction", "false-conjunction"],
    )
    def test_negated_and_is_kleene_when_operand_missing(self, missing_frame, other, expected):
        """``missing and False`` is ``False`` so ``not`` selects; else it stays missing."""
        predicate = not_(and_(where("nullable_int", 0, ">"), where("full", *other)))
        mask = SpatialFrameEngine(missing_frame).select_masks(select(where=predicate))
        assert computed_values(mask) == expected


class TestAggEvaluation:
    """Reductions over the row axis yield scalars that broadcast."""

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [("sum", 21), ("min", 1), ("max", 6)],
        ids=["sum", "min", "max"],
    )
    def test_column_collapses_to_a_scalar_when_reduced(self, frame, operator, expected):
        """A reduction collapses the one axis there is to a single value."""
        out = SpatialFrameEngine(frame).execute(agg("count", operator))
        assert computed_values(out) == expected

    @pytest.mark.parametrize(
        ("op", "present", "missing"),
        [
            pytest.param("count", 1, 0, id="count"),
            pytest.param("nunique", 1, 0, id="nunique"),
            pytest.param("sum", 3.5, 0, id="sum"),
            pytest.param("mean", 3.5, np.nan, id="mean"),
            pytest.param("min", 3.5, np.nan, id="min"),
            pytest.param("max", 3.5, np.nan, id="max"),
            pytest.param("any", True, False, id="any"),
            pytest.param("all", True, False, id="all"),
        ],
    )
    def test_outer_reduces_one_entry_when_operand_reduced(self, frame, op, present, missing):
        """``mean(count)`` is 3.5, and missing over a column with no present value."""
        engine = SpatialFrameEngine(frame.assign(none=frame["score"] * np.nan))
        with dask.config.set(scheduler=refuse_compute):
            out = engine.execute(agg(agg("count", "mean"), op))
            empty = engine.execute(agg(agg("none", "mean"), op))
        values = [computed_values(out), computed_values(empty)]
        #
        np.testing.assert_array_equal(values, [present, missing])

    def test_missing_entries_are_skipped_or_false_when_reduced(self, missing_frame):
        """Missing entries are skipped by every reducer; ``any`` and ``all`` read them False."""
        engine = SpatialFrameEngine(missing_frame)
        predicate = where("nullable_int", 0, ">")
        assert computed_values(engine.execute(agg("float_nan", "mean"))) == pytest.approx(1.5)
        assert computed_values(engine.execute(agg("float_nan", "count"))) == 2
        assert bool(computed_values(engine.execute(agg(predicate, "any")))) is True
        assert bool(computed_values(engine.execute(agg(predicate, "all")))) is False
        for field in ("nullable_int", "nullable_str", "categorical", "float_nan"):
            distinct = computed_values(engine.execute(agg(field, "nunique")))
            assert (distinct, np.asarray(distinct).dtype) == (2, np.int64)

    def test_reductions_broadcast_or_form_one_row_when_projected(self, frame):
        """Beside a column a reduction fills every row; reductions alone project one row."""
        engine = SpatialFrameEngine(frame)
        out = engine.execute(select(column=[col("count"), alias(agg("score", "mean"), "m")]))
        assert list(out.columns) == ["count", "m"]
        assert computed_values(out["count"]) == [1, 2, 3, 4, 5, 6]
        assert computed_values(out["m"]) == pytest.approx([0.45] * 6)
        plan = select(column=[agg("score", "mean"), alias(agg("immune", "any"), "has_immune")])
        out = computed_values(engine.execute(plan))
        assert list(out.columns) == ["score", "has_immune"]
        assert out.shape == (1, 2)
        assert out["score"].iloc[0] == pytest.approx(0.45)
        assert bool(out["has_immune"].iloc[0]) is True

    def test_comparison_is_scalar_and_refused_as_mask_when_both_sides_reduce(self, frame):
        """Comparing reductions yields one boolean, which cannot filter, alone or combined."""
        engine = SpatialFrameEngine(frame)
        predicate = where(agg("score", "mean"), agg("count", "mean"), "<")
        assert bool(computed_values(engine.execute(predicate))) is True
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.compile(select(column="score", where=predicate))
        with pytest.raises(CompileError, match="not a boolean mask"):
            engine.select_masks(select(where=and_(predicate, predicate)))


class TestReductionFilter:
    """A reduction reads only the rows its filter keeps; the plan's rows and groups stay."""

    @pytest.mark.parametrize(
        ("build", "args", "op", "kept", "empty", "dtype"),
        [
            (col, {}, "sum", 8, 0, "int64"),
            (col, {}, "count", 2, 0, "int64"),
            (col, {}, "nunique", 2, 0, "int64"),
            (col, {}, "mean", 4.0, np.nan, "float64"),
            (col, {}, "min", 3, np.nan, "float64"),
            (col, {}, "max", 5, np.nan, "float64"),
            (where, {"value": 5, "operator": ">"}, "any", False, False, "bool"),
            (where, {"value": 2, "operator": ">"}, "all", True, False, "bool"),
        ],
        ids=["sum", "count", "nunique", "mean", "min", "max", "any", "all"],
    )
    def test_kept_rows_reduce_when_ungrouped(self, frame, build, args, op, kept, empty, dtype):
        """``score > 0.5`` keeps ``count`` ``[3, 5]``, ``score > 1`` none; dask stays lazy."""
        engine, operand = SpatialFrameEngine(frame), build("count", **args)
        with dask.config.set(scheduler=refuse_compute):
            out = engine.execute(agg(operand, op, where=where("score", 0.5, ">")))
            none = engine.execute(agg(operand, op, where=where("score", 1, ">")))
        #
        assert computed_values(out) == pytest.approx(kept)
        np.testing.assert_array_equal(np.reshape(computed_values(none), -1), [empty])
        assert np.asarray(computed_values(none)).dtype == dtype

    @pytest.mark.parametrize(
        ("build", "fields", "op", "expected", "dtype"),
        [
            (col, {}, "sum", [9, 1, 0], np.int64),
            (col, {}, "nunique", [2, 1, 0], np.int64),
            (where, {"value": 4, "operator": ">"}, "any", [True, False, False], np.bool_),
        ],
        ids=["sum", "nunique", "any"],
    )
    def test_kept_rows_reduce_when_grouped(self, frame, build, fields, op, expected, dtype):
        """``CD8`` keeps ``count`` ``[3, 6]`` of ``c``, ``[1]`` of ``b``, nothing of ``a``."""
        engine, operand = SpatialFrameEngine(frame), build("count", **fields)
        reduction = agg(operand, op, where=where("phenotype", "CD8"))
        out = engine.select_data(select(column=["cluster", reduction], groupby="cluster"))
        #
        assert out["cluster"].tolist() == ["c", "b", "a"]
        np.testing.assert_array_equal(out["count"], expected)
        assert out["count"].dtype == dtype

    def test_integer_sum_stays_exact_when_filter_leaves_rows_out(self, frame):
        """``big`` is ``count + 2**53``; ``count == 1`` keeps row 0 of ``b``, ``2**53 + 1``."""
        engine = SpatialFrameEngine(frame.assign(big=frame["count"].astype("int64") + 2**53))
        total = agg("big", "sum", where=where("count", 1))
        out = engine.select_data(select(column=total, groupby="cluster"))
        #
        assert computed_values(engine.execute(total)) == 2**53 + 1
        assert out["big"].tolist() == [0, 2**53 + 1, 0]
        assert out["big"].dtype == np.int64

    def test_missing_filter_value_keeps_nothing_when_reduced(self, missing_frame):
        """``not nullable_int > 1`` keeps row 0 alone; row 1's parity group ``0`` stays."""
        engine = SpatialFrameEngine(missing_frame.assign(parity=missing_frame["full"] % 2))
        total = agg("full", "sum", where=not_(where("nullable_int", 1, ">")))
        out = engine.select_data(select(column=["parity", total], groupby="parity"))
        #
        assert computed_values(engine.execute(total)) == 1
        assert (out["parity"].tolist(), out["full"].tolist()) == ([0, 1], [0, 1])

    @pytest.mark.parametrize("op", ["mean", "min", "max"])
    @pytest.mark.parametrize("kept", [(3, ">"), (2, "eq")], ids=["none-kept", "kept-missing"])
    def test_nullable_read_is_nan_when_no_kept_value_present(self, missing_frame, op, kept):
        """``full > 3`` keeps no row, ``full == 2`` row 1, whose ``nullable_int`` is NA."""
        engine, absent = SpatialFrameEngine(missing_frame), where("full", *kept)
        out = computed_values(engine.execute(agg("nullable_int", op, where=absent)))
        by_plan = engine.select_data(select(column=agg("nullable_int", op), where=absent))
        by_plan = computed_values(by_plan)
        present = agg("nullable_int", op, where=where("full", 2, ">="))
        #
        for nan in (out, by_plan):
            assert np.isnan(nan)
            assert np.asarray(nan).dtype == np.float64
        assert computed_values(engine.execute(present)) == 2

    def test_reductions_keep_own_filters_when_side_by_side(self, frame):
        """``CD8`` rows hold ``count`` 1, 3, and 6 and ``Tumor`` rows 2 and 5."""
        engine = SpatialFrameEngine(frame)
        cd8 = agg("count", "sum", where=where("phenotype", "CD8")).alias("cd8")
        tumor = agg("count", "sum", where=where("phenotype", "Tumor")).alias("tumor")
        totals = computed_values(engine.select_data(select(column=[cd8, tumor])))
        grouped = engine.select_data(select(column=["cluster", cd8, tumor], groupby="cluster"))
        expected = {"cluster": ["c", "b", "a"], "cd8": [9, 1, 0], "tumor": [0, 0, 7]}
        #
        assert totals.to_dict("list") == {"cd8": [10], "tumor": [7]}
        assert grouped.to_dict("list") == expected

    def test_scalar_in_filter_ranges_over_rows_when_plan_filters(self, frame):
        """The mean ``count`` is 3.5 over every row, 2.0 over the rows ``count <= 3`` keeps."""
        engine, cut = SpatialFrameEngine(frame), where("count", 3, "<=")
        total = agg("count", "sum", where=where("count", agg("count", "mean"), ">"))
        grouped = engine.select_data(select(column=total, groupby="cluster", where=cut))
        #
        assert computed_values(engine.execute(total)) == 15
        assert computed_values(engine.select_data(select(column=total, where=cut))) == 3
        assert grouped["count"].tolist() == [3, 0, 0]

    @pytest.mark.parametrize("keys", [None, "cluster"], ids=["ungrouped", "grouped"])
    def test_filter_is_refused_when_it_reduces_to_a_scalar(self, gdf, keys):
        """A reduction's filter is a row mask, as the plan's is."""
        reduction = agg("count", "sum", where=agg(where("count", 2, ">"), "any"))
        with pytest.raises(CompileError, match="not a boolean mask"):
            SpatialFrameEngine(gdf).compile(select(column=reduction, groupby=keys))

    @pytest.mark.parametrize("keys", [None, "cluster"], ids=["ungrouped", "grouped"])
    def test_filter_is_refused_when_operand_is_scalar(self, gdf, keys):
        """A scalar operand has no rows for the filter to keep."""
        reduction = agg(agg("count", "sum"), "sum", where=where("phenotype", "CD8"))
        with pytest.raises(CompileError, match="incompatible shape"):
            SpatialFrameEngine(gdf).compile(select(column=reduction, groupby=keys))

    @pytest.mark.parametrize(
        ("keys", "expected", "dtype"),
        [(None, [10], np.uint64), ("cluster", [9.0, 1.0, 0.0], np.float64)],
        ids=["ungrouped", "grouped"],
    )
    @pytest.mark.parametrize("stored", ["uint64", "UInt64"], ids=["numpy", "nullable"])
    def test_uint64_operand_sums_when_filtered(self, gdf, keys, expected, dtype, stored):
        """``CD8`` keeps ``count`` 3 and 6 of ``c``, 1 of ``b``, and nothing of ``a``."""
        engine = SpatialFrameEngine(gdf.assign(u=gdf["count"].astype(stored)))
        plan = select(column=agg("u", "sum", where=where("phenotype", "CD8")), groupby=keys)
        out = np.ravel(computed_values(engine.select_data(plan)))
        #
        np.testing.assert_array_equal(out, expected)
        assert out.dtype == dtype

    def test_predicate_over_uint64_reduces_when_filtered(self, frame):
        """``u > 2`` reads booleans; ``CD8`` keeps ``u`` 1 of ``b`` and 3 and 6 of ``c``."""
        engine = SpatialFrameEngine(frame.assign(u=frame["count"].astype("uint64")))
        reduction = agg(where("u", 2, ">"), "any", where=where("phenotype", "CD8"))
        out = engine.select_data(select(column=reduction, groupby="cluster"))
        #
        assert bool(computed_values(engine.execute(reduction))) is True
        assert out["u"].tolist() == [True, False, False]


class TestSelectEvaluation:
    """A plan filters the frame first, then projects."""

    def test_filter_selects_rows_when_plan_projects_or_not(self, frame):
        """An empty plan is the frame; projections, reductions, and none read the kept rows."""
        engine = SpatialFrameEngine(frame)
        selected = where("phenotype", "CD8")
        assert engine.execute(select()) is frame
        assert engine.select_masks(select(column="score")) is None
        mask = engine.select_masks(select(column="score", where=selected))
        assert computed_values(mask) == [True, False, True, False, False, True]
        out = engine.select_data(select(where=selected))
        assert type(out) is type(frame)
        assert list(out.columns) == list(frame.columns)
        assert computed_values(out["score"]) == [0.1, 0.9, 0.2]
        column = engine.execute(select(column="score", where=selected))
        assert computed_values(column) == [0.1, 0.9, 0.2]
        reduced = engine.execute(select(column=agg("score", "mean"), where=selected))
        assert computed_values(reduced) == pytest.approx(0.4)

    def test_mask_is_plain_boolean_when_filter_meets_missing(self, missing_frame):
        """The mask form fills missing to ``False`` and carries no nullable dtype."""
        plan = select(where=not_(where("nullable_int", 1)))
        mask = SpatialFrameEngine(missing_frame).select_masks(plan)
        assert mask.dtype == bool
        computed = computed_values(mask.to_frame()).iloc[:, 0]
        assert computed.dtype == bool
        assert computed.tolist() == [False, False, True]

    def test_geometry_passes_through_when_projected_and_is_refused_otherwise(self, gdf):
        """Geometry is data to a projection, never a filter, reduction, or key, naming each."""
        engine = SpatialFrameEngine(gdf.assign(centroid=gdf.centroid, hull=gdf.convex_hull))
        out = engine.execute(select(column=["geometry", "score"]))
        assert list(out.columns) == ["geometry", "score"]
        assert out["geometry"].tolist() == gdf["geometry"].tolist()
        with pytest.raises(CompileError, match="Cannot filter on the geometry"):
            engine.compile(where("geometry", None))
        with pytest.raises(CompileError, match="reduce the geometry"):
            engine.compile(agg("geometry", "count"))
        with pytest.raises(CompileError, match="reduce the geometry"):
            engine.compile(select(column=agg("geometry", "count"), groupby="cluster"))
        keys = ["centroid", "hull"]
        with pytest.raises(CompileError, match="group by or reduce the geometry") as raised:
            engine.compile(select(column=keys, groupby=keys))
        assert not [key for key in keys if key not in str(raised.value)]


class TestEngineConstruction:
    """The engine pins the row axis and leaves restriction to the annotation side."""

    def test_the_axis_is_pinned_to_obs_when_the_engine_is_built(self, gdf):
        """A frame has rows only, so queries join on ``obs`` and ``var`` is refused."""
        engine = SpatialFrameEngine(gdf)
        assert engine.axis == "obs"
        assert engine.data is gdf
        with pytest.raises(SidusValueError, match="rows only"):
            SpatialFrameEngine(gdf, axis="var")

    @pytest.mark.parametrize("name", ["on_sampleid", "on_region"], ids=["sampleid", "region"])
    def test_the_plan_is_returned_unchanged_when_a_restriction_is_given(self, gdf, name):
        """Sample and region restriction are the annotation side's; the frame plan passes."""
        plan = select(column="score", where=where("phenotype", "CD8"))
        assert getattr(SpatialFrameEngine(gdf), name)(plan, "test") is plan


class TestMergeSemantics:
    """Annotation labels merge onto the frame column-to-column."""

    def test_keys_share_a_column_when_named_alike_and_both_stay_otherwise(self, frame):
        """Rows keep frame order and labels their categories; a renamed key precedes labels."""
        engine = SpatialFrameEngine(frame)
        cells = SpatialFrameTestData.CELL_IDS[:3]
        labels = pd.Categorical(["a", "b", "c"], categories=["c", "b", "a"])
        other = pd.DataFrame({"cell_id": cells, "label": labels})
        out = engine.merge(other, "cell_id", "cell_id", "inner")
        assert type(out) is type(frame)
        assert list(out.columns) == [*frame.columns, "label"]
        computed = computed_values(out)
        assert label_values(computed["label"]) == ["a", "b", "c"]
        assert list(computed["label"].cat.categories) == ["c", "b", "a"]
        assert computed["score"].tolist() == [0.1, 0.5, 0.9]
        out = engine.merge(other.rename(columns={"cell_id": "cid"}), "cell_id", "cid", "inner")
        assert list(out.columns) == [*frame.columns, "cid", "label"]
        assert computed_values(out["cid"]) == ["test_cell_1", "test_cell_2", "test_cell_3"]

    @pytest.mark.parametrize(
        ("index_name", "key"),
        [("cell_id", "cell_id"), ("cell_name", "instance_id")],
        ids=["index-is-key", "index-is-not-key"],
    )
    def test_named_index_survives_when_geodataframe_merged(self, gdf, index_name, key):
        """A named index stays the index whether or not it binds; ``attrs`` are restored."""
        cells = SpatialFrameTestData.CELL_IDS
        gdf = gdf.rename_axis(index_name).assign(instance_id=cells)
        gdf.attrs = {"transform": {"global": "marker"}}
        other = pd.DataFrame({key: cells[:3], "label": ["a", "b", "c"]})
        out = SpatialFrameEngine(gdf).merge(other, key, key, "inner")
        assert out.index.name == index_name
        assert out.index.tolist() == cells[:3]
        assert out["instance_id"].tolist() == cells[:3]
        assert out["label"].tolist() == ["a", "b", "c"]
        assert out.attrs == {"transform": {"global": "marker"}}

    def test_both_levels_are_kept_when_a_compound_key_names_a_multi_index(self, gdf):
        """A MultiIndex's levels bind together and come back as the index."""
        gdf = gdf.reset_index().set_index(["cell_id", "phenotype"])
        rows = {"cell_id": ["test_cell_1", "test_cell_2"], "phenotype": ["CD8", "Tumor"]}
        other, keys = pd.DataFrame({**rows, "label": [1, 2]}), ("cell_id", "phenotype")
        out = SpatialFrameEngine(gdf).merge(other, keys, keys, "inner")
        assert out.index.names == ["cell_id", "phenotype"]
        assert out.index.tolist() == [("test_cell_1", "CD8"), ("test_cell_2", "Tumor")]
        assert out["label"].tolist() == [1, 2]

    def test_the_annotation_wins_when_a_label_collides_with_a_frame_column(self, frame):
        """A frame column the relation also carries is replaced, never suffixed."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "score": [10.0, 20.0, 30.0]})
        out = SpatialFrameEngine(frame).merge(other, "cell_id", "cell_id", "inner")
        assert list(out.columns).count("score") == 1
        assert computed_values(out["score"]) == [10.0, 20.0, 30.0]

    def test_a_compound_key_merges_when_the_keys_are_given_as_pairs(self, frame):
        """A pair of keys on each side binds row-wise on both."""
        rows = {"sampleid": ["test", "test", "other"], "phenotype": ["CD8", "Tumor", "Treg"]}
        other, keys = pd.DataFrame({**rows, "label": [1, 2, 3]}), ("sampleid", "phenotype")
        out = SpatialFrameEngine(frame).merge(other, keys, keys, "inner")
        assert computed_values(out["label"]) == [1, 2, 1, 2, 1]
        assert computed_values(out["score"]) == [0.1, 0.5, 0.9, 0.7, 0.2]

    def test_unmatched_rows_keep_missing_labels_when_the_policy_is_left(self, frame):
        """A left merge keeps every frame row; unmatched rows carry a missing label."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": [1.0, 2.0, 3.0]})
        out = SpatialFrameEngine(frame).merge(other, "cell_id", "cell_id", JoinType.LEFT)
        labels = label_values(computed_values(out)["label"])
        assert labels == [1.0, 2.0, 3.0, None, None, None]
        assert computed_values(out["score"]) == [0.1, 0.5, 0.9, 0.3, 0.7, 0.2]

    def test_the_given_frame_is_merged_when_left_is_passed(self, frame):
        """``left`` replaces the engine's frame, so a filtered sub-plan result is merged."""
        engine = SpatialFrameEngine(frame)
        filtered = engine.select_data(select(where=where("phenotype", "CD8")))
        cells = SpatialFrameTestData.CELL_IDS
        other = pd.DataFrame({"cell_id": cells, "label": [1, 2, 3, 4, 5, 6]})
        out = engine.merge(other, "cell_id", "cell_id", "inner", left=filtered)
        assert computed_values(out["label"]) == [1, 3, 6]


class TestMergeKeyPromotion:
    """Key dtypes are promoted to a common dtype, or the pair is refused."""

    @pytest.mark.parametrize(
        ("frame_dtype", "other_dtype", "out"),
        [("int32", "int64", "int64"), ("Int64", "int64", "Int64")],
        ids=["int32-widens-to-int64", "nullable-int64-stays-nullable"],
    )
    def test_keys_widen_to_int64_when_integers(self, gdf, frame_dtype, other_dtype, out):
        """Integer keys meet at ``int64``, nullable when either side is."""
        gdf = gdf.astype({"count": frame_dtype})
        other = pd.DataFrame({"count": [2, 4], "label": ["a", "b"]})
        other = other.astype({"count": other_dtype})
        merged = SpatialFrameEngine(gdf).merge(other, "count", "count", "inner")
        assert merged["count"].dtype == out
        assert merged["label"].tolist() == ["a", "b"]

    @pytest.mark.parametrize(
        ("frame_dtype", "other_dtype", "out"),
        [("str", "object", "str"), ("str", "category", "str")],
        ids=["str-absorbs-object", "str-absorbs-categorical"],
    )
    def test_frame_dtype_wins_when_keys_are_strings(self, gdf, frame_dtype, other_dtype, out):
        """A string-kind frame key keeps its dtype and casts the annotation key to it."""
        gdf = gdf.astype({"phenotype": frame_dtype})
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        other = other.astype({"phenotype": other_dtype})
        merged = SpatialFrameEngine(gdf).merge(other, "phenotype", "phenotype", "inner")
        assert merged["phenotype"].dtype == out
        assert merged["label"].tolist() == ["a", "a", "b", "a"]

    def test_out_of_category_keys_match_nothing_when_categorical(self, gdf):
        """An annotation key outside the frame's categories never binds a null frame key."""
        categories = ["CD8", "Treg", "Tumor"]
        values = ["CD8", None, "CD8", "Treg", "Tumor", "CD8"]
        gdf["phenotype"] = pd.Categorical(values, categories=categories)
        other = pd.DataFrame({"phenotype": ["CD8", "zz"], "label": ["a", "z"]})
        out = SpatialFrameEngine(gdf).merge(other, "phenotype", "phenotype", "inner")
        assert out["phenotype"].dtype == pd.CategoricalDtype(categories)
        assert out["score"].tolist() == [0.1, 0.9, 0.2]
        assert out["label"].tolist() == ["a", "a", "a"]

    def test_the_annotation_key_takes_the_frames_categories_when_they_are_known(self, ddf):
        """A known dask categorical absorbs a plain annotation key, categories intact."""
        dtype = pd.CategoricalDtype(["CD8", "Treg", "Tumor"])
        ddf = ddf.assign(phenotype=ddf["phenotype"].astype(dtype))
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        out = SpatialFrameEngine(ddf).merge(other, "phenotype", "phenotype", "inner")
        assert out.dtypes["phenotype"] == dtype
        assert out.compute()["phenotype"].dtype == dtype
        assert computed_values(out["label"]) == ["a", "a", "b", "a"]

    @pytest.mark.parametrize("other_dtype", ["str", "category"], ids=["str", "categorical"])
    def test_frame_key_takes_annotations_dtype_when_categories_unknown(self, ddf, other_dtype):
        """Unknown dask categories cannot be checked without a compute; it casts per chunk."""
        ddf = ddf.assign(phenotype=ddf["phenotype"].astype("category"))
        other = pd.DataFrame({"phenotype": ["CD8", "Treg"], "label": ["a", "b"]})
        other = other.astype({"phenotype": other_dtype})
        with dask.config.set(scheduler=refuse_compute):
            out = SpatialFrameEngine(ddf).merge(other, "phenotype", "phenotype", "inner")
        assert out.dtypes["phenotype"] == "str"
        assert out.compute()["phenotype"].dtype == "str"
        assert computed_values(out["label"]) == ["a", "a", "b", "a"]

    @pytest.mark.parametrize(
        ("key", "dtype", "vals"),
        [
            pytest.param("count", "int32", ["1", "2"], id="int-against-str"),
            pytest.param("count", "uint64", [1, 2], id="uint64-against-int64"),
            pytest.param("phenotype", "category", [1, 2], id="unknown-category-against-int"),
        ],
    )
    def test_merge_is_refused_when_keys_have_no_common_dtype(self, ddf, key, dtype, vals):
        """A cross-kind pair, a ``uint64`` key, or a non-string key on unknown categories."""
        ddf = ddf.astype({key: dtype})
        other = pd.DataFrame({key: vals, "label": ["a", "b"]})
        with pytest.raises(MergeKeyTypeError, match="promotable with the frame key"):
            SpatialFrameEngine(ddf).merge(other, key, key, "inner")


class TestDaskExecution:
    """On a dask frame nothing computes, nothing shuffles, and partitions are preserved."""

    def test_the_merge_is_lazy_and_shuffle_free_when_the_frame_is_dask(self, ddf):
        """The merged graph has no shuffle, keeps the partitions and the named index."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": ["a", "b", "c"]})
        ddf = ddf.map_partitions(pd.DataFrame.rename_axis, "point_id")
        with dask.config.set(scheduler=refuse_compute):
            out = SpatialFrameEngine(ddf).merge(other, "cell_id", "cell_id", "inner")
        assert isinstance(out, dd.DataFrame)
        assert out.npartitions == ddf.npartitions == 2
        assert not out.known_divisions
        assert not list(out.optimize().expr.find_operations(Shuffle))
        assert out.index.name == "point_id"
        assert "point_id" not in out.columns
        computed = out.compute()
        assert computed.index.tolist() == [0, 1, 2]
        assert computed["label"].tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize(
        ("how", "expected"), [("inner", "int64"), ("left", "float64")], ids=["inner", "left"]
    )
    def test_meta_reports_computed_label_dtype_when_policy_differs(self, ddf, how, expected):
        """Unmatched ``left`` rows make an integer label float; the meta says so up front."""
        cells = SpatialFrameTestData.CELL_IDS[:3]
        other = pd.DataFrame({"cell_id": cells, "label": [1, 2, 3]})
        out = SpatialFrameEngine(ddf).merge(other, "cell_id", "cell_id", how)
        assert out.dtypes["label"] == expected
        assert out.compute()["label"].dtype == expected

    def test_reads_stay_lazy_when_the_frame_is_dask(self, ddf):
        """Every read comes back as a dask collection without triggering a compute."""
        engine = SpatialFrameEngine(ddf)
        plan = select(column=["score", "phenotype"], where=where("phenotype", "CD8"))
        with dask.config.set(scheduler=refuse_compute):
            mask = engine.select_masks(plan)
            projected = engine.select_data(plan)
            filtered = engine.select_data(select(where=where("phenotype", "CD8")))
            reduced = engine.execute(agg("score", "mean"))
            distinct = engine.execute(agg("phenotype", "nunique"))
        assert isinstance(mask, dd.Series)
        assert isinstance(projected, dd.DataFrame)
        assert isinstance(filtered, dd.DataFrame)
        assert isinstance(reduced, dd.Scalar)
        assert isinstance(distinct, dd.Scalar)
        assert mask.compute().tolist() == [True, False, True, False, False, True]
        assert projected.compute()["score"].tolist() == [0.1, 0.9, 0.2]
        assert distinct.compute() == 3


class TestGroupStep:
    """A grouped plan returns its computed grouped relation, filtered before grouping."""

    def test_relation_is_a_computed_frame_when_grouped(self, frame):
        """Keys lead a positional index with every source category, in the plan's order."""
        engine = SpatialFrameEngine(frame)
        grouping = groupby("cluster", order="first_seen")
        plan = select(column=["cluster", agg("score", "mean")], groupby=grouping)
        out = engine.select_data(plan)
        #
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["cluster", "score"]
        assert out.index.tolist() == [0, 1, 2]
        assert out.attrs == {}
        assert out["cluster"].tolist() == ["b", "a", "c"]
        assert list(out["cluster"].cat.categories) == ["c", "b", "d", "a"]
        np.testing.assert_allclose(out["score"], [0.2, 0.6, 0.55])

    def test_grouped_plan_returns_its_projection_when_entries_are_aliased(self, frame):
        """Entries return in projection order under their aliases; ``cluster`` still groups."""
        engine, total = SpatialFrameEngine(frame), agg("count", "sum")
        columns = [total.alias("total"), col("phenotype").alias("kind")]
        out = engine.select_data(select(column=columns, groupby=["cluster", "phenotype"]))
        #
        assert list(out.columns) == ["total", "kind"]
        expected = [(9, "CD8"), (1, "CD8"), (4, "Treg"), (7, "Tumor")]
        assert list(out.itertuples(index=False, name=None)) == expected

    def test_each_reducer_takes_its_identity_when_group_has_no_present_value(self, frame):
        """``c`` is observed with every value missing and ``d`` is listed but unseen."""
        masked = frame.assign(masked=frame["score"].mask(frame["cluster"] == "c"))
        ops = ("sum", "count", "nunique", "min", "max")
        reduced = [agg("masked", op).alias(op) for op in ops]
        any_ = agg(where("masked", 0.2, ">"), "any").alias("any")
        all_ = agg(where("masked", 0.05, ">"), "all").alias("all")
        grouping = groupby("cluster", groups=["b", "c", "d"])
        plan = select(column=["cluster", *reduced, any_, all_], groupby=grouping)
        out = SpatialFrameEngine(masked).select_data(plan)
        #
        assert out["cluster"].tolist() == ["b", "c", "d"]
        np.testing.assert_allclose(out["sum"], [0.4, 0.0, 0.0])
        assert out["count"].tolist() == [2, 0, 0]
        assert out["nunique"].tolist() == [2, 0, 0]
        assert out["nunique"].dtype == np.int64
        np.testing.assert_allclose(out["min"], [0.1, np.nan, np.nan])
        np.testing.assert_allclose(out["max"], [0.3, np.nan, np.nan])
        assert out["any"].tolist() == [True, False, False]
        assert out["all"].tolist() == [True, False, False]

    def test_distinct_count_joins_by_key_when_alone_beside_others_or_filtered(self, frame):
        """Beside ``sum`` every ``score`` differs; ``immune`` rows keep 1, 2, 0 phenotypes."""
        engine = SpatialFrameEngine(frame)
        pair = ["cluster", "phenotype"]
        columns = [*pair, agg("score", "nunique"), agg("count", "sum")]
        out = engine.select_data(select(column=columns, groupby=pair))
        plan = select(column=["cluster", agg("phenotype", "nunique")], groupby="cluster")
        alone = engine.select_data(plan)
        immune = agg("phenotype", "nunique", where=where("immune", value=True))
        filtered = engine.select_data(select(column=["cluster", immune], groupby="cluster"))
        keys = [("c", "CD8"), ("b", "CD8"), ("b", "Treg"), ("a", "Tumor")]
        #
        assert [row[:2] for row in out.itertuples(index=False, name=None)] == keys
        assert out["score"].tolist() == [2, 1, 1, 2]
        assert out["count"].tolist() == [9, 1, 4, 7]
        assert out["score"].dtype == np.int64
        assert alone.to_dict("list") == {"cluster": ["c", "b", "a"], "phenotype": [1, 2, 1]}
        assert filtered.to_dict("list") == {"cluster": ["c", "b", "a"], "phenotype": [1, 2, 0]}
        assert filtered["phenotype"].dtype == np.int64

    def test_reduced_column_takes_reducers_dtype_when_input_is_nullable(self, missing_frame):
        """A nullable integer sums to ``int64`` and averages to ``float64``."""
        total = agg("nullable_int", "sum").alias("total")
        mean = agg("nullable_int", "mean").alias("mean")
        plan = select(column=[total, mean], groupby="nullable_str")
        out = SpatialFrameEngine(missing_frame).select_data(plan)
        #
        np.testing.assert_array_equal(out["total"], [1, 2])
        np.testing.assert_array_equal(out["mean"], [1.0, 2.0])
        assert out["total"].dtype == np.int64
        assert out["mean"].dtype == np.float64

    @pytest.mark.parametrize(
        ("backing", "kwargs"),
        [(pd.DataFrame, {}), (dd.from_pandas, {"npartitions": 2})],
        ids=["pandas", "dask"],
    )
    @pytest.mark.parametrize(
        ("dtype", "last"), [("uint32", 0), ("UInt32", None)], ids=["numpy", "nullable"]
    )
    def test_unsigned_sum_stays_int64_when_narrower_than_64_bits(
        self, backing, kwargs, dtype, last
    ):
        """``x`` sums to 3 within ``uint32``; ``y``'s two maxima pass it, to ``2**33 - 2``.

        Both groups land in one ``int64`` column. The last row, 0 or missing, adds nothing.
        """
        u = pd.array([1] * 3 + [2**32 - 1] * 2 + [last], dtype=dtype)
        data = pd.DataFrame({"g": list("xxxyyy"), "u": u})
        engine = SpatialFrameEngine(backing(data, **kwargs))
        out = engine.select_data(select(column=["g", agg("u", "sum")], groupby="g"))
        #
        assert out["u"].tolist() == [3, 2**33 - 2]
        assert out["u"].dtype == np.int64

    @pytest.mark.parametrize(
        ("backing", "kwargs"),
        [(pd.DataFrame, {}), (dd.from_pandas, {"npartitions": 2})],
        ids=["pandas", "dask"],
    )
    @pytest.mark.parametrize(
        ("dtype", "last"), [("uint64", 0), ("UInt64", None)], ids=["numpy", "nullable"]
    )
    def test_uint64_sum_is_exact_when_grouped_or_filtered(self, backing, kwargs, dtype, last):
        """A grouped sum is the ``float64`` nearest the exact sum; an ungrouped one ``uint64``.

        Three ``2**53 + 1`` sum to ``27021597764222980.0``, a sum of floats to
        ``27021597764222976.0``; ``y`` passes ``2**63``. The last row, 0 or missing, adds nothing.
        """
        v = pd.array([2**53 + 1] * 3 + [2**62, 2**62 + 2**61, last], dtype=dtype)
        data = pd.DataFrame({"g": list("xxxyyy"), "v": v, "flag": [True] * 4 + [False, True]})
        engine = SpatialFrameEngine(backing(data, **kwargs))
        kept = agg("v", "sum", where=where("flag", value=True))
        grouped = engine.select_data(select(column=["g", agg("v", "sum")], groupby="g"))
        by_flag = engine.select_data(select(column=["g", kept], groupby="g"))
        total = computed_values(engine.execute(agg("v", "sum")))
        kept_total = computed_values(engine.execute(kept))
        #
        assert grouped["v"].tolist() == [27021597764222980.0, 11529215046068469760.0]
        assert by_flag["v"].tolist() == [27021597764222980.0, 4611686018427387904.0]
        assert (grouped["v"].dtype, by_flag["v"].dtype) == (np.float64, np.float64)
        assert (total, kept_total) == (11556236643832692739, 4638707616191610883)
        assert np.asarray([total, kept_total]).dtype == np.uint64

    @pytest.mark.parametrize(
        ("key", "low", "high"),
        [("nullable_int", 1, 2), ("categorical", "a", "b")],
        ids=["nullable-integer", "categorical"],
    )
    def test_missing_key_drops_row_when_grouped(self, missing_frame, key, low, high):
        """The middle row's missing key drops it alone, and as a component the composite."""
        engine = SpatialFrameEngine(missing_frame)
        single = engine.select_data(select(column=[key, agg("full", "sum")], groupby=key))
        plan = select(column=[key, "full", agg("float_nan", "count")], groupby=[key, "full"])
        composite = engine.select_data(plan)
        #
        assert list(single.itertuples(index=False, name=None)) == [(low, 1), (high, 3)]
        expected = [(low, 1, 1), (high, 3, 1)]
        assert list(composite.itertuples(index=False, name=None)) == expected

    def test_each_key_leads_under_its_label_when_two_share_a_field(self, frame):
        """Two key columns over one field stay two keys, each under its alias."""
        first, second = col("phenotype"), col("phenotype", table_key="obs")
        plan = select(
            column=[first.alias("p"), second.alias("q"), agg("count", "sum")],
            groupby=GroupBy(keys=(first, second)),
        )
        out = SpatialFrameEngine(frame).select_data(plan)
        expected = [("CD8", "CD8", 10), ("Treg", "Treg", 4), ("Tumor", "Tumor", 7)]
        #
        assert list(out.columns) == ["p", "q", "count"]
        assert list(out.itertuples(index=False, name=None)) == expected

    @pytest.mark.parametrize(
        ("keys", "groups", "match"),
        [
            (["score", "half"], None, "a grouping key is a column"),
            (["cluster"], [["absent", "unseen"]], "outside a categorical key"),
        ],
        ids=["float", "foreign"],
    )
    def test_keys_are_refused_when_they_cannot_group(self, gdf, keys, groups, match):
        """One refusal names every float key, or every listed value outside the categories."""
        plan = select(column=keys, groupby=groupby(*keys, groups=groups))
        with pytest.raises(CompileError, match=match) as raised:
            SpatialFrameEngine(gdf.assign(half=gdf["score"] / 2)).compile(plan)
        named = keys if groups is None else [value for group in groups for value in group]
        assert not [name for name in named if name not in str(raised.value)]

    @pytest.mark.parametrize(
        ("field", "op", "key"),
        [("phenotype", "min", "cluster"), ("cluster", "max", "phenotype")],
        ids=["string-min", "categorical-max"],
    )
    def test_non_numeric_operand_is_refused_when_grouped(self, frame, field, op, key):
        """A grouped ``min`` or ``max`` of a non-numeric column is refused at compile."""
        with pytest.raises(CompileError, match="not numeric"):
            SpatialFrameEngine(frame).compile(select(column=agg(field, op), groupby=key))

    def test_mask_form_is_refused_when_plan_groups(self, gdf):
        """The mask form names the data form as the remedy."""
        plan = select(groupby="cluster", where=where("phenotype", "CD8"))
        with pytest.raises(QueryFormRefusalError, match="The mask form"):
            SpatialFrameEngine(gdf).select_masks(plan)
